//! Validate published triangle bounds and placement together, after every
//! writer and before the ray passes. Keep the failing index across shutter
//! samples and report it at the frame's existing publication fence.
use crate::*;

pub(crate) type Names = std::sync::Arc<Vec<(u32, String)>>;

pub(crate) fn refusal(names: &Names, code: u32) -> anyhow::Error {
    let index = names.partition_point(|(end, _)| *end < code);
    crate::failure::scene(anyhow::anyhow!(
        "Mesh {:?} exceeds the triangle ray intersection range (2^30 per coordinate). Rescale the geometry and its transform.",
        names[index].1
    ))
}

pub(crate) struct Check {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    dispatch: [u32; 2],
    failure: wgpu::Buffer,
    pub readback: wgpu::Buffer,
    pub names: Names,
}

fn source() -> String {
    crate::object_abi::wgsl("GpuObject") + include_str!("triangle_range.wgsl")
}

pub(crate) fn pipeline(r: &Renderer) -> wgpu::ComputePipeline {
    crate::compute::pipeline_layout(
        r,
        &source(),
        "triangle range",
        &[Some(true), Some(true), Some(true), Some(false)],
        "main",
    )
}

impl Check {
    pub fn new(
        r: &Renderer,
        s: &InstalledScene,
        objects: &wgpu::Buffer,
        records: &wgpu::Buffer,
    ) -> Option<Self> {
        s.rays.as_ref()?;
        let mut ids = Vec::new();
        let mut names = Vec::new();
        let mut last = None;
        for draw in &s.draws {
            if draw.implicit.is_some()
                || draw.curves.is_some()
                || draw.procedural_points.is_some()
                || draw.count == 0
            {
                continue;
            }
            for id in draw.instances.clone() {
                let node = s.roots[id as usize].node;
                ids.push(id);
                if last != Some(node) {
                    names.push((0, s.nodes[node].node.name.clone()));
                    last = Some(node);
                }
                names.last_mut().unwrap().0 = ids.len() as u32;
            }
        }
        if ids.is_empty() {
            return None;
        }
        let groups = (ids.len() as u32).div_ceil(64);
        let width = groups.min(r.device.limits().max_compute_workgroups_per_dimension);
        let ids = init(
            &r.device,
            "triangle objects",
            bytemuck::cast_slice(&ids),
            wgpu::BufferUsages::STORAGE,
        );
        let buffer = |usage| {
            gpu_memory::buffer(
                &r.device,
                &wgpu::BufferDescriptor {
                    label: Some("triangle range"),
                    size: 4,
                    usage,
                    mapped_at_creation: false,
                },
            )
        };
        use wgpu::BufferUsages as U;
        let failure = buffer(U::STORAGE | U::COPY_SRC | U::COPY_DST);
        let readback = buffer(U::MAP_READ | U::COPY_DST);
        let pipeline = pipeline(r);
        let group = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("triangle range"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                entry(0, ids.as_entire_binding()),
                entry(1, objects.as_entire_binding()),
                entry(2, records.as_entire_binding()),
                entry(3, failure.as_entire_binding()),
            ],
        });
        Some(Self {
            pipeline,
            group,
            dispatch: [width, groups.div_ceil(width)],
            failure,
            readback,
            names: names.into(),
        })
    }

    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder, first: bool) {
        if first {
            encoder.clear_buffer(&self.failure, 0, None);
        }
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.dispatch_workgroups(self.dispatch[0], self.dispatch[1], 1);
    }

    pub fn finish(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.copy_buffer_to_buffer(&self.failure, 0, &self.readback, 0, 4);
    }
}

#[test]
fn triangle_range_shader_validates() -> Result<()> {
    use wgpu::naga::{front::wgsl, valid::*};
    let module = wgsl::parse_str(&source())?;
    Validator::new(ValidationFlags::all(), Capabilities::all()).validate(&module)?;
    let edge = (1u32 << 31) as f32;
    assert!(
        glam::Vec3::splat(2. * edge * edge)
            .length_squared()
            .is_finite()
    );
    Ok(())
}

#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn triangle_range_checks_published_instances() -> Result<()> {
    use serde_json::json;
    let renderer = crate::test_renderer()?;
    for computed in [false, true] {
        let mut scene = json!({
            "version":2,"render":{"resolution":[16,16],"duration":2},
            "buffers":{"offsets":{"type":"vec3","data":[[0,0,0],[1,0,0]]}},
            "geometry":{"tri":{"attributes":{"POSITION":{"type":"vec3","data":[[-1,-1,-3],[1,-1,-3],[0,1,-3]]}}}},
            "nodes":[{"type":"camera"},{"type":"mesh","name":"copies","geometry":"tri",
                "instances":{"attributes":{"TRANSLATION":"offsets"}}}]
        });
        if computed {
            scene["programs"] = json!({"place":{"schedule":"install","dispatch":2,
                "source":"struct Inputs {}; void compute(ComputeContext c, Inputs i) {
                    translation_store(c.id.x,float3(c.id.x == 1 ? 2147483648.0 : 0.0,0,0)); }"}});
            scene["materials"] =
                json!({"place":{"program":"place","inputs":{"translation":{"buffer":"offsets"}}}});
        } else {
            scene["animation"] = json!([{"tracks":[{"path":["nodes","copies","translation"],
                "keys":[[0,[0,0,0]],[1,[2147483648u64,0,0]]]}]}]);
        }
        let mut scene = crate::test_scene(scene, std::path::Path::new("."))?;
        scene.render.settings =
            vork_scene::Settings::for_test_profile("std/path", Default::default());
        scene.render.settings.samples = 1;
        let world = renderer.install(scene, std::path::Path::new("."))?;
        let mut slot = world.create_frame_slot(&renderer, Default::default())?;
        if !computed {
            slot.submit(&world, &renderer, 0.)?;
            slot.collect(&renderer)?;
        }
        let error = slot
            .submit(&world, &renderer, 1.)
            .and_then(|_| slot.collect(&renderer).map(|_| ()))
            .unwrap_err();
        let message = format!("{error:#}");
        assert!(
            message.contains("copies") && message.contains("triangle"),
            "{message}"
        );
    }
    Ok(())
}
