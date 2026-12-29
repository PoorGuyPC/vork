use super::Node;
use super::*;
use crate::*;

fn source(x: f32, y: f32, power: f64) -> Source {
    Source {
        kind: Kind::Analytic,
        identity: 0,
        bounds: (Vec3::new(x, y, 2.), Vec3::new(x, y, 2.)),
        power,
        infinite: false,
        emission_cone: None,
        cone: None,
        facing: Vec3::ZERO,
        mirrored: [true; 2],
        run: None,
    }
}
fn branch(a: &Node, b: &Node, p: glam::DVec3) -> f64 {
    let weight = |n: &Node| {
        let lo = Vec3::from_slice(&n.lower_power).as_dvec3();
        let hi = Vec3::from_slice(&n.upper_infinite).as_dvec3();
        let distance = if n.infinite() {
            1.
        } else {
            (p - (lo + hi) * 0.5)
                .length_squared()
                .max(((hi - lo) * 0.5).length_squared())
                .max(1e-12)
        };
        f64::from(n.lower_power[3]) / distance
    };
    let x = weight(a);
    let y = weight(b);
    let uniform = f64::from(a.links[3]) / f64::from(a.links[3] + b.links[3]);
    if x + y == 0. { uniform } else { x / (x + y) }
}
// Independent exhaustive propagation, not a traversal/replay mirror.
fn probabilities(tree: &Tree, p: Vec3) -> Vec<f64> {
    let mut mass = vec![0.; tree.nodes.len()];
    if mass.is_empty() {
        return mass;
    }
    mass[0] = 1.;
    for (i, n) in tree.nodes.iter().enumerate() {
        if n.links[0] != u32::MAX {
            let a = n.links[0] as usize;
            let b = n.links[1] as usize;
            let q = branch(&tree.nodes[a], &tree.nodes[b], p.as_dvec3());
            mass[a] = mass[i] * q;
            mass[b] = mass[i] * (1. - q);
        }
    }
    tree.leaves
        .iter()
        .map(|&i| 0.25 / tree.leaves.len() as f64 + 0.75 * mass[i as usize])
        .collect()
}
#[test]
fn topology_support_and_extremes() -> Result<()> {
    assert!(Tree::build(&[], Splits::Halves)?.nodes.is_empty());
    assert_eq!(std::mem::size_of::<Node>(), 64);
    for count in [1, 2, 3, 127, 1024] {
        let sources: Vec<_> = (0..count)
            .map(|i| source(i as f32, 0., if i % 3 == 0 { 0. } else { 1e30 }))
            .collect();
        for splits in [Splits::Halves, Splits::Cheapest] {
            let tree = Tree::build(&sources, splits)?;
            assert_eq!(tree.nodes.len(), 2 * count - 1);
            for point in [Vec3::ZERO, Vec3::new(5., 0., 2.), Vec3::splat(1e15)] {
                let p = probabilities(&tree, point);
                assert!((p.iter().sum::<f64>() - 1.).abs() < 1e-12);
                assert!(p.iter().all(|&v| v > 0. && v.is_finite()));
            }
        }
        let halved = Tree::build(&sources, Splits::Halves)?;
        assert_eq!(depth(&halved), count.next_power_of_two().ilog2(), "halving gives the shallowest tree");
    }
    assert!(Tree::build(&[source(0., 0., f64::NAN)], Splits::Halves).is_err());
    let t = Tree::build(&[source(0., 0., 0.), source(1., 0., 0.), source(2., 0., 0.)], Splits::Halves)?;
    for p in probabilities(&t, Vec3::ZERO) {
        assert!((p - 1. / 3.).abs() < 1e-12);
    }
    Ok(())
}

fn depth(tree: &Tree) -> u32 {
    tree.leaves.iter().map(|&leaf| {
        std::iter::successors(Some(leaf), |&i| Some(tree.nodes[i as usize].links[2]).filter(|&p| p != u32::MAX)).count() as u32 - 1
    }).max().unwrap()
}
/// Halving would pair a lamp of the small cluster with the large one.
#[test]
fn splits_follow_uneven_clusters() -> Result<()> {
    let sources: Vec<_> = (0..103).map(|i| {
        let (cluster, offset) = if i < 3 { (0., i) } else { (1000., i - 3) };
        source(cluster + (offset % 10) as f32, (offset / 10) as f32, 1.)
    }).collect();
    let tree = Tree::build(&sources, Splits::Cheapest)?;
    let [a, b] = [0, 1].map(|side| tree.nodes[tree.nodes[0].links[side] as usize]);
    assert_eq!([a.links[3], b.links[3]], [3, 100]);
    Ok(())
}
/// Lamps at doubling distances ask for one split per lamp, down to the bound.
#[test]
fn uneven_splits_keep_the_depth_bound() -> Result<()> {
    for count in [2_usize, 3, 17, 100] {
        let sources: Vec<_> = (0..count).map(|i| source((i as f32).exp2(), 0., 1.)).collect();
        let tree = Tree::build(&sources, Splits::Cheapest)?;
        assert_eq!(tree.nodes.len(), 2 * count - 1);
        assert!(depth(&tree) <= LEVELS, "{count} lamps: {} levels", depth(&tree));
    }
    Ok(())
}
#[test]
#[ignore = "timing only"]
fn build_time() -> Result<()> {
    for count in [1024_usize, 4096, 65536] {
        let sources: Vec<_> = (0..count).map(|i| {
            let hash = (i as u32).wrapping_mul(0x9e37_79b1);
            Source { cone: Some((-Vec3::Y, std::f32::consts::FRAC_PI_2)), ..source((hash >> 16) as f32, (hash & 0xffff) as f32, 1.) }
        }).collect();
        let start = std::time::Instant::now();
        for _ in 0..10 { std::hint::black_box(Tree::build(&sources, Splits::Cheapest)?); }
        eprintln!("{count} lamps: {:.2} ms", start.elapsed().as_secs_f64() * 100.);
    }
    Ok(())
}

fn dispatch(r: &Renderer, tree: &Tree, body: &str, count: u32) -> Result<Vec<[f32; 4]>> {
    let native = medium::Native {
        includes: vec![PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("shaders")],
        ..Default::default()
    };
    // Include the production implementation so boundary probes can inspect its
    // private partition helper without making that helper a public shader API.
    let source = format!(
        "#include \"light_tree.slang\"\nimport vork_constants;\n[[vk::binding(0,0)]] StructuredBuffer<LightTreeNode> nodes;\n[[vk::binding(1,0)]] RWStructuredBuffer<float4> output;\n{body}"
    );
    let entries = [
        pipelines::buffer_entry(
            0,
            wgpu::ShaderStages::COMPUTE,
            wgpu::BufferBindingType::Storage { read_only: true },
        ),
        pipelines::buffer_entry(
            1,
            wgpu::ShaderStages::COMPUTE,
            wgpu::BufferBindingType::Storage { read_only: false },
        ),
    ];
    let (pipeline,errors) = medium::test_loop_pipeline(r, &source, &native, &entries, (1, 1, 1))?;
    let nodes = init(
        &r.device,
        "light tree",
        bytemuck::cast_slice(&tree.nodes),
        wgpu::BufferUsages::STORAGE,
    );
    let size = u64::from(count) * 16;
    let output = r.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("light tree results"),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = r.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            entry(0, nodes.as_entire_binding()),
            entry(1, output.as_entire_binding()),entry(2,errors.as_entire_binding()),
        ],
    });
    let mut encoder = r.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(count, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, size);
    r.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    readback.map_async(wgpu::MapMode::Read, .., move |v| {
        let _ = tx.send(v);
    });
    r.device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    })?;
    rx.recv()??;
    let values = bytemuck::cast_slice(&readback.get_mapped_range(..)).to_vec();
    r.errors.check()?;
    Ok(values)
}
#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn weighted_remapping_never_enters_a_zero_power_branch() -> Result<()> {
    let r = crate::test_renderer()?;
    // #1186: the old selector remapped a finite coordinate to 1, entered a
    // zero-power branch, and divided 0/0. A zero light contribution then became
    // NaN when divided by the selected probability. Each subtree here has one
    // powered and one dark leaf, so the weighted strategy must avoid dark leaves
    // even immediately below/above the root's partition boundary.
    let sources = [source(0., 0., 1.), source(0., 0., 0.),
        source(100., 0., 1.), source(100., 0., 0.)];
    let tree = Tree::build(&sources, Splits::Halves)?;
    let body = format!(r#"
[shader("compute")][numthreads(1,1,1)] void numerical_test(uint3 id:SV_DispatchThreadID) {{
    float3 point=float3((float(id.x/2u)+.5)/32768.*400.-150.,1.,0.);
    uint2 children=nodes[0].links.xy;
    float split=light_tree_branch(nodes[children.x],nodes[children.y],point);
    bool left=(id.x&1u)==0u;
    float u=asfloat(left ? asuint(split)-1u : asuint(split)+1u);
    var pick=light_tree_pick(nodes,{}u,point,float2(u,.75));
    float expected=REG_LIGHT_TREE_UNIFORM_MIX/4.+(1.-REG_LIGHT_TREE_UNIFORM_MIX)*(left ? split : 1.-split);
    output[id.x]=float4(float(nodes[pick.leaf].source.z),pick.probability/expected,
        light_tree_probability(nodes,pick.leaf,point)/expected,left ? u/split : (u-split)/(1.-split));
}}
"#, tree.nodes.len());
    let values = dispatch(&r, &tree, &body, 65534)?;
    let mut rounded_to_one = 0;
    for (i, v) in values.iter().enumerate() {
        assert_eq!(v[0], if i % 2 == 0 { 0. } else { 2. },
            "weighted selection entered a dark branch at case {i}: {v:?}");
        assert!(v.iter().all(|x| x.is_finite()), "non-finite selection at {i}: {v:?}");
        assert!((v[1]-1.).abs()<3e-5 && (v[2]-1.).abs()<3e-5,
            "sample/replayed probability at {i}: {v:?}");
        rounded_to_one += usize::from(v[3] >= 1.);
    }
    eprintln!("light-tree boundary regression: {} cases, {rounded_to_one} unbounded remaps rounded to 1", values.len());
    Ok(())
}

#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn branch_ratio_preserves_exact_zero_and_unit_endpoints() -> Result<()> {
    let r = crate::test_renderer()?;
    // #6370: Vulkan/SPIR-V OpFDiv only guarantees 2.5 ULP, so x / (x + 0) can
    // evaluate below 1.0 on GPU and let choice = 1 - eps/2 enter a zero-power
    // right branch (or above 1.0 and make 1 - p negative). Verify exact 0/1
    // endpoints and [0, 1] bounds across a wide sweep of mantissas and distances.
    let sources = [
        source(0., 0., 1.),
        source(0., 0., 0.),
        source(100., 0., 0.),
        source(100., 0., 1.),
    ];
    let tree = Tree::build(&sources, Splits::Halves)?;
    let body = r#"
[shader("compute")][numthreads(1,1,1)] void numerical_test(uint3 id:SV_DispatchThreadID) {
    float3 point=float3((float(id.x)+.5)/16384.*400.-150.,1.,0.);
    uint2 root=nodes[0].links.xy;
    uint2 left_children=nodes[root.x].links.xy;
    uint2 right_children=nodes[root.y].links.xy;
    float p_left_only=light_tree_branch(nodes[left_children.x],nodes[left_children.y],point);
    float p_right_only=light_tree_branch(nodes[right_children.x],nodes[right_children.y],point);
    float w=asfloat(0x37800000u + id.x * 513u);
    float r_left=light_tree_branch_ratio(w, 0., .5);
    float r_right=light_tree_branch_ratio(0., w, .5);
    float r_dom=light_tree_branch_ratio(w, w * 1e-10, .5);
    float r_close=light_tree_branch_ratio(w, asfloat(asuint(w) - 1u) * 1e-6, .5);
    bool ratio_ok = r_left == 1. && r_right == 0. && r_dom == 1.
        && r_close >= 0. && r_close <= 1. && isfinite(r_close)
        && light_tree_branch_ratio(0., 0., .25) == .25;
    output[id.x]=float4(p_left_only, p_right_only, ratio_ok ? 1. : 0., r_left);
}
"#;
    let values = dispatch(&r, &tree, body, 16384)?;
    for (i, v) in values.iter().enumerate() {
        assert_eq!(v[0], 1., "powered-left / dark-right branch must equal 1.0 at {i}: {v:?}");
        assert_eq!(v[1], 0., "dark-left / powered-right branch must equal 0.0 at {i}: {v:?}");
        assert_eq!(v[2], 1., "light_tree_branch_ratio endpoint invariant failed at {i}: {v:?}");
    }
    Ok(())
}

#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn compiled_sampler_matches_brute_force_and_reduces_many_light_noise() -> Result<()> {
    let r = crate::test_renderer()?;
    let mut sources = Vec::new();
    for y in 0..32 {
        for x in 0..32 {
            let mut s = source(x as f32 * 4. - 62., y as f32 * 4. - 62., 1.);
            s.identity = sources.len() as u32;
            sources.push(s);
        }
    }
    let tree = Tree::build(&sources, Splits::Halves)?;
    let body = format!(
        r#"
[shader("compute")][numthreads(1,1,1)] void numerical_test(uint3 id:SV_DispatchThreadID) {{
    uint i=id.x; float3 point=float3(1.,3.,0.);
    var pick=light_tree_pick(nodes,{}u,point,float2((float(i%16383u)+.5)/16383.,(float(i/16383u)+.5)/4.));
    output[i]=float4(float(nodes[pick.leaf].source.z),pick.probability,light_tree_probability(nodes,pick.leaf,point),0.);
}}"#,
        tree.nodes.len()
    );
    // Below the 65535 one-dimensional dispatch limit.
    let values = dispatch(&r, &tree, &body, 65532)?;
    let expected = probabilities(&tree, Vec3::new(1., 3., 0.));
    let mut hits = vec![0; 1024];
    for v in values {
        let id = v[0] as usize;
        hits[id] += 1;
        assert!((f64::from(v[1]) / expected[id] - 1.).abs() < 3e-5);
        assert!((v[1] - v[2]).abs() < 1e-7);
    }
    for (n, p) in hits.iter().zip(expected) {
        assert!(
            (f64::from(*n) - 65532. * p).abs() < 8.,
            "frequency mismatch {n} {p}"
        );
    }
    for count in [1, 5, 513] {
        let mut edge: Vec<_> = (0..count)
            .map(|i| {
                source(
                    i as f32,
                    0.,
                    if count == 513 {
                        if i == 512 { 1e38 } else { 0. }
                    } else {
                        [0., 1e38, 1e-30, 2., 3.][i]
                    },
                )
            })
            .collect();
        if count > 1 {
            edge[3].infinite = true;
            edge[3].kind = Kind::Environment;
            edge[4].kind = Kind::Mesh;
        }
        let edge = Tree::build(&edge, Splits::Halves)?;
        let expected = probabilities(&edge, Vec3::new(0., 0., 2.));
        let body = format!(
            r#"
[shader("compute")][numthreads(1,1,1)] void numerical_test(uint3 id:SV_DispatchThreadID) {{
float u=id.x==0?0.:(id.x==1?0.9999999403953552:float(id.x)/4096.);
var p=light_tree_pick(nodes,{}u,float3(0.,0.,2.),float2(u,(float(id.x%4u)+.5)/4.));
output[id.x]=float4(float(nodes[p.leaf].source.z),p.probability,light_tree_probability(nodes,p.leaf,float3(0.,0.,2.)),0.);
}}"#,
            edge.nodes.len()
        );
        let mut seen = vec![false; count];
        for v in dispatch(&r, &edge, &body, 4096)? {
            seen[v[0] as usize] = true;
            assert!(
                (f64::from(v[1]) / expected[v[0] as usize] - 1.).abs() < 3e-5,
                "HDR probability: sample={v:?}, expected={expected:?}"
            );
            assert!((v[1] - v[2]).abs() < 1e-7);
        }
        assert!(
            seen.iter().all(|v| *v),
            "uniform strategy lost source support"
        );
        if count == 1 {
            let body = "[shader(\"compute\")][numthreads(1,1,1)] void numerical_test(uint3 id:SV_DispatchThreadID) {var p=light_tree_pick(nodes,0,float3(0.),float2(0.));output[0]=float4(p.probability,p.leaf==0xffffffffu?1.:0.,0.,0.);}";
            assert_eq!(dispatch(&r, &edge, body, 1)?[0], [0., 1., 0., 0.]);
        }
    }
    // Direct-light images of a Lambertian plane, exact unoccluded point-source
    // integrand. Same source domain/budget for uniform and tree, exhaustive truth.
    for scene in 0..4 {
        let mut scene_sources = sources.clone();
        for (i, s) in scene_sources.iter_mut().enumerate() {
            if scene == 1 {
                s.bounds.0.x *= 0.08;
                s.bounds.1 = s.bounds.0;
            }
            if scene == 2 {
                s.power = if i % 13 == 0 { 100. } else { 0.01 };
            }
            if scene == 3 {
                // Unit rectangles, equivalently two equal-area mesh triangles.
                s.kind = if i % 2 == 0 {
                    Kind::Mesh
                } else {
                    Kind::Analytic
                };
                s.bounds.0 -= Vec3::new(0.5, 0.5, 0.);
                s.bounds.1 += Vec3::new(0.5, 0.5, 0.);
            }
        }
        let tree = Tree::build(&scene_sources, Splits::Halves)?;
        let body = format!(
            r#"
uint hash(uint x) {{x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);}}
float value(float3 p,float3 light) {{float3 d=light-p;float r2=dot(d,d);return {scene}u==3u ? d.z*d.z/(r2*r2) : d.z/(r2*sqrt(r2));}}
float3 center(uint n) {{return .5*nodes[n].lower_power.xyz+.5*nodes[n].upper_infinite.xyz;}}
[shader("compute")][numthreads(1,1,1)] void numerical_test(uint3 id:SV_DispatchThreadID) {{
    uint i=id.x;float3 p=float3((float(i%128u)+.5)/128.*120.-60.,(float(i/128u)+.5)/128.*120.-60.,0.);
    float truth=0.,second=0.;
    for(uint n=0;n<{}u;n++)if(nodes[n].links.x==0xffffffffu) {{
        float mean=0.,square=0.;uint count={scene}u==3u?64u:1u;
        for(uint j=0;j<count;j++) {{
            float3 offset=count==1u?float3(0.):float3((float(j%8u)+.5)/8.-.5,(float(j/8u)+.5)/8.-.5,0.);
            float f=value(p,center(n)+offset)*nodes[n].lower_power.w;mean+=f; square+=f*f;
        }}
        truth+=mean/float(count);second+=square/float(count)*1024.;
    }}
    float tree=0.,uniform=0.;
    for(uint s=0;s<64u;s++) {{
        float u=float(hash(i*64u+s)>>8)*(1./16777216.);
        float3 offset={scene}u==3u?float3(float(hash((i*64u+s)^0x68bc21ebu)>>8)*(1./16777216.)-.5,float(hash((i*64u+s)^0x02e5be93u)>>8)*(1./16777216.)-.5,0.):float3(0.);
        var pick=light_tree_pick(nodes,{}u,p,float2(u,float(hash((i*64u+s)^0x9e3779b9u)>>8)*(1./16777216.)));tree+=value(p,center(pick.leaf)+offset)*nodes[pick.leaf].lower_power.w/pick.probability;
        uint n=0;float v=u;while(nodes[n].links.x!=0xffffffffu) {{uint2 c=nodes[n].links.xy;float q=float(nodes[c.x].links.w)/float(nodes[n].links.w);bool left=v<q;v=left?v/q:(v-q)/(1.-q);n=left?c.x:c.y;}}
        uniform+=value(p,center(n)+offset)*nodes[n].lower_power.w*1024.;
    }}
    output[i]=float4(tree/64.,uniform/64.,truth,max(0.,second-truth*truth));
}}"#,
            tree.nodes.len(),
            tree.nodes.len()
        );
        let values = dispatch(&r, &tree, &body, 128 * 128)?;
        let mut sums = [0.; 3];
        let mut mse = [0.; 2];
        let mut uniform_variance = 0.;
        for v in &values {
            uniform_variance += f64::from(v[3]) / 64.;
            for c in 0..3 {
                sums[c] += f64::from(v[c]);
            }
            for c in 0..2 {
                mse[c] += (f64::from(v[c]) - f64::from(v[2])).powi(2);
            }
        }
        eprintln!(
            "many-light scene {scene} 1024 sources 64 spp: tree/reference={} uniform/reference={} tree/uniform MSE={} uniform energy standard error={}",
            sums[0] / sums[2],
            sums[1] / sums[2],
            mse[0] / mse[1],
            uniform_variance.sqrt() / sums[2]
        );
        assert!((sums[0] / sums[2] - 1.).abs() < 0.02);
        // The deliberately bad uniform proposal can have large mean error at
        // 64 spp. Test against its independently enumerated sampling variance,
        // not a fixed energy tolerance that mistakes variance for bias.
        assert!((sums[1] - sums[2]).abs() < 5. * uniform_variance.sqrt());
        assert!(mse[0] < mse[1] * 0.3);
        if let Ok(dir) = std::env::var("VORK_LIGHT_TREE_EVIDENCE") {
            std::fs::create_dir_all(&dir)?;
            let mut image = image::RgbImage::new(384, 128);
            for (i, v) in values.iter().enumerate() {
                for c in 0..3 {
                    let x = (v[c].max(0.) / (1. + v[c].max(0.))).sqrt();
                    image.put_pixel(
                        (i % 128 + c * 128) as u32,
                        (i / 128) as u32,
                        image::Rgb([(x * 255.) as u8; 3]),
                    );
                }
            }
            image.save(
                std::path::Path::new(&dir)
                    .join(format!("scene-{scene}-tree-uniform-reference.png")),
            )?;
        }
    }
    Ok(())
}

/// Leaves of spread area lights carry an emission cone in the same record
/// words that mark infinite subtrees and right children. The Rust accessors and
/// the shader's light_tree_infinite / light_tree_emission_cone read one layout:
/// a cone leaf is finite, its decoded cone encloses the authored one, and the
/// shader decodes the bytes Rust wrote to the same axis and angle.
#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn emission_cone_leaves_share_one_record_layout() -> Result<()> {
    let r = crate::test_renderer()?;
    let axes = [Vec3::new(0., 0., -1.), Vec3::new(0.3, -0.8, 0.52).normalize(), Vec3::new(-1., 0., 0.)];
    let mut sources: Vec<Source> = axes.iter().enumerate().map(|(i, &axis)| Source {
        emission_cone: Some((axis, 0.01 * (i as f32 + 1.))),
        ..source(i as f32 * 3., 1., 1.)
    }).collect();
    sources.push(source(10., 0., 1.));
    sources.push(Source { infinite: true, ..source(0., 0., 1.) });
    let tree = Tree::build(&sources, Splits::Cheapest)?;
    for (id, s) in sources.iter().enumerate() {
        let leaf = &tree.nodes[tree.leaves[id] as usize];
        assert_eq!(leaf.infinite(), s.infinite, "source {id}");
        match (s.emission_cone, leaf.emission_cone()) {
            (Some((axis, angle)), Some((decoded, widened))) => {
                assert!(axis.angle_between(decoded) + angle <= widened, "source {id}: {axis} {angle} vs {decoded} {widened}");
                assert!(widened < angle + 1e-3, "source {id}: cone widened to {widened}");
            }
            (None, None) => {}
            other => panic!("source {id}: cone {other:?}"),
        }
    }
    let body = format!(r#"
[shader("compute")][numthreads(1,1,1)] void numerical_test(uint3 id:SV_DispatchThreadID) {{
    if(id.x>={}u) return;
    float3 axis;float angle;
    let cone=light_tree_emission_cone(nodes[id.x],axis,angle);
    output[2u*id.x]=float4(axis,angle);
    output[2u*id.x+1u]=float4(float(cone),float(light_tree_infinite(nodes[id.x])),0.,0.);
}}
"#, tree.nodes.len());
    let values = dispatch(&r, &tree, &body, 2 * tree.nodes.len() as u32)?;
    for (i, node) in tree.nodes.iter().enumerate() {
        let (shader, flags) = (values[2 * i], values[2 * i + 1]);
        assert_eq!(flags[1] != 0., node.infinite(), "node {i}");
        match node.emission_cone() {
            Some((axis, angle)) => {
                assert_eq!(flags[0], 1., "node {i}");
                assert!((Vec3::new(shader[0], shader[1], shader[2]) - axis).length() < 1e-5
                    && (shader[3] - angle).abs() < 1e-7, "node {i}: shader {shader:?} vs {axis} {angle}");
            }
            None => assert_eq!(flags[0], 0., "node {i}"),
        }
    }
    Ok(())
}
/// A choice reads both children from their parent's pair record: each box is
/// enclosed, and links, lamps, powers, cones and flags are those of the nodes.
/// A walk then draws every lamp as often as it says, and the parent walk from a
/// lamp gives the same probability.
#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn pair_records_describe_the_children_and_replay_the_pick() -> Result<()> {
    let r = crate::test_renderer()?;
    let spot = |x: f32, tilt: f32| {
        let axis = Vec3::new(tilt, -1., 0.).normalize();
        Light {
            position: [x, 3., 0., 2.], direction: axis.extend(0.9).to_array(), radiance: [1. + x.abs(); 4],
            params: [0., 0.05, 0., 0.], ..Light::zeroed()
        }
    };
    let panel = |x: f32| Light {
        position: [x, 4., 1., 3.], direction: [0., -1., 0., 0.], radiance: [2.; 4],
        emitter_u: [0.3, 0., 0., 0.], emitter_v: [0., 0., 0.2, 0.], ..Light::zeroed()
    };
    let mut lights: Vec<_> = (0..9).map(|i| spot(i as f32 * 0.5, i as f32 * 0.01)).collect();
    lights.extend((0..12).map(|i| panel(-20. - i as f32 * i as f32)));
    lights.push(Light { direction: [0., -1., 0., 0.], radiance: [0.5; 4], ..Light::zeroed() });
    let records = crate::lights::distribution::records(&lights, Splits::Cheapest)?;
    let nodes = 2 * lights.len() - 1;
    assert_eq!(records.len(), 2 * nodes);
    let half = |bits: u32| half::f16::from_bits(bits as u16).to_f32();
    let mut cones = 0;
    for (index, node) in records[..nodes].iter().enumerate().filter(|(_, node)| node.links[0] != u32::MAX) {
        let pair = records[nodes + index];
        for (child, center, packed) in [(node.links[0], pair.lower_power, pair.links), (node.links[1], pair.upper_infinite, pair.source)] {
            let child_node = records[child as usize];
            assert_eq!(packed[3] & 0x3fff_ffff, child);
            assert_eq!(packed[3] >> 31 != 0, child_node.links[3] == 1);
            assert_eq!(packed[3] >> 30 & 1 != 0, child_node.infinite());
            assert_eq!(center[3], child_node.lower_power[3]);
            if child_node.links[3] == 1 {
                assert_eq!(packed[0], child_node.source[1]);
                continue;
            }
            let extent = [half(packed[0]), half(packed[0] >> 16), half(packed[1])];
            for axis in 0..3 {
                let width = child_node.upper_infinite[axis] - child_node.lower_power[axis];
                assert!(2. * extent[axis] >= width * 0.99999 && 2. * extent[axis] <= width * 1.002 + 1e-6);
            }
            let cosine = half(packed[1] >> 16);
            if child_node.source[0] == 0 {
                assert_eq!(cosine, 0.);
                assert_eq!(packed[2], child_node.source[2]);
            } else {
                cones += 1;
                let exact = f32::from_bits(child_node.source[1]);
                assert!(cosine < exact && cosine > exact - 0.01, "{cosine} vs {exact}");
            }
        }
    }
    assert!(cones > 0, "spotlights share an enclosing cone");
    let tree = Tree { nodes: records, leaves: Vec::new() };
    let body = format!(r#"
struct Guide : ILightTreePairImportance {{
    float weight(LightTreeChild c) {{ return c.center_power.w/(1.+dot(c.center_power.xyz,c.center_power.xyz)); }}
    float branch(LightTreeChild a,LightTreeChild b,float fallback) {{ return light_tree_branch_ratio(weight(a),weight(b),fallback); }}
}};
[shader("compute")][numthreads(1,1,1)] void numerical_test(uint3 id:SV_DispatchThreadID) {{
    Guide guide={{}};
    let u=float2((float(id.x%4096u)+.5)/4096.,(float(id.x/4096u)+.5)/16.);
    let pick=light_tree_pair_pick<Guide>(nodes,guide,u,.25);
    output[id.x]=float4(float(pick.identity),pick.probability,light_tree_pair_probability<Guide>(nodes,pick.leaf,guide,.25),
        nodes[pick.leaf].source.y==pick.identity ? 1. : 0.);
}}
"#);
    let values = dispatch(&r, &tree, &body, 65535)?;
    let mut drawn = vec![(0, 0.); lights.len()];
    for v in &values {
        assert_eq!(v[3], 1., "the walk ends at its lamp's leaf");
        assert!((v[1] / v[2] - 1.).abs() < 1e-5, "pick {} replay {}", v[1], v[2]);
        let lamp = &mut drawn[v[0] as usize];
        *lamp = (lamp.0 + 1, v[1]);
    }
    assert!((drawn.iter().map(|d| d.1).sum::<f32>() - 1.).abs() < 1e-4, "every lamp is reached");
    for (count, probability) in drawn {
        assert!((count as f32 / values.len() as f32 - probability).abs() < 2e-3, "{count} draws at {probability}");
    }
    Ok(())
}
/// A group's stored facing is the power-weighted mean of its one-sided lamps'
/// axes, and the shader reads back the direction Rust wrote.
#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn group_facing_is_the_mean_emission_axis() -> Result<()> {
    let r = crate::test_renderer()?;
    let down = Vec3::new(0., -1., 0.);
    let tilted = Vec3::new(0.6, -0.8, 0.);
    // Pairs far apart in x, so that each pair becomes one subtree of the root.
    let pairs = [
        ([(down, 1.), (down, 1.)], down),
        ([(down, 3.), (tilted, 1.)], (down * 3. + tilted) / 4.),
        ([(down, 1.), (-down, 1.)], Vec3::ZERO),
        ([(down, 1.), (Vec3::ZERO, 1.)], down * 0.5),
    ];
    for (lamps, mean) in pairs {
        let mut sources: Vec<Source> = lamps.iter().enumerate()
            .map(|(i, &(facing, power))| Source { facing, mirrored: [i == 1, false], ..source(i as f32 * 0.1, 0., power) }).collect();
        sources.extend([source(100., 0., 1.), source(100.1, 0., 1.)]);
        let mut tree = Tree::build(&sources, Splits::Cheapest)?;
        let group = tree.nodes[tree.leaves[0] as usize].links[2];
        assert_eq!(group, tree.nodes[tree.leaves[1] as usize].links[2]);
        assert_ne!(group, 0, "the root keeps its light-link flag in this lane");
        assert_eq!(tree.nodes[0].source[2], 0);
        let child = &tree.nodes[group as usize];
        let pair = Node::pair([(group, child); 2], |_| unreachable!("no spotlights"));
        tree.nodes.push(pair);
        let pair = tree.nodes.len() - 1;
        let body = format!(r#"
[shader("compute")][numthreads(1,1,1)] void numerical_test(uint3 id:SV_DispatchThreadID) {{
    let child=LightTreeChild(nodes[{pair}].lower_power,nodes[{pair}].links);
    if(id.x==0u) output[0]=float4(child.axis,dot(select(child.mirrored,float2(1.),float2(0.)),float2(1.,2.)));
}}
"#);
        let output = dispatch(&r, &tree, &body, 1)?[0];
        assert_eq!(output[3], 1., "one lamp shows in reflections, none in refractions");
        let shader = Vec3::from_slice(&output);
        assert!((shader - mean).abs().max_element() < 1.5e-3, "{shader} vs {mean}");
    }
    Ok(())
}
