//! Resolve selected mesh rows while the installer's glTF buffers are live.
use crate::{import, install::EvalNode};
use anyhow::{Context, Result, ensure};
use vork_scene::v2::{NodeKind, Scene};

pub(crate) struct Part {
    pub owner: usize,
    pub child: usize,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
    pub source_vertices: Option<Vec<u32>>,
}

pub(crate) fn selections(
    scene: &Scene,
    nodes: &[EvalNode],
) -> std::collections::BTreeMap<usize, Vec<(String, String)>> {
    let mut out = std::collections::BTreeMap::<_, Vec<_>>::new();
    for address in super::names(scene) {
        if nodes.iter().any(|n| n.node.name == address) {
            continue;
        }
        let asset = |key: &str| {
            nodes
                .iter()
                .position(|n| n.node.name == key && matches!(n.node.kind, NodeKind::Asset { .. }))
        };
        if let Some((owner, selector)) =
            vork_scene::v2::asset_selector(&address, |key| asset(key).is_some())
        {
            out.entry(asset(owner).unwrap())
                .or_default()
                .push((address.clone(), selector.to_owned()));
        }
    }
    out
}

impl Part {
    pub(crate) fn read(
        owner: usize,
        child: usize,
        doc: &gltf::Document,
        buffers: &[gltf::buffer::Data],
    ) -> Result<Self> {
        let node = doc.nodes().nth(child).context("missing imported node")?;
        let mesh = node.mesh().context("select a mesh-bearing child")?;
        let mut part = Self {
            owner,
            child,
            positions: vec![],
            normals: vec![],
            indices: vec![],
            source_vertices: None,
        };
        let mut authored = 0u32;
        for primitive in mesh.primitives().filter(import::is_triangle_primitive) {
            let source = import::TrianglePositions::read(&primitive, buffers)?;
            let base = u32::try_from(part.positions.len())?;
            let rows = if primitive.get(&gltf::Semantic::Normals).is_some() { source.positions.len() } else { source.indices.len() };
            import::memory::admit(format_args!("Primitive {}", primitive.index()), &[(rows, 24 + 4), (source.indices.len(), 4)])?;
            let first = authored;
            authored = first
                .checked_add(u32::try_from(source.positions.len())?)
                .context("too many imported vertices")?;
            if first != base && part.source_vertices.is_none() {
                part.source_vertices = Some((0..base).collect());
            }
            if let Some(normals) = primitive
                .reader(|b| Some(&buffers[b.index()]))
                .read_normals()
            {
                ensure!(
                    normals.len() == source.positions.len(),
                    "NORMAL count differs from POSITION"
                );
                if let Some(ids) = &mut part.source_vertices {
                    ids.extend(first..authored);
                }
                part.positions.extend(source.positions);
                part.normals.extend(normals);
                for index in source.indices {
                    part.indices.push(
                        base.checked_add(index)
                            .context("too many imported vertices")?,
                    );
                }
            } else {
                for (i, normal) in
                    crate::geometry::flat_corners(&source.indices, |i| source.positions[i as usize])
                {
                    let row = u32::try_from(part.positions.len())?;
                    let id = first + i;
                    if id != row || part.source_vertices.is_some() {
                        part.source_vertices
                            .get_or_insert_with(|| (0..row).collect())
                            .push(id);
                    }
                    part.indices.push(row);
                    part.positions.push(source.positions[i as usize]);
                    part.normals.push(normal);
                }
            }
        }
        ensure!(
            !part.indices.is_empty(),
            "select a child with triangle primitives"
        );
        Ok(part)
    }
}

/// Materialize the one placement a collider handle can denote. Keep its
/// transform between the group and its children, including under nonuniform scale.
fn place_colliders<'a>(
    nodes: &mut [vork_scene::v2::Node],
    scene: &Scene,
    base: &std::path::Path,
    names: &std::collections::HashSet<&'a str>,
) -> Result<Option<&'a str>> {
    use crate::buffers::{AttributeData, InstanceTransforms};
    let mut selected = None;
    for node in nodes {
        let child = place_colliders(&mut node.children, scene, base, names)?;
        if let (
            Some(name),
            NodeKind::Node {
                instances: Some(definition),
            },
        ) = (child, &node.kind)
        {
            let mut data = std::collections::BTreeMap::new();
            for column in definition.ids.iter().chain(definition.attributes.values()) {
                let rows = AttributeData::decode_for_scene(scene, column, base)?;
                ensure!(
                    rows.count() == 1 && !scene.writes_buffer(column),
                    "geometry reference {name:?}: require one fixed placement; put each collider instance on its own named node"
                );
                data.insert(column.as_str(), rows);
            }
            let transforms = InstanceTransforms::new(definition, |key| {
                data.get(key).context("missing placement column")
            })?;
            let (scale, rotation, translation) = transforms.components(0)?;
            let mut placed: vork_scene::v2::Node =
                serde_json::from_value(serde_json::json!({"type":"node"}))?;
            placed.transform.scale = scale.to_array();
            placed.transform.rotation = Some(rotation.to_array());
            placed.transform.translation = translation.to_array();
            placed.children = std::mem::take(&mut node.children);
            node.children.push(placed);
            node.kind = NodeKind::Node { instances: None };
        }
        selected = selected
            .or(child)
            .or_else(|| names.get(node.name.as_str()).copied());
    }
    Ok(selected)
}

type NamedNodes<'a> = std::collections::BTreeMap<&'a str, &'a vork_scene::v2::Node>;

fn named_nodes(scene: &Scene) -> NamedNodes<'_> {
    let mut named = std::collections::BTreeMap::new();
    scene.visit_space_nodes(|node, _| {
        named.insert(node.name.as_str(), node);
    });
    named
}

fn part_selector<'a>(named: &NamedNodes<'_>, name: &'a str) -> Option<(&'a str, &'a str)> {
    if named.contains_key(name) {
        return None;
    }
    vork_scene::v2::asset_selector(name, |key| {
        named
            .get(key)
            .is_some_and(|n| matches!(n.kind, NodeKind::Asset { .. }))
    })
}

/// Sample the solver's placements at t0. Preserve the requested handle even
/// when the CPU scene gives the selected child a different display name.
pub(crate) fn collider_poses(
    scene: &Scene,
    base: &std::path::Path,
    names: &[&str],
    t0: &vork_time::Clock,
) -> Result<Vec<(String, glam::Mat4)>> {
    let named = named_nodes(scene);
    let roots = names
        .iter()
        .map(|&name| part_selector(&named, name).map_or(name, |(owner, _)| owner))
        .collect();
    let mut view = scene.clone();
    place_colliders(&mut view.nodes, scene, base, &roots)?;
    let cpu = crate::ask::evaluation::CpuScene::new(view.into(), base, Default::default(), None)?;
    let pose = cpu.sample(&vork_time::Request::from(t0))?;
    let mut identities = std::collections::HashMap::new();
    let mut result = Vec::with_capacity(names.len());
    for &name in names {
        let index = if let Some((owner, selector)) = part_selector(&named, name) {
            let root = cpu.node(owner)?;
            let asset = cpu
                .assets
                .iter()
                .position(|asset| asset.owner == root)
                .with_context(|| format!("missing collider asset {owner:?}"))?;
            let ids = match identities.entry(asset) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(entry) => entry.insert(
                    import::identity::nodes(&cpu.imports[asset].document, false)?,
                ),
            };
            let child = ids.resolve(selector)?;
            cpu.nodes
                .iter()
                .position(|n| {
                    n.embedded
                        .is_some_and(|(a, i, _, _)| a == asset && i == child)
                })
                .with_context(|| format!("missing collider {name:?}"))?
        } else {
            cpu.node(name)?
        };
        result.push((name.to_owned(), pose.worlds[index]));
    }
    Ok(result)
}

/// Supply rest topology to std builders and receipt regeneration. Their
/// working scene is private: only the original addresses reach the solver.
pub fn simulation_parts(
    scene: &Scene,
    base: &std::path::Path,
    names: &std::collections::HashSet<&str>,
) -> Result<Option<vork_std::sim::ImportedParts>> {
    use vork_scene::v2::Node;
    fn find<'a>(nodes: &'a mut [Node], name: &str) -> Option<&'a mut Node> {
        for node in nodes {
            if node.name == name {
                return Some(node);
            }
            if let Some(child) = find(&mut node.children, name) {
                return Some(child);
            }
        }
        None
    }
    fn placed(nodes: &[Node], names: &std::collections::HashSet<&str>, inside: bool) -> bool {
        nodes.iter().any(|node| {
            (inside && names.contains(node.name.as_str()))
                || placed(
                    &node.children,
                    names,
                    inside || matches!(node.kind, NodeKind::Node { instances: Some(_) }),
                )
        })
    }
    let mut view = placed(&scene.nodes, names, false).then(|| scene.clone());
    if !names.iter().any(|name| name.contains('/')) && view.is_none() {
        return Ok(None);
    }
    let named = named_nodes(scene);
    let mut columns = std::collections::BTreeMap::new();
    let mut moving = std::collections::HashSet::new();
    let mut deforming = std::collections::HashSet::new();
    for &name in names {
        let Some((owner, selector)) = part_selector(&named, name) else {
            continue;
        };
        let NodeKind::Asset { file, .. } = &named[owner].kind else {
            unreachable!()
        };
        let path = base.join(file);
        let load = || -> Result<_> {
            let gltf::Gltf { document, blob } = import::open(&path)?;
            let identities = import::identity::nodes(&document, false)?;
            let child = identities.resolve(selector)?;
            let buffers = import::buffers(&document, path.parent(), blob)?;
            let part = Part::read(0, child, &document, &buffers)?;
            let mut chain = Vec::new();
            for (node, depth) in import::SelectedNodes::new(&document)?.nodes(&document) {
                chain.truncate(depth);
                let local = crate::animation::fk::gltf_local(&node);
                chain.push((node.index(), local));
                if node.index() == child {
                    break;
                }
            }
            ensure!(
                chain.last().is_some_and(|(i, _)| *i == child),
                "child is outside the selected scene"
            );
            let node = document.nodes().nth(child).context("missing child")?;
            // A fixed bake can bypass runtime geometry admission. Resolve
            // asset-wide and child-specific overrides exactly as install does.
            let slots = import::bindings::MaterialSlots::new(&named[owner].kind, Some(&document))?;
            let mesh = node.mesh().context("select a mesh child")?;
            let bindings = mesh.primitives().filter_map(|primitive| {
                slots
                    .on_node(child, primitive.material().index())
                    .map(|material| (name, material))
            });
            if let Some((_, material)) =
                crate::programs::displacing_material(scene, base, bindings)?
            {
                anyhow::bail!(
                    "material {material:?} displaces geometry; use an undisplaced GLB mesh or a static proxy"
                );
            }
            // Imported tracks may use a different alias for this child or
            // move an ancestor. Resolve them against the same document index.
            let affects_part = |selector: &str| -> Result<bool> {
                let index = identities.resolve(selector)?;
                Ok(chain.iter().any(|(i, _)| *i == index))
            };
            // IK solves after local tracks, including when only the goal moves.
            let mut tracked = false;
            for joint in named[owner].rig.iter().flat_map(|rig| &rig.ik) {
                if affects_part(joint)? {
                    tracked = true;
                    break;
                }
            }
            scene.visit_pose_sources(|asset, selector, clip| {
                if asset == owner {
                    tracked |= clip || selector.map(affects_part).transpose()?.unwrap_or(false);
                }
                Ok(())
            })?;
            let changes_shape =
                node.skin().is_some() || mesh.primitives().any(|p| p.morph_targets().len() > 0);
            Ok((part, chain, tracked, changes_shape))
        };
        let (part, chain, tracked, changes_shape) =
            load().with_context(|| format!("geometry reference {name:?}"))?;
        let view = view.get_or_insert_with(|| scene.clone());
        let mut key = format!("__import_{name}");
        while view.geometry.contains_key(&key)
            || ["p", "n", "i"]
                .iter()
                .any(|s| view.buffers.contains_key(&format!("{key}_{s}")))
        {
            key.push('_');
        }
        let [pos, normal, index] = ["p", "n", "i"].map(|s| format!("{key}_{s}"));
        use vork_scene::v2::{Buffer, BufferType};
        for (key, element_type, rows) in [
            (
                &pos,
                BufferType::Vec3,
                bytemuck::cast_slice(&part.positions).to_vec(),
            ),
            (
                &normal,
                BufferType::Vec3,
                bytemuck::cast_slice(&part.normals).to_vec(),
            ),
            (&index, BufferType::U32, part.indices),
        ] {
            let count = u32::try_from(rows.len() / element_type.width())?;
            view.buffers.insert(
                key.clone(),
                Buffer {
                    element_type,
                    data: None,
                    file: None,
                    grid: None,
                    dims: Some([count, 1, 1]),
                    offset: 0,
                    count: None,
                },
            );
            columns.insert(key.clone(), std::sync::Arc::new(rows));
        }
        let shape: vork_scene::v2::Geometry = serde_json::from_value(serde_json::json!({
            "attributes":{"POSITION":pos,"NORMAL":normal},"indices":index
        }))?;
        let mut mesh: Node =
            serde_json::from_value(serde_json::json!({"type":"mesh","name":name,"geometry":key}))?;
        if changes_shape {
            deforming.insert(name.to_owned());
        }
        if tracked || changes_shape {
            moving.insert(name.to_owned());
        }
        for (depth, (_, local)) in chain.into_iter().enumerate().rev() {
            ensure!(
                local.exact.is_none(),
                "geometry reference {name:?}: bake sheared GLB transforms before building the solver"
            );
            mesh.transform = local.local;
            if depth > 0 {
                let mut parent: Node = serde_json::from_value(serde_json::json!({"type":"node"}))?;
                parent.children.push(mesh);
                mesh = parent;
            }
        }
        view.geometry.insert(key, shape);
        find(&mut view.nodes, owner)
            .context("missing asset placement")?
            .children
            .push(mesh);
    }
    if let Some(view) = &mut view {
        place_colliders(&mut view.nodes, scene, base, names)?;
    }
    Ok(view.map(|scene| vork_std::sim::ImportedParts {
        scene,
        columns,
        moving,
        deforming,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn geometry_reference_concatenates_primitives_and_resolves_instances() -> Result<()> {
        let primitive = json!({"attributes":{"POSITION":0}});
        let doc = gltf::Gltf::from_slice(&serde_json::to_vec(&json!({
            "asset":{"version":"2.0"}, "scene":0, "scenes":[{"nodes":[0,1]}],
            "nodes":[{"name":"wing","mesh":0},{"name":"wing","mesh":0,"scale":[2,2,2]}],
            "meshes":[{"primitives":[primitive,primitive]}],
            "buffers":[{"byteLength":36}],
            "bufferViews":[{"buffer":0,"byteLength":36}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3",
                          "min":[0,0,0],"max":[1,1,0]}]
        }))?)?
        .document;
        let ids = import::identity::nodes(&doc, false)?;
        let ambiguous = ids.resolve("wing").unwrap_err().to_string();
        assert!(
            ambiguous.contains("#0") && ambiguous.contains("#1"),
            "{ambiguous}"
        );
        assert!(
            ids.resolve("wign")
                .unwrap_err()
                .to_string()
                .contains("wing")
        );
        let data = gltf::buffer::Data(
            bytemuck::cast_slice(&[0f32, 0., 0., 1., 0., 0., 0., 1., 0.]).to_vec(),
        );
        for index in 0..2 {
            let child = ids.resolve(&format!("#{index}"))?;
            let part = Part::read(3, child, &doc, std::slice::from_ref(&data))?;
            assert_eq!(part.child, index);
            assert_eq!(part.indices, [0, 1, 2, 3, 4, 5]);
            assert_eq!(part.positions[4], [1., 0., 0.]);
            assert_eq!(part.normals, [[0., 0., 1.]; 6]);
        }
        Ok(())
    }

    #[test]
    fn geometry_reference_builder_view_preserves_the_scene_and_node_chain() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let data = [0f32, 0., 0., 1., 0., 0., 0., 1., 0.];
        std::fs::write(dir.path().join("rows.bin"), bytemuck::cast_slice(&data))?;
        std::fs::write(
            dir.path().join("model.gltf"),
            serde_json::to_vec(&json!({
                "asset":{"version":"2.0"}, "scene":0, "scenes":[{"nodes":[0]}],
                "nodes":[{"scale":[2,3,1],"children":[1,2]},
                    {"name":"wing","translation":[1,1,0],"mesh":0},
                    {"name":"arm","translation":[1,0,0],"children":[3]},
                    {"name":"tip","translation":[1,0,0]}],
                "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
                "buffers":[{"uri":"rows.bin","byteLength":36}],
                "bufferViews":[{"buffer":0,"byteLength":36}],
                "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3",
                              "min":[0,0,0],"max":[1,1,0]}]
            }))?,
        )?;
        let scene: Scene = vork_scene::v2::from_test_value(json!({"version":2,"nodes":[
            {"type":"asset","file":"model.gltf","name":"plane"}
        ]}))?;
        let vork_std::sim::ImportedParts {
            scene: view,
            columns,
            ..
        } = simulation_parts(&scene, dir.path(), &["plane/wing"].into())?.unwrap();
        assert!(scene.nodes[0].children.is_empty());
        let parent = &view.nodes[0].children[0];
        let child = &parent.children[0];
        assert_eq!(child.name, "plane/wing");
        assert_eq!(
            (parent.transform.matrix() * child.transform.matrix())
                .w_axis
                .truncate()
                .to_array(),
            [2., 3., 0.]
        );
        view.admit_geometry_reference(child)?;
        let NodeKind::Mesh { geometry, .. } = &child.kind else {
            unreachable!()
        };
        let g = &view.geometry[geometry];
        assert_eq!(
            columns[&g.attributes["POSITION"]].as_slice(),
            data.map(f32::to_bits)
        );
        let clipped: Scene = vork_scene::v2::from_test_value(json!({"version":2,"nodes":[
            {"type":"asset","file":"model.gltf","name":"plane",
             "animation":[{"clip":{"target":"plane"}}]}
        ]}))?;
        let parts = simulation_parts(&clipped, dir.path(), &["plane/wing"].into())?.unwrap();
        assert!(parts.moving.contains("plane/wing"));
        let rigged: Scene = vork_scene::v2::from_test_value(json!({"version":2,"nodes":[
            {"type":"asset","file":"model.gltf","name":"plane",
             "rig":[{"ik":["#0","arm","tip"],"target":"goal"}]},
            {"type":"node","name":"goal","translation":[0,1,0]}
        ]}))?;
        let parts = simulation_parts(&rigged, dir.path(), &["plane/wing"].into())?.unwrap();
        assert!(parts.moving.contains("plane/wing"));
        let error = simulation_parts(&scene, dir.path(), &["plane/wign"].into())
            .err()
            .unwrap();
        let message = format!("{error:#}");
        assert!(
            message.contains("plane/wign") && message.contains("wing"),
            "{message}"
        );
        Ok(())
    }

    #[test]
    fn geometry_reference_builds_imported_colliders() -> Result<()> {
        let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/assets");
        let mut scene = json!({"version":2,"geometry":{"piece":{"std":"box","size":[1,2,3]}},
            "nodes":[{"type":"asset","name":"set","file":"B-blocking.glb"}]});
        let build = |kind: &str, input: serde_json::Value| -> Result<_> {
            let request = vork_std::sim::parse_request(kind, &input.to_string())?;
            let result =
                vork_std::sim::evaluate_parsed(kind, request, &base, Some(simulation_parts))?
                    .into_inline();
            crate::validate_sim_builder(kind, &result, &base)?;
            Ok(result)
        };
        for shape in ["triangle_mesh", "convex_decomposition"] {
            let mut rigid = scene.clone();
            if shape == "convex_decomposition" {
                rigid["animation"] = json!([{"tracks":[{"path":["nodes","set","nodes","box-0","translation"],"keys":[[0,[0,0,0]],[1,[1,0,0]]]}]}]);
            }
            let result = build(
                "rigid",
                json!({"scene":rigid,"options":{"name":"load",
                "body":[{"geometry":"piece","shape":{"type":"box","size":[1,2,3]}}],
                "collider":[{"node":"set/box-0","shape":{"type":shape}}]}}),
            )?;
            if shape == "triangle_mesh" {
                assert_eq!(result["scene"]["programs"]["load_sample_0"]["dispatch"], 12);
            }
        }
        let mut displaced = scene.clone();
        displaced["programs"] = json!({"bump":{"source":"import vork; struct Inputs {}; float3 displace(DisplacementContext c,Inputs i){return float3(0,0,c.POSITION.x*.1);} Closure surface(ShadingContext c,Inputs i){return unlit(float3(.5));}"}});
        displaced["materials"] = json!({"raised":{"program":"bump"}});
        displaced["nodes"][0]["nodes"] = json!({"box-0":{"materials":{"*":"raised"}}});
        let error = build(
            "smoke",
            json!({"scene":displaced,"options":{"name":"gas","collider":["set/box-0"]}}),
        )
        .unwrap_err();
        let message = format!("{error:#}");
        assert!(
            message.contains("set/box-0") && message.contains("undisplaced"),
            "{message}"
        );
        let mut placed = scene.clone();
        placed["buffers"] = json!({"rows":{"type":"vec3","data":[[7,0,0]]}});
        placed["nodes"] = json!([{"type":"node","name":"group","instances":{"attributes":{"TRANSLATION":"rows"}},"children":scene["nodes"]}]);
        let smoke = |scene: &serde_json::Value| {
            build(
                "smoke",
                json!({"scene":scene,"options":{"name":"gas","collider":["set/box-0"]}}),
            )
        };
        let first_x = |result: &serde_json::Value| {
            result["scene"]["buffers"]["gas_collider_0_fixed_positions"]["data"][0][0]
                .as_f64()
                .unwrap()
        };
        assert_eq!(first_x(&smoke(&placed)?) - first_x(&smoke(&scene)?), 7.);
        placed["buffers"]["rows"]["data"] = json!([[7, 0, 0], [8, 0, 0]]);
        assert!(format!("{:#}", smoke(&placed).unwrap_err()).contains("set/box-0"));
        scene["animation"] = json!([{"tracks":[{"path":["nodes","set","nodes","#0","translation"],
            "keys":[[0,[0,0,0]],[1,[1,0,0]]]}]}]);
        // Check each proxy separately to stay within smoke's motion budget.
        for (name, fixed) in [("set/box-0", false), ("set/box-1", true)] {
            let result = build(
                "smoke",
                json!({"scene":scene,"options":{"name":"gas","collider":[name]}}),
            )?;
            let buffers = &result["scene"]["buffers"];
            assert_eq!(
                buffers.get("gas_collider_0_fixed_positions").is_some(),
                fixed,
                "{name}"
            );
        }
        Ok(())
    }

    #[test]
    fn geometry_reference_reads_skinned_fox() -> Result<()> {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/assets/Fox.glb");
        let gltf::Gltf { document, blob } = import::open(&path)?;
        let buffers = import::buffers(&document, path.parent(), blob)?;
        let child = import::identity::nodes(&document, false)?.resolve("fox")?;
        let part = Part::read(0, child, &document, &buffers)?;
        assert!(part.positions[117][2] < -80.);
        assert_eq!(part.positions.len(), part.normals.len());
        Ok(())
    }
}
