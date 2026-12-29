// Object-private storage for the connected compute dependency slice feeding a
// geometry stream. Pages are packed by the existing source page partition, so
// privatizing state does not increase a program's storage binding count.
struct GeometryScope {
    /// Draw splitting may give one authored object several render slots.
    objects: BTreeSet<u32>,
    node: usize,
    geometry: String,
    instance: Option<u32>,
    programs: BTreeSet<String>,
    outputs: BTreeSet<String>,
    buffers: ProgramBuffers,
    /// Local binding page to the canonical cursor/checkpoint page.
    pages: Vec<usize>,
}

pub(crate) fn geometry_solver_dependencies(
    scene: &v2::Scene,
    names: BTreeSet<String>,
) -> (BTreeSet<String>, BTreeSet<String>) {
    // Programs sharing object-private buffers must execute against the same pages.
    solver_slice(scene, names, |_, _| true)
}

/// How the frame programs of a scene behave between output frames.
#[derive(Default)]
struct FramePoses {
    /// Those that run again at a requested time.
    poses: BTreeMap<String, Pose>,
    /// Those that continue from what an earlier frame stored, or read a program
    /// that does. Under an open shutter their `dt` reaches up to the sample.
    stepped: BTreeSet<String>,
    blur: BlurGaps,
}
/// Nodes whose frame programs cannot give them the motion blur of an open shutter.
#[derive(Default)]
pub(crate) struct BlurGaps {
    /// Nothing they are placed by follows the shutter: one sharp pose a frame.
    pub(crate) held: Vec<String>,
    /// They follow it, except for steps added to stored state without `dt`.
    pub(crate) partial: Vec<String>,
}

fn frame_poses(scene: &v2::Scene, prepared: &Prepared, sources: &[Option<&v2::Node>]) -> Result<FramePoses> {
    // A frame reader of simulation state shares storage with its producer.
    // Only writers of needed columns and their dependencies affect the sample pose.
    let writers = |names: BTreeSet<String>| solver_slice(scene, names,
        |program, buffer| scene.compute_binding_writable(program, buffer)).0;
    let surfaces = scene.geometry.values()
        .filter(|g| matches!(g.topology, v2::Topology::Triangles | v2::Topology::Curves))
        .filter_map(|g| g.attributes.get("POSITION").cloned()).collect();
    let mut result = FramePoses {
        poses: writers(surfaces).into_iter().map(|name| (name, Pose::Surface)).collect(),
        ..Default::default()
    };
    let opens = scene.render.motion_blur.as_ref().is_some_and(|blur| blur.shutter > 0.)
        || scene.track_targets()?.into_iter().flatten()
            .any(|target| matches!(target, v2::TrackTarget::Render(v2::RenderProperty::MotionBlurShutter)));
    if !opens { return Ok(result); }

    let animated = crate::materials::animated_inputs(scene)?;
    let frame_programs: BTreeMap<_, _> = scene.compute_materials()
        .filter(|(_, _, program)| program.schedule == Some(ComputeSchedule::Frame))
        .map(|(name, material, _)| (name, material)).collect();
    let units = |name: &String| prepared.iter().filter(|((unit, _), _)| unit == name).map(|(_, unit)| unit).collect::<Vec<_>>();
    let recorded = scene.take_destinations();

    // The frame programs that read, directly or through others, what each one stores.
    // Literal indices can prove that a source row never changes. For
    // data-dependent addresses retain the conservative whole-buffer edge.
    let accessed = |name: &String, stores: bool| {
        let mut rows = BTreeSet::new();
        for unit in units(name) {
            let accesses = if stores { &unit.artifact.stores } else { &unit.artifact.loads };
            for (alias, buffer) in frame_programs[name].buffer_inputs() {
                for (key, row) in accesses {
                    if key == alias { rows.insert((buffer, *row, false)); }
                    if !stores && key.strip_prefix("previous_") == Some(alias) {
                        rows.insert((buffer, *row, true));
                    }
                }
            }
        }
        rows
    };
    let loads: BTreeMap<_, _> = frame_programs.keys().map(|&name| (name, accessed(name, false))).collect();
    let writes: BTreeMap<_, _> = frame_programs.keys().map(|&name| (name, accessed(name, true))).collect();
    let mut resets = BTreeMap::<_, Vec<_>>::new();
    for (&name, material) in &frame_programs {
        let compiled = units(name);
        if compiled.is_empty() { continue; }
        for (alias, buffer) in material.buffer_inputs() {
            for (key, row) in &compiled[0].artifact.overwrites {
                if key == alias && compiled.iter().all(|u| u.artifact.overwrites.contains(&(key.clone(), *row))) {
                    resets.entry((buffer, *row)).or_default().push(name);
                }
            }
        }
    }
    let readers: BTreeMap<&String, BTreeSet<&String>> = frame_programs.keys().map(|&name| {
        let (mut readers, mut pending) = (BTreeSet::new(), vec![name]);
        while let Some(source) = pending.pop() {
            let stores = &writes[source];
            for (&reader, loads) in &loads {
                let depends = loads.iter().any(|(buffer, row, previous)| stores.iter().any(|(other, index, _)| {
                    if buffer != other || (row.is_some() && index.is_some() && row != index) { return false; }
                    // Dispatch wraps from the last material to the first at a frame boundary.
                    // An intervening unconditional write kills this definition before the load.
                    let Some(r) = row.or(*index) else { return true };
                    !resets.get(&(*buffer, r)).is_some_and(|names| names.iter().any(|&reset| {
                        // Previous loads read the snapshot at the frame boundary.
                        if *previous { source < reset }
                        else if source < reader { source < reset && reset < reader }
                        else { source < reset || reset < reader }
                    }))
                }));
                if depends && readers.insert(reader) { pending.push(reader); }
            }
        }
        (name, readers)
    }).collect();
    // A program that reads its own output a frame later carries state.
    let carries = |name: &String| readers[name].contains(name);
    let stepped: BTreeSet<String> = frame_programs.keys().filter(|name| carries(name))
        .flat_map(|&name| readers[name].iter().copied().chain([name])).cloned().collect();
    let reads_step = |name: &String| stepped.contains(name) && units(name).iter().any(|unit| unit.artifact.reads_dt);

    // The clock, a step from stored state, animated inputs, posed geometry and
    // the solver move within a frame.
    let follows_time = |name: &String| animated.contains_key(name) || reads_step(name)
        || frame_programs[name].buffer_inputs().any(|(_, buffer)| scene.is_simulation_state(buffer) || recorded.contains(buffer))
        || units(name).iter().any(|unit| unit.artifact.reads_time || !unit.artifact.queries.is_empty()
            || unit.implicit.iter().any(|input| matches!(input.input, GeometryInput::Reference(_))));
    let counts = |name: &String| units(name).iter().any(|unit| unit.artifact.reads_frame);
    for node in sources.iter().flatten() {
        let v2::NodeKind::Mesh { geometry, instances, .. } = &node.kind else { continue };
        let (mut columns, mut placement) = (BTreeSet::new(), BTreeSet::new());
        if let Some(instances) = instances {
            columns.extend(instances.attributes.values().chain(&instances.count).chain(&instances.ids).cloned());
            placement.extend(["TRANSLATION", "ROTATION", "SCALE", "velocity"].into_iter()
                .filter_map(|key| instances.attributes.get(key)).chain(&instances.count).cloned());
        }
        if let Some(geometry) = scene.geometry.get(geometry) {
            placement.extend(geometry.attributes.get("POSITION").cloned());
            if matches!(geometry.topology, v2::Topology::Points) {
                columns.extend(geometry.attributes.values().chain(&geometry.widths)
                    .chain(&geometry.count).chain(&geometry.ids).cloned());
                placement.extend(geometry.widths.iter().chain(&geometry.count).cloned());
            }
        }
        // Every column of a row follows, so a reused row never pairs one
        // object's place with another's colour.
        let frames = |columns| writers(columns).into_iter().filter(|name| frame_programs.contains_key(name)).collect::<Vec<_>>();
        let (programs, placement) = (frames(columns), frames(placement));
        if programs.iter().any(&follows_time) {
            for name in programs { result.poses.entry(name).or_insert(Pose::Shutter); }
        }
        if !placement.iter().any(&follows_time) {
            if placement.iter().any(|name| counts(name) || carries(name)) { result.blur.held.push(node.name.clone()); }
        } else if placement.iter().any(|name| carries(name) && !reads_step(name)
            && !placement.iter().any(|reader| readers[name].contains(reader) && reads_step(reader))) {
            result.blur.partial.push(node.name.clone());
        }
    }
    result.stepped = stepped;
    Ok(result)
}

fn solver_slice(
    scene: &v2::Scene,
    mut names: BTreeSet<String>,
    follows: impl Fn(&str, &str) -> bool,
) -> (BTreeSet<String>, BTreeSet<String>) {
    let mut programs = BTreeSet::new();
    loop {
        let before = programs.len();
        for (name, material, _) in scene.compute_materials() {
            if material.buffer_inputs().any(|(_, buffer)| names.contains(buffer) && follows(&material.program, buffer)) {
                programs.insert(name.clone());
                names.extend(material.buffer_inputs().map(|(_, name)| name.clone()));
            }
        }
        if programs.len() == before { break; }
    }
    let state = programs.iter().flat_map(|name| scene.materials[name].buffer_inputs().map(|(_, name)| name.clone())).collect();
    (programs, state)
}

enum GeometryPage { Private(u64), Shared(u32) }
struct GeometryBufferPlan {
    buffers:ProgramBuffers,
    pages:Vec<GeometryPage>,
    copies:Vec<(u32,u64,u32,u64,u64)>,
}
fn private_geometry_plan(source:&ProgramBuffers,state:&BTreeSet<String>,geometry:&BTreeSet<String>,recorded:&BTreeSet<String>)->Result<GeometryBufferPlan> {
    let mut sizes=std::collections::BTreeMap::<u32,u64>::new();
    for name in state.difference(recorded) {
        let binding=&source.bindings[name];
        for span in &binding.spans {*sizes.entry(span.page).or_default()+=u64::from(span.count)*u64::from(binding.width)*4;}
    }
    let mut pages=Vec::new();let mut private=std::collections::BTreeMap::new();
    for (page,bytes) in sizes {
        let index=u32::try_from(pages.len()).context("private geometry page index overflow")?;
        pages.push(GeometryPage::Private(bytes));private.insert(page,(index,0u32));
    }
    let mut bindings=std::collections::BTreeMap::new();let mut shared=std::collections::BTreeMap::new();let mut copies=Vec::new();
    for name in state.union(geometry) {
        let mut binding=source.bindings[name].clone();
        for span in &mut binding.spans {
            if state.contains(name) && !recorded.contains(name) {
                let (page,offset)=private.get_mut(&span.page).unwrap();
                let words=span.count.checked_mul(binding.width).context("private geometry span overflow")?;
                copies.push((span.page,u64::from(span.offset)*4,*page,u64::from(*offset)*4,u64::from(words)*4));
                span.page=*page;span.offset=*offset;*offset=offset.checked_add(words).context("private geometry page overflow")?;
            } else {
                let page=if let Some(page)=shared.get(&span.page) {*page} else {
                    let page=u32::try_from(pages.len()).context("shared geometry page index overflow")?;
                    pages.push(GeometryPage::Shared(span.page));shared.insert(span.page,page);page
                };
                span.page=page;
            }
        }
        bindings.insert(name.clone(),binding);
    }
    let initial_identity=source.initial_identity.iter().filter(|(name,_)|bindings.contains_key(*name)).map(|(name,identity)|(name.clone(),*identity)).collect();
    Ok(GeometryBufferPlan {buffers:ProgramBuffers {storage:Vec::new(),bindings,initial_identity},pages,copies})
}
fn private_geometry_buffers(r:&Renderer,source:&ProgramBuffers,state:&BTreeSet<String>,geometry:&BTreeSet<String>,recorded:&BTreeSet<String>,pages:&mut Vec<wgpu::Buffer>,encoder:&mut wgpu::CommandEncoder)->Result<(ProgramBuffers,Vec<usize>)> {
    let mut plan=private_geometry_plan(source,state,geometry,recorded)?;let mut canonical=Vec::new();
    for page in &plan.pages {
        let buffer=match page {
            GeometryPage::Private(bytes)=> {
                let buffer=crate::gpu_memory::buffer(&r.device,&wgpu::BufferDescriptor {label:Some("object-private geometry solver state"),size:*bytes,usage:wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC|wgpu::BufferUsages::COPY_DST,mapped_at_creation:false});
                canonical.push(pages.len());pages.push(buffer.clone());buffer
            }
            GeometryPage::Shared(page)=> {canonical.push(*page as usize);source.storage[*page as usize].clone()}
        };
        plan.buffers.storage.push(buffer);
    }
    for (source_page,source_offset,page,offset,bytes) in plan.copies {
        encoder.copy_buffer_to_buffer(&source.storage[source_page as usize],source_offset,&plan.buffers.storage[page as usize],offset,bytes);
    }
    Ok((plan.buffers,canonical))
}

// A nonspatial material reader can consume one object's geometry output
// directly. Multiple producers keep the existing global named namespace.
fn unique_geometry_source(scene:&v2::Scene,sources:&[Option<&v2::Node>],buffer:&str)->bool {
    let mut owners=sources.iter().flatten().filter(|node| {
        matches!(&node.kind,v2::NodeKind::Mesh {geometry,..}
            if scene.geometry[geometry].attributes.values().any(|name|name==buffer))
    });
    let Some(owner)=owners.next() else {return false;};
    owners.next().is_none() && matches!(&owner.kind,v2::NodeKind::Mesh {instances:None,..})
}

// The original namespace executes only where something outside object-local
// geometry consumes it. This avoids paying for an unused global solver in the
// usual geometry-only scene while preserving explicit named readers.
fn global_solver_consumers(scene: &v2::Scene, sources: &[Option<&v2::Node>]) -> BTreeSet<String> {
    let mut names: BTreeSet<_> = scene.buffers.iter().filter(|(_, buffer)| buffer.dims.is_some())
        .map(|(name, _)| name.clone()).collect();

    let mut surface_buffers = BTreeSet::new();
    for node in sources.iter().flatten() {
        let mut surface = |name: &String| {
            if let Some(material) = scene.materials.get(name) {
                surface_buffers.extend(material.buffer_inputs().map(|(_, buffer)| buffer.clone()));
            }
        };
        match &node.kind {
            v2::NodeKind::Mesh { materials, .. } => materials.iter().for_each(&mut surface),
            v2::NodeKind::Asset { materials, nodes, .. } => v2::AssetNodeOverrides::material_names(materials, nodes).for_each(&mut surface),
            _ => {}
        }
        if let v2::NodeKind::Mesh { instances: Some(instances), .. } = &node.kind {
            names.extend(instances.attributes.iter().filter(|(semantic,buffer)| {
                matches!(semantic.as_str(),"TRANSLATION"|"ROTATION"|"SCALE")
                    || !unique_geometry_source(scene,sources,buffer)
            }).map(|(_,buffer)|buffer.clone()));
            names.extend(instances.count.iter().chain(instances.ids.iter()).cloned());
        }
    }
    if !surface_buffers.is_empty() {
        // A named surface input can also read a solver's intermediate state.
        // Preserve predecessor access when exactly one object owns that state.
        let mut owners = std::collections::BTreeMap::<String, usize>::new();
        let mut state_by_geometry = std::collections::BTreeMap::new();
        for node in sources.iter().flatten() {
            let v2::NodeKind::Mesh {geometry, instances, ..} = &node.kind else {continue;};
            let Some(g) = scene.geometry.get(geometry) else { continue; };
            let state = state_by_geometry.entry(geometry).or_insert_with(|| {
                let streams = g.buffer_dependencies().cloned().collect();
                geometry_solver_dependencies(scene, streams).1
            });
            for buffer in state.intersection(&surface_buffers) {
                *owners.entry(buffer.clone()).or_default() += if instances.is_some() {2} else {1};
            }
        }
        names.extend(surface_buffers.into_iter().filter(|buffer| owners.get(buffer) != Some(&1)));
    }
    geometry_solver_dependencies(scene, names).0
}

#[cfg(test)]
include!("../geometry_solver_unit_tests.rs");
