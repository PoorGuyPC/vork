//! Vertex and instance columns that nothing reads. Any name is a valid column, for a material to bind, so a
//! misspelled built-in name used to pass: every copy landed on one spot, or a mesh lost its normals.
use super::*;
use std::{cell::LazyCell, collections::{BTreeMap, BTreeSet}};

const INSTANCE_ATTRIBUTES: [(&str, BufferType); 5] = [
    ("TRANSLATION", BufferType::Vec3),
    ("ROTATION", BufferType::Vec4),
    ("SCALE", BufferType::Vec3),
    ("time_offset", BufferType::F32),
    ("pass_index", BufferType::U32),
];
/// Other names for a placement, as three.js, Blender and Unity write them.
const PLACEMENT: [(&str, &str); 4] =
    [("position", "TRANSLATION"), ("location", "TRANSLATION"), ("orientation", "ROTATION"), ("quaternion", "ROTATION")];

/// The type an instance column with a built-in meaning requires.
pub(super) fn instance_attribute(name: &str) -> Option<BufferType> {
    INSTANCE_ATTRIBUTES.iter().find(|(known, _)| *known == name).map(|(_, ty)| *ty)
}

/// A column with no reader for its name on the mesh.
pub struct UnreadColumn<'a> {
    /// The geometry or mesh that carries it, as validation messages name it.
    owner: &'a str,
    pub name: &'a str,
    instance: bool,
    /// The built-in column this one is a misspelling of.
    meant: Option<&'static str>,
}

impl UnreadColumn<'_> {
    /// Format only when reporting. A long name can occur in many column diagnostics.
    pub fn owner(&self) -> String {
        let name = self.owner;
        let label = if name.len() > 256 {
            format!("{}…", &name[..name.floor_char_boundary(256)])
        } else { name.to_owned() };
        if self.instance { format!("mesh {label:?}: instances.attributes") }
        else { format!("geometry {label}: attributes") }
    }


    /// The refusal for a misspelled built-in name; any other unread column only deserves a warning.
    pub(super) fn misspelling(&self) -> Option<anyhow::Error> {
        let meant = self.meant?;
        Some(anyhow::anyhow!("{}.{}: nothing reads this column; did you mean {meant}? {}", self.owner(), self.name, self.remedy()))
    }

    pub fn remedy(&self) -> String {
        let (kind, known) = if self.instance { ("instance", &INSTANCE_ATTRIBUTES[..]) } else { ("vertex", &STANDARD_ATTRIBUTES[..]) };
        // Authored vertex colours reach a picture only through a binding, like a custom column.
        let known: Vec<_> = known.iter().map(|(name, _)| *name).filter(|name| !is_color_attribute(name)).collect();
        format!("The {kind} columns vork reads by itself are {}. To use another one, bind it in a material input: {{\"attribute\": {:?}}}",
            known.join(", "), self.name)
    }
}

impl Material {
    /// Geometry and instance columns this material reads by name.
    pub fn attribute_names(&self) -> impl Iterator<Item = String> {
        self.inputs.values().filter_map(|input| input.attribute_binding().map(|binding| binding.attribute.clone()))
            .chain(self.graph.iter().flat_map(material_graph::Graph::dependencies).filter_map(|op| match op.ports.get("geomprop") {
                Some(material_graph::Port::Literal(Input::Token(name))) => Some(name.clone()),
                _ => None,
            }))
    }
}

/// The missing built-in column `name` stands for: the same word in another spelling, or one typing slip away
/// from it with the type it needs.
fn misspelled(name: &str, ty: BufferType, known: &'static [(&'static str, BufferType)], present: &Table<String>) -> Option<&'static str> {
    fn plain(name: &str) -> String { name.chars().filter(char::is_ascii_alphanumeric).map(|c| c.to_ascii_lowercase()).collect() }
    fn digits(name: &str) -> impl Iterator<Item = char> + '_ { name.chars().filter(char::is_ascii_digit) }
    if name.len() > diagnostics::MAX_SUGGESTION_BYTES { return None; }
    let word = plain(name);
    known.iter().filter(|(known, _)| !present.contains_key(*known) && !is_color_attribute(known)).find(|(known, expected)| {
        let known_word = plain(known);
        word == known_word || ty == *expected && digits(name).eq(digits(known))
            && diagnostics::distance(&word, &known_word) <= constants::SUGGESTION_MIN_DISTANCE
    }).map(|(known, _)| *known)
}

impl Scene {
    /// Columns that do nothing. A leading underscore marks data for other tools, as in glTF, and is left alone.
    pub fn unread_columns(&self) -> Vec<UnreadColumn<'_>> {
        // What each material reads from the meshes that wear it.
        struct Read { names: BTreeSet<String>, vertex_color: bool }
        let materials = LazyCell::new(|| self.materials.iter().map(|(name, material)| (name.as_str(), Read {
            names: material.attribute_names().collect(),
            // A surface program sees vertex colour in its context without a binding.
            vertex_color: matches!(material.implementation(), MaterialImplementation::Source(_))
                && self.programs.get(&material.program).is_none_or(|program| !program.is_compute()),
        })).collect::<BTreeMap<_, _>>());
        // A program or take can use a custom buffer without reading the column by name.
        // That does not make a misspelled placement or vertex semantic work.
        let buffers = LazyCell::new(|| self.materials.values().flat_map(|material| material.buffer_inputs().map(|(_, buffer)| buffer))
            .chain(self.take_destinations()).collect::<BTreeSet<_>>());
        let mut meshes = Vec::new();
        let mut pending: Vec<&Node> = self.nodes.iter().rev().collect();
        while let Some(node) = pending.pop() {
            pending.extend(node.children.iter().rev());
            if let NodeKind::Mesh { geometry, materials, instances, .. } = &node.kind { meshes.push((node, geometry, materials, instances)); }
        }
        let worn = LazyCell::new(|| {
            let mut worn = BTreeMap::<&str, BTreeSet<&str>>::new();
            for (_, geometry, materials, _) in &meshes {
                worn.entry(geometry.as_str()).or_default().extend(materials.iter().map(String::as_str));
            }
            worn
        });
        let unread = |name: &str, known: &[(&str, BufferType)], wearing: &mut dyn Iterator<Item = &str>| {
            let colour = is_color_attribute(name);
            !(!colour && known.iter().any(|(known, _)| *known == name)) && !name.starts_with('_')
                && !wearing.filter_map(|material| materials.get(material))
                    .any(|read| read.names.contains(name) || name == "COLOR_0" && read.vertex_color)
        };
        let mut found = Vec::new();
        for (geometry, g) in &self.geometry {
            if matches!(g.topology, Topology::Volume | Topology::Implicit) { continue; }
            for (name, buffer) in &g.attributes {
                // Any material may be meant for a geometry that no mesh uses yet.
                let read = match worn.get(geometry.as_str()) {
                    Some(wearing) => !unread(name, &STANDARD_ATTRIBUTES, &mut wearing.iter().copied()),
                    None => !unread(name, &STANDARD_ATTRIBUTES, &mut materials.keys().copied()),
                };
                if read { continue; }
                let meant = self.buffers.get(buffer).and_then(|b| misspelled(name, b.element_type, &STANDARD_ATTRIBUTES, &g.attributes));
                if meant.is_none() && buffers.contains(buffer) { continue; }
                found.push(UnreadColumn { owner: geometry, name, instance: false, meant });
            }
        }
        for (node, _, wearing, instances) in &meshes {
            let Some(instances) = instances else { continue };
            for (name, buffer) in &instances.attributes {
                if !unread(name, &INSTANCE_ATTRIBUTES, &mut wearing.iter().map(String::as_str)) { continue; }
                let meant = PLACEMENT.iter().find(|(word, known)| name.eq_ignore_ascii_case(word) && !instances.attributes.contains_key(*known))
                    .map(|(_, known)| *known)
                    .or_else(|| self.buffers.get(buffer).and_then(|b| misspelled(name, b.element_type, &INSTANCE_ATTRIBUTES, &instances.attributes)));
                if meant.is_none() && buffers.contains(buffer) { continue; }
                found.push(UnreadColumn { owner: &node.name, name, instance: true, meant });
            }
        }
        found
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn scene(vertex: Value, instance: Value, inputs: Value) -> Result<Scene> {
        let mut geometry = json!({"POSITION": {"type": "vec3", "data": [[0,0,0],[1,0,0],[0,1,0]]}});
        geometry.as_object_mut().unwrap().extend(vertex.as_object().unwrap().clone());
        Scene::from_json(&serde_json::to_vec(&json!({"version": 2,
            "geometry": {"tri": {"attributes": geometry}},
            "materials": {"m": {"inputs": inputs}},
            "nodes": [{"type": "camera", "name": "cam"},
                {"type": "mesh", "name": "copies", "geometry": "tri", "materials": ["m"], "instances": {"attributes": instance}}]
        }))?)
    }
    fn column(ty: &str) -> Value {
        let row = match ty { "f32" => json!(1), "vec2" => json!([0, 0]), "vec3" => json!([1, 0, 0]), _ => json!([0, 0, 0, 1]) };
        json!({"type": ty, "data": [row, row, row]})
    }

    #[test]
    fn long_names_are_borrowed_and_abbreviated_in_diagnostics() -> Result<()> {
        let mut doc = scene(json!({}), json!({"custom": column("vec3"), "other": column("vec3")}), json!({}))?;
        doc.nodes[1].name = "長".repeat(10_000);
        let columns = doc.unread_columns();
        assert_eq!(columns.len(), 2);
        for column in columns {
            assert!(std::ptr::eq(column.owner, doc.nodes[1].name.as_str()));
            assert!(column.owner().contains('…'));
        }
        Ok(())
    }

    #[test]
    fn a_misspelled_built_in_column_is_refused_with_the_right_word() {
        for (name, ty, meant) in [("translation", "vec3", "TRANSLATION"), ("TRANSLATON", "vec3", "TRANSLATION"), ("POSITION", "vec3", "TRANSLATION"),
            ("location", "vec3", "TRANSLATION"), ("quaternion", "vec4", "ROTATION"), ("Rotation", "vec4", "ROTATION"), ("scale", "f32", "SCALE"),
            ("timeOffset", "f32", "time_offset")] {
            let error = format!("{:#}", scene(json!({}), json!({name: column(ty)}), json!({})).unwrap_err());
            assert!(error.contains(&format!("\"copies\": instances.attributes.{name}")) && error.contains(&format!("did you mean {meant}?")), "{error}");
        }
        for (name, ty, meant) in [("normal", "vec3", "NORMAL"), ("NORMALS", "vec3", "NORMAL"), ("TEXCOORD0", "vec2", "TEXCOORD_0")] {
            let error = format!("{:#}", scene(json!({name: column(ty)}), json!({"TRANSLATION": column("vec3")}), json!({})).unwrap_err());
            assert!(error.contains(&format!("attributes.{name}")) && error.contains(&format!("did you mean {meant}?")), "{error}");
        }
    }

    #[test]
    fn columns_with_a_reader_or_a_name_of_their_own_load() -> Result<()> {
        let unread = |vertex, instance, inputs| -> Result<Vec<String>> {
            Ok(scene(vertex, instance, inputs)?.unread_columns().iter().map(|column| column.name.to_owned()).collect())
        };
        let placed = |name: &str, ty| json!({"TRANSLATION": column("vec3"), name: column(ty)});
        assert!(unread(json!({}), placed("scale", "f32"), json!({"specular_roughness": {"attribute": "scale"}}))?.is_empty());
        assert!(unread(json!({"_FLOW": column("f32")}), placed("time_offset", "f32"), json!({}))?.is_empty());
        assert_eq!(unread(json!({"heat": column("f32"), "normal_y": column("f32"), "TEXCOORD_2": column("vec2")}), placed("phase", "f32"), json!({}))?,
            ["TEXCOORD_2", "heat", "normal_y", "phase"]);
        Ok(())
    }

    #[test]
    fn a_column_counts_as_read_only_on_a_mesh_that_wears_the_reader() -> Result<()> {
        let two = |second: Value, wears: Value| {
            let mesh = |name, geometry, materials, column: Value| json!({"type": "mesh", "name": name, "geometry": geometry,
                "materials": materials, "instances": {"attributes": column}});
            Scene::from_json(&serde_json::to_vec(&json!({"version": 2,
                "geometry": {"tri": {"attributes": {"POSITION": column("vec3")}}, "warm": {"attributes": {"POSITION": column("vec3"), "heat": column("f32")}}},
                "materials": {"plain": {}, "hot": {"inputs": {"specular_roughness": {"attribute": "heat"}}},
                    "placed": {"inputs": {"base_color": {"attribute": "POSITION"}}}},
                "nodes": [{"type": "camera", "name": "cam"},
                    mesh("first", "tri", json!(["placed"]), json!({"TRANSLATION": column("vec3")})),
                    mesh("second", "warm", wears, second)]
            }))?)
        };
        // The first mesh's material reads a column named POSITION; nothing on the second mesh does.
        let error = format!("{:#}", two(json!({"POSITION": column("vec3")}), json!(["plain"])).unwrap_err());
        assert!(error.contains("\"second\": instances.attributes.POSITION") && error.contains("did you mean TRANSLATION?") && !error.contains("\"first\""), "{error}");
        let placed = || json!({"TRANSLATION": column("vec3")});
        let unread = |wears| -> Result<Vec<String>> { Ok(two(placed(), wears)?.unread_columns().iter().map(|column| column.name.to_owned()).collect()) };
        assert_eq!(unread(json!([]))?, ["heat"]);
        assert_eq!(unread(json!(["plain"]))?, ["heat"]);
        assert!(unread(json!(["hot"]))?.is_empty());
        Ok(())
    }

    #[test]
    fn vertex_colour_is_read_by_a_binding_or_a_surface_program() -> Result<()> {
        let colour = || json!({"COLOR_0": column("vec4")});
        let placed = || json!({"TRANSLATION": column("vec3")});
        assert_eq!(scene(colour(), placed(), json!({}))?.unread_columns().len(), 1);
        assert!(scene(colour(), placed(), json!({"base_color": {"attribute": "COLOR_0"}}))?.unread_columns().is_empty());
        let mut custom = scene(colour(), placed(), json!({}))?;
        custom.fields_mut().materials.get_mut("m").unwrap().program = "mine.slang".into();
        assert!(custom.unread_columns().is_empty());
        Ok(())
    }
}
