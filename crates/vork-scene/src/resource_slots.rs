//! Filename slots in authored scene JSON, before normalization.
use serde::Deserialize;
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    sync::LazyLock,
};

#[derive(Deserialize)]
struct ResourceSlots {
    root: Slot,
    defs: BTreeMap<String, Slot>,
}

#[derive(Deserialize, Default)]
#[serde(default, rename_all = "camelCase")]
struct Slot {
    file: bool,
    #[serde(rename = "ref")]
    reference: Option<String>,
    branches: Vec<Slot>,
    key_prefixes: Vec<KeyPrefix>,
    key_values: Vec<KeyValue>,
    properties: BTreeMap<String, Slot>,
    items: Option<Box<Slot>>,
    values: Option<Box<Slot>>,
}

type Pattern = Vec<Option<String>>;

#[derive(Deserialize)]
struct KeyPrefix {
    path: Pattern,
    repeat: bool,
}

#[derive(Deserialize)]
struct KeyValue {
    paths: Vec<Pattern>,
    value: Slot,
}

static RESOURCE_SLOTS: LazyLock<ResourceSlots> = LazyLock::new(|| {
    serde_json::from_str(include_str!("resource_slots.json"))
        .expect("generated scene resource graph")
});

// Authored JSON is an immutable tree during discovery. Each value has one
// path, even if several branches lead to the same definition at that path.
type Visited = HashSet<(*const Value, *const Slot)>;

impl Slot {
    fn visit(
        &self,
        value: &Value,
        path: &mut Vec<String>,
        visited: &mut Visited,
        select: &mut impl FnMut(&Slot, &Value, &[String]),
    ) {
        select(self, value, path);
        if let Some(reference) = &self.reference {
            let definition = &RESOURCE_SLOTS.defs[reference];
            if visited.insert((value, definition)) {
                definition.visit(value, path, visited, select);
            }
        }
        for branch in &self.branches {
            branch.visit(value, path, visited, select);
        }
        if let Some(object) = value.as_object() {
            if !self.key_values.is_empty()
                && let (Some(track), Some(keys)) =
                    (value["path"].as_array(), value["keys"].as_array())
                && let Some(slot) = self.track_value(track)
            {
                path.push("keys".into());
                for (index, pair) in keys.iter().enumerate() {
                    if let Some(key) = pair.as_array().and_then(|pair| pair.get(1)) {
                        path.extend([index.to_string(), "1".into()]);
                        slot.visit(key, path, visited, select);
                        path.truncate(path.len() - 2);
                    }
                }
                path.pop();
            }
            for (key, child) in object {
                if let Some(slot) = self.properties.get(key) {
                    visit_slot(child, key, slot, path, visited, select);
                }
                if let Some(slot) = &self.values {
                    visit_slot(child, key, slot, path, visited, select);
                }
            }
        } else if let (Some(items), Some(slot)) = (value.as_array(), &self.items) {
            for (index, item) in items.iter().enumerate() {
                visit_slot(item, &index.to_string(), slot, path, visited, select);
            }
        }
    }

    fn track_value(&self, mut path: &[Value]) -> Option<&Slot> {
        let matches = |path: &[Value], pattern: &Pattern| {
            path.len() >= pattern.len()
                && path
                    .iter()
                    .zip(pattern)
                    .all(|(key, name)| name.as_ref().is_none_or(|s| key == s.as_str()))
        };
        for prefix in &self.key_prefixes {
            while matches(path, &prefix.path) {
                path = &path[prefix.path.len()..];
                if !prefix.repeat {
                    break;
                }
            }
        }
        self.key_values
            .iter()
            .find(|entry| {
                entry
                    .paths
                    .iter()
                    .any(|pattern| path.len() == pattern.len() && matches(path, pattern))
            })
            .map(|entry| &entry.value)
    }
}

fn visit_slot(
    value: &Value,
    key: &str,
    slot: &Slot,
    path: &mut Vec<String>,
    visited: &mut Visited,
    select: &mut impl FnMut(&Slot, &Value, &[String]),
) {
    path.push(key.to_owned());
    slot.visit(value, path, visited, select);
    path.pop();
}

/// Paths to declared buffers, including inline definitions. Multiple schema
/// branches may reach the same slot, so return each location only once.
pub fn authored_buffer_paths(scene: &Value) -> BTreeSet<Vec<String>> {
    let mut buffers = BTreeSet::new();
    RESOURCE_SLOTS
        .root
        .visit(scene, &mut Vec::new(), &mut Visited::new(), &mut |slot, value, path| {
            if slot.reference.as_deref() == Some("Buffer") && value.is_object() {
                buffers.insert(path.to_vec());
            }
        });
    buffers
}

/// Remap file names in an authored document, including resources in inline animation keys.
pub fn map_authored_resource_paths(
    scene: &mut Value,
    mut map: impl FnMut(&mut String) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    let mut files = BTreeSet::new();
    RESOURCE_SLOTS
        .root
        .visit(scene, &mut Vec::new(), &mut Visited::new(), &mut |slot, value, path| {
            if slot.file && value.is_string() {
                files.insert(path.to_vec());
            }
        });
    for path in files {
        let mut slot = &mut *scene;
        for key in path {
            slot = if slot.is_array() {
                &mut slot[key.parse::<usize>()?]
            } else {
                &mut slot[key]
            };
        }
        let Value::String(file) = slot else {
            unreachable!("resource graph selected a string")
        };
        map(file)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn nested_branches_reach_inline_buffers_and_distinct_files_once() {
        let mut node = json!({
            "geometry": {"attributes": {"POSITION": {"file": "vertices.bin"}}},
            "instances": {"take": "motion.vtake"}
        });
        for _ in 0..16 {
            node = json!({"children": [node]});
        }
        let mut scene = json!({"nodes": [node]});
        let buffers = authored_buffer_paths(&scene);
        assert_eq!(buffers.len(), 1);
        let mut files = Vec::new();
        map_authored_resource_paths(&mut scene, |file| {
            files.push(file.clone());
            Ok(())
        }).unwrap();
        files.sort();
        assert_eq!(files, ["motion.vtake", "vertices.bin"]);
    }
}
