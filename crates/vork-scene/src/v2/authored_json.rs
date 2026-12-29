//! JSON somebody wrote, read into a value. A key written twice in one object is refused: JSON readers keep
//! the last copy, so whatever the first one said would be lost without a word.
use super::diagnostics::member;
use serde::de::{DeserializeSeed, Deserializer, Error, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, NUMBER_KEY, Value, map::Entry};
use std::{collections::BTreeSet, rc::Rc};

/// Repeated keys to name in one refusal.
const SHOWN: usize = 8;

#[derive(Clone)]
enum Step { Key(Rc<str>), Index(usize) }

/// The first repeated keys, as the steps to each from the innermost out, and how many more there are.
#[derive(Default)]
struct Repeats { shown: Vec<Vec<Step>>, more: usize }

impl Repeats {
    fn add(&mut self, key: &str) {
        if self.shown.len() < SHOWN { self.shown.push(vec![Step::Key(key.into())]); } else { self.more += 1; }
    }

    /// The keys recorded since `before` were found inside `step`.
    fn inside(&mut self, before: usize, step: impl FnOnce() -> Step) {
        let Some(found) = self.shown.get_mut(before..).filter(|found| !found.is_empty()) else { return };
        let step = step();
        for path in found { path.push(step.clone()); }
    }

    fn refusal(&self) -> Option<String> {
        let mut paths: Vec<_> = self.shown.iter().map(|steps| steps.iter().rev().fold(String::new(), |path, step| match step {
            Step::Key(key) => member(&path, key),
            Step::Index(index) => format!("{path}[{index}]"),
        })).collect();
        paths.dedup();
        let verb = if paths.len() + self.more == 1 { "is" } else { "are" };
        let mut names = paths.join(", ");
        if self.more > 0 { names += &format!(" and {} more", self.more); }
        (!names.is_empty()).then(|| format!("{names} {verb} written more than once in the same object, and only the last copy would be read; \
            merge the copies into one, or rename one"))
    }
}

/// Read one document. `deserializer` decides how deeply it may nest.
pub(super) fn read<'de, R: serde_json::de::Read<'de>>(deserializer: &mut serde_json::Deserializer<R>) -> serde_json::Result<Value> {
    let mut repeats = Repeats::default();
    let value = Reader(&mut repeats).deserialize(&mut *deserializer)?;
    deserializer.end()?;
    repeats.refusal().map_or(Ok(value), |refusal| Err(serde_json::Error::custom(refusal)))
}

struct Reader<'a>(&'a mut Repeats);

impl<'de> DeserializeSeed<'de> for Reader<'_> {
    type Value = Value;
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Reader<'_> {
    type Value = Value;
    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str("any valid JSON value") }
    fn visit_unit<E>(self) -> Result<Value, E> { Ok(Value::Null) }
    fn visit_bool<E>(self, value: bool) -> Result<Value, E> { Ok(Value::Bool(value)) }
    fn visit_str<E>(self, value: &str) -> Result<Value, E> { Ok(Value::String(value.to_owned())) }
    // A whole number of up to 64 bits; any other arrives as a map of its digits.
    fn visit_u64<E>(self, value: u64) -> Result<Value, E> { Ok(value.into()) }
    fn visit_i64<E>(self, value: i64) -> Result<Value, E> { Ok(value.into()) }

    fn visit_seq<A: SeqAccess<'de>>(self, mut items: A) -> Result<Value, A::Error> {
        let mut values = Vec::new();
        loop {
            let before = self.0.shown.len();
            let Some(value) = items.next_element_seed(Reader(&mut *self.0))? else { return Ok(Value::Array(values)) };
            self.0.inside(before, || Step::Index(values.len()));
            values.push(value);
        }
    }

    fn visit_map<A: MapAccess<'de>>(self, mut fields: A) -> Result<Value, A::Error> {
        let mut object = Map::new();
        let mut repeated = BTreeSet::new();
        while let Some(key) = fields.next_key_seed(KeySeed)? {
            let key = match key {
                // Any other number keeps its digits: serde_json hands it over as one field holding them.
                Key::Number if object.is_empty() => return fields.next_value::<String>()?.parse().map(Value::Number).map_err(A::Error::custom),
                Key::Number => NUMBER_KEY.to_owned(),
                Key::Name(name) => name,
            };
            let before = self.0.shown.len();
            let value = fields.next_value_seed(Reader(&mut *self.0))?;
            self.0.inside(before, || Step::Key(key.as_str().into()));
            match object.entry(key) {
                Entry::Vacant(entry) => { entry.insert(value); }
                Entry::Occupied(entry) => if !repeated.contains(entry.key()) {
                    self.0.add(entry.key());
                    repeated.insert(entry.key().clone());
                },
            }
        }
        Ok(Value::Object(object))
    }
}

/// A key as the reader meets it, without an allocation for each number.
enum Key { Number, Name(String) }

struct KeySeed;

impl<'de> DeserializeSeed<'de> for KeySeed {
    type Value = Key;
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Key, D::Error> { deserializer.deserialize_str(self) }
}

impl<'de> Visitor<'de> for KeySeed {
    type Value = Key;
    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str("a string key") }
    fn visit_str<E>(self, key: &str) -> Result<Key, E> {
        Ok(if key == NUMBER_KEY { Key::Number } else { Key::Name(key.to_owned()) })
    }
}

#[cfg(test)]
mod tests {
    use crate::v2::diagnostics::read_value;

    fn refusal(text: &str) -> String { read_value(text.as_bytes()).unwrap_err().to_string() }

    #[test]
    fn a_repeated_key_is_refused_with_its_path_at_any_depth() {
        for (text, path) in [
            (r#"{"materials":{"a":{}},"materials":{"b":{}}}"#, "materials"),
            (r#"{"materials":{"wall":{"inputs":{"base_color":[1,0,0],"metalness":1,"base_color":[0,1,0]}}}}"#, "materials.wall.inputs.base_color"),
            (r#"{"nodes":[{"name":"a"},{"children":[{"scale":[1,1,1],"scale":[2,2,2]}]}]}"#, "nodes[1].children[0].scale"),
            (r#"{"images":{"wall.color":{"file":"a.png","file":"b.png"}}}"#, r#"images["wall.color"].file"#),
            // The same key in another spelling.
            (r#"{"label":1,"\u006cabel":2}"#, "label"),
            (r#"[1.2300,{"😀":0,"\ud83d\ude00":1}]"#, r#"[1]["😀"]"#),
        ] {
            let error = refusal(text);
            assert!(error.starts_with(&format!("{path} is written more than once")), "{error}");
        }
    }

    #[test]
    fn every_repeated_key_is_named_in_one_refusal() {
        let error = refusal(r#"{"a":{"x":1,"x":2,"x":3},"b":[{"y":1,"y":{"z":0,"z":1}}],"a":0}"#);
        assert!(error.starts_with("a.x, b[0].y.z, b[0].y, a are written more than once"), "{error}");
        let many: String = (0..12).map(|i| format!(r#""k{i:02}":1,"k{i:02}":2,"#)).collect();
        assert!(refusal(&format!("{{{many}\"end\":0}}")).contains("k07 and 4 more are written"));
    }

    /// Only the paths that are shown are kept, so a long parent key isn't copied for every repeat in it.
    #[test]
    fn many_repeats_under_a_long_key_stay_small() {
        let parent = "p".repeat(100_000);
        let many: String = (0..100_000).map(|i| format!(r#""{i}":0,"{i}":0,"#)).collect();
        let error = refusal(&format!(r#"{{"{parent}":{{{many}"end":0}}}}"#));
        assert!(error.len() < 9 * parent.len() && error.contains(" and 99992 more are written"), "{} bytes", error.len());
        let same = r#""x":0,"#.repeat(100_000);
        assert!(refusal(&format!(r#"{{{same}"end":0}}"#)).starts_with("x is written more than once"));
    }

    /// serde_json hands an exact number over as an object with one private key. A file that spells that key
    /// out gets what serde_json's own reader makes of it: that number, or a refusal.
    #[test]
    fn the_private_number_key_reads_as_in_serde_json() {
        let key = serde_json::NUMBER_KEY;
        for text in [format!(r#"{{"{key}":"1.50"}}"#), format!(r#"{{"a":1,"{key}":"2"}}"#), format!(r#"{{"{key}":"x"}}"#),
            format!(r#"{{"{key}":2}}"#), format!(r#"{{"{key}":"1","a":2}}"#), format!(r#"{{"{key}":"1","{key}":"2"}}"#)] {
            assert_eq!(read_value(text.as_bytes()).ok(), serde_json::from_str::<serde_json::Value>(&text).ok(), "{text}");
        }
    }

    #[test]
    fn everything_else_reads_as_before() {
        for text in [
            r#"{"a":[null,true,-2,3,1.2300,1e-1000,123456789012345678901234567890,-0.0],"b":{"a":"q\"\\","c":{}},"d":[]}"#,
            r#"[{"label":"[,}:"},{"label":[]},{"label":{}}]"#, "2.50", r#""text""#, "null",
        ] {
            assert_eq!(read_value(text.as_bytes()).unwrap(), serde_json::from_str::<serde_json::Value>(text).unwrap(), "{text}");
        }
        for text in ["", r#"{"a":1,}"#, "[1,]", "[1 2]", "[1}", r#"{"a":1 "b":2}"#, "{} []", "[1,\u{c}2]", r#"{"a" 1}"#, "{\n \"a\": 1.}", r#"{"a":"\q"}"#] {
            assert_eq!(refusal(text), serde_json::from_str::<serde_json::Value>(text).unwrap_err().to_string(), "{text}");
        }
    }

    /// Bundled recipes are written by hand too.
    #[test]
    fn no_bundled_library_file_repeats_a_key() {
        fn visit(directory: &std::path::Path) {
            for entry in std::fs::read_dir(directory).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() { visit(&path); }
                else if path.extension().is_some_and(|e| e == "json") {
                    read_value(&std::fs::read(&path).unwrap()).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
                }
            }
        }
        visit(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../libraries"));
    }
}
