//! Precompute pure multi-caller material helpers at zero offset so pull-based
//! shading graphs (bump + albedo, multi-lobe Blend branches) evaluate shared
//! subgraphs once per hit instead of re-evaluating noise/bump/textures 2x-4x.
//!
//! Each selected helper is evaluated once into a single-store invocation-private
//! value right before `surface(ctx, inputs)` inside `vork_surface_<tag>()`.
//! Helpers that are never called with a non-zero offset return that cached value
//! unconditionally (zero extra code copy); helpers also called from `BumpHeight`
//! finite differences return the cached value when `all(off == float2(0.))` and
//! call the original implementation for non-zero offsets.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::OnceLock;

const VALUE_RETURN_TYPES: &[&str] = &[
    "float", "float2", "float3", "float4",
    "int", "int2", "int3", "int4",
    "uint", "uint2", "uint3", "uint4",
    "bool",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParamKind {
    ShadingContext,
    Inputs,
    Float2,
    Other,
}

#[derive(Debug, Clone)]
struct ParamInfo {
    kind: ParamKind,
    name: String,
    is_mut_ref: bool,
    unmodified: bool,
}

#[derive(Debug)]
struct FnInfo {
    ret: String,
    name: String,
    params: Option<Vec<ParamInfo>>,
    ctx_param: Option<String>,
    inputs_param: Option<String>,
    off_param: Option<String>,
    fn_start: usize,
    name_start: usize,
    name_end: usize,
    body_start: usize,
    body_end: usize,
    fn_end: usize,
    pure_candidate: bool,
    mutates_off: bool,
    has_control_flow: bool,
    has_preprocessor: bool,
    is_surface_side: bool,
}

#[derive(Debug)]
struct StructInfo {
    name: Option<String>,
    struct_start: usize,
    struct_end: usize,
    method_bodies: Vec<(usize, usize)>,
    has_preprocessor: bool,
    ctx_field: Option<String>,
    inputs_field: Option<String>,
    ctx_aliases: HashSet<String>,
    inputs_aliases: HashSet<String>,
    ctx_sources: Option<Vec<(usize, String)>>,
    inputs_sources: Option<Vec<(usize, String)>>,
}

fn parse_inputs_attributes(body: &str) -> Vec<(String, String)> {
    let mut attrs = Vec::new();
    for decl in body.split(';') {
        let mut s = decl.trim();
        for kw in ["public", "internal"] {
            if let Some(rest) = s.strip_prefix(kw) {
                if rest.starts_with(char::is_whitespace) {
                    s = rest.trim_start();
                }
            }
        }
        let Some(rest) = s.strip_prefix("Attribute") else {
            continue;
        };
        let rest = rest.trim_start();
        let Some(rest) = rest.strip_prefix('<') else {
            continue;
        };
        let Some((ty_raw, after_gt)) = rest.split_once('>') else {
            continue;
        };
        let ty = ty_raw.trim();
        if !VALUE_RETURN_TYPES.contains(&ty) || ty == "bool" {
            continue;
        }
        let after_gt = after_gt.trim();
        let field_name = after_gt.split(|c: char| c.is_whitespace() || c == '=').next().unwrap_or("");
        if is_plain_ident(field_name) {
            attrs.push((field_name.to_owned(), ty.to_owned()));
        }
    }
    attrs
}

fn parse_read_attribute_args<'a>(args: &[&'a str]) -> Option<(&'a str, &'a str, &'a str)> {
    if args.len() != 2 {
        return None;
    }
    let ctx_ident = args[1].trim();
    if !is_plain_ident(ctx_ident) {
        return None;
    }
    let b0 = args[0].as_bytes();
    let (obj, p1) = read_ident(b0, 0)?;
    let dot = skip_ws(b0, p1);
    if dot >= b0.len() || b0[dot] != b'.' {
        return None;
    }
    let (field, p2) = read_ident(b0, dot + 1)?;
    if skip_ws(b0, p2) != b0.len() {
        return None;
    }
    Some((obj, field, ctx_ident))
}

fn find_proven_read_attribute_calls(
    scope: &str,
    base_offset: usize,
    attr_map: &HashMap<&str, &str>,
    entry_inputs_params: &[&str],
    entry_ctx_params: &[&str],
) -> Vec<(usize, usize, String)> {
    let b = scope.as_bytes();
    let needle = b"read_attribute";
    let mut out = Vec::new();
    let mut pos = 0;
    while pos + needle.len() < b.len() {
        if &b[pos..pos + needle.len()] == needle {
            let before_ok = pos == 0 || (!is_ident_cont(b[pos - 1]) && prev_non_ws(b, pos) != Some(b'.'));
            let after = pos + needle.len();
            let after_ok = after < b.len() && !is_ident_cont(b[after]);
            if before_ok && after_ok {
                let open = skip_ws(b, after);
                if open < b.len() && b[open] == b'(' {
                    if let Some(close) = find_matching(b, open, b'(', b')') {
                        let args = split_top_level_commas(&scope[open + 1..close]);
                        if let Some((obj, field, ctx_ident)) = parse_read_attribute_args(&args) {
                            if entry_inputs_params.contains(&obj)
                                && attr_map.contains_key(field)
                                && entry_ctx_params.contains(&ctx_ident)
                            {
                                out.push((base_offset + pos, base_offset + close + 1, field.to_owned()));
                                pos = close + 1;
                                continue;
                            }
                        }
                    }
                }
            }
        }
        pos += 1;
    }
    out
}

fn mask_source(src: &str) -> Vec<u8> {
    let b = src.as_bytes();
    let mut out = b.to_vec();
    let mut i = 0;
    while i < b.len() {
        if i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'/' {
            while i < b.len() && b[i] != b'\n' {
                out[i] = b' ';
                i += 1;
            }
        } else if i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'*' {
            out[i] = b' ';
            out[i + 1] = b' ';
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                if out[i] != b'\n' {
                    out[i] = b' ';
                }
                i += 1;
            }
            if i + 1 < b.len() {
                out[i] = b' ';
                out[i + 1] = b' ';
                i += 2;
            }
        } else if b[i] == b'"' {
            out[i] = b' ';
            i += 1;
            while i < b.len() {
                let c = b[i];
                if c != b'\n' {
                    out[i] = b' ';
                }
                i += 1;
                if c == b'\\' && i < b.len() {
                    if b[i] != b'\n' {
                        out[i] = b' ';
                    }
                    i += 1;
                } else if c == b'"' {
                    break;
                }
            }
        } else {
            i += 1;
        }
    }
    out
}

fn is_ident_start(c: u8) -> bool {
    c.is_ascii_alphabetic() || c == b'_'
}

fn is_ident_cont(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && b[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

fn read_ident(b: &[u8], start: usize) -> Option<(&str, usize)> {
    let i = skip_ws(b, start);
    if i >= b.len() || !is_ident_start(b[i]) {
        return None;
    }
    let mut end = i + 1;
    while end < b.len() && is_ident_cont(b[end]) {
        end += 1;
    }
    std::str::from_utf8(&b[i..end]).ok().map(|s| (s, end))
}

fn find_matching(b: &[u8], open_idx: usize, open: u8, close: u8) -> Option<usize> {
    if open_idx >= b.len() || b[open_idx] != open {
        return None;
    }
    let mut depth = 0usize;
    let mut i = open_idx;
    while i < b.len() {
        if b[i] == open {
            depth += 1;
        } else if b[i] == close {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

fn contains_ident(text: &str, ident: &str) -> bool {
    let b = text.as_bytes();
    let needle = ident.as_bytes();
    let mut i = 0;
    while i + needle.len() <= b.len() {
        if &b[i..i + needle.len()] == needle {
            let before_ok = i == 0 || !is_ident_cont(b[i - 1]);
            let after_ok = i + needle.len() == b.len() || !is_ident_cont(b[i + needle.len()]);
            if before_ok && after_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn prev_non_ws(b: &[u8], mut i: usize) -> Option<u8> {
    while i > 0 && b[i - 1].is_ascii_whitespace() {
        i -= 1;
    }
    if i > 0 { Some(b[i - 1]) } else { None }
}

fn is_assignment_op(b: &[u8], j: usize) -> bool {
    if j >= b.len() {
        return false;
    }
    let c = b[j];
    let next = b.get(j + 1).copied().unwrap_or(0);
    let next2 = b.get(j + 2).copied().unwrap_or(0);
    if c == b'=' && next != b'=' {
        return true;
    }
    if matches!(c, b'+' | b'-' | b'*' | b'/' | b'%' | b'&' | b'|' | b'^') && next == b'=' {
        return true;
    }
    if ((c == b'<' && next == b'<') || (c == b'>' && next == b'>')) && next2 == b'=' {
        return true;
    }
    (c == b'+' && next == b'+') || (c == b'-' && next == b'-')
}

/// Whether the identifier at `start` is another variable that a declaration lists: `inputs` in `Inputs a, inputs;`.
fn is_listed(b: &[u8], start: usize) -> bool {
    if prev_non_ws(b, start) != Some(b',') {
        return false;
    }
    let mut depth = 0;
    for i in (0..start).rev() {
        match b[i] {
            b')' | b']' | b'}' => depth += 1,
            b'(' | b'[' | b'{' if depth > 0 => depth -= 1,
            b'(' => return b[..i].trim_ascii_end().ends_with(b"for"),
            b'[' => return false,
            // A block, or the values of an initializer.
            b'{' => return !matches!(prev_non_ws(b, i), Some(b'=' | b',' | b'(')),
            b';' if depth == 0 => return true,
            _ => {}
        }
    }
    true
}

/// Whether what starts with the identifier at `start..end` is written there: `v.x = 1.`, `++v`, `(v.x).y += 1.`,
/// `--(v.x)`. A declaration that hides it counts.
fn is_written(b: &[u8], start: usize, end: usize) -> bool {
    let back = |mut i: usize| {
        while i > 0 && b[i - 1].is_ascii_whitespace() {
            i -= 1;
        }
        i
    };
    let mut before = back(start);
    let mut open = 0usize;
    while before > 0 && b[before - 1] == b'(' {
        open += 1;
        before = back(before - 1);
    }
    let mut j = end;
    loop {
        j = skip_ws(b, j);
        match b.get(j) {
            Some(b'.') => {
                j = skip_ws(b, j + 1);
                while j < b.len() && is_ident_cont(b[j]) {
                    j += 1;
                }
            }
            Some(b'[') => match find_matching(b, j, b'[', b']') {
                Some(close) => j = close + 1,
                None => return true,
            },
            Some(b')') if open > 0 => {
                open -= 1;
                j += 1;
            }
            _ => break,
        }
    }
    // What a value that is only read can stand before. Anything else, such as a word, may be a macro.
    let read = b.get(j).is_none_or(|c| b")],;}(?:+-*/%<>&|^!=".contains(c));
    !read || is_listed(b, start) || is_assignment_op(b, j) || b[..before].ends_with(b"++") || b[..before].ends_with(b"--")
}

/// Returns true if `body` mutates or shadows parameter `var` (including
/// redeclaration like `Inputs var = ...` / `let var = ...`, field/index
/// writes, parenthesized lvalues `(var).x = ...`, or nested `struct` blocks).
fn mutates_or_shadows_param(body: &str, var: &str) -> bool {
    if contains_ident(body, "struct") {
        return true;
    }
    let b = body.as_bytes();
    let needle = var.as_bytes();
    let mut i = 0;
    while i + needle.len() <= b.len() {
        if &b[i..i + needle.len()] == needle {
            let before_ok = i == 0 || !is_ident_cont(b[i - 1]);
            let after_ok = i + needle.len() == b.len() || !is_ident_cont(b[i + needle.len()]);
            if before_ok && after_ok {
                let mut prev = i;
                while prev > 0 && b[prev - 1].is_ascii_whitespace() {
                    prev -= 1;
                }
                if prev > 0 && b[prev - 1] == b'.' {
                    i += 1;
                    continue;
                }
                let mut prev_start = prev;
                while prev_start > 0 && is_ident_cont(b[prev_start - 1]) {
                    prev_start -= 1;
                }
                let prev_word = std::str::from_utf8(&b[prev_start..prev]).unwrap_or("");
                if !prev_word.is_empty()
                    && !matches!(prev_word, "return" | "else" | "case" | "new" | "in")
                {
                    return true;
                }

                if is_written(b, i, i + needle.len()) {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let b = s.as_bytes();
    let mut depth = 0usize;
    let mut start = 0;
    for (i, &c) in b.iter().enumerate() {
        match c {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                parts.push(s[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() || !parts.is_empty() {
        parts.push(tail);
    }
    parts
}

fn strip_top_level_default(s: &str) -> &str {
    let b = s.as_bytes();
    let mut depth = 0usize;
    for (i, &c) in b.iter().enumerate() {
        match c {
            b'(' | b'[' | b'{' | b'<' => depth += 1,
            b')' | b']' | b'}' | b'>' => depth = depth.saturating_sub(1),
            b'=' if depth == 0 => return s[..i].trim(),
            _ => {}
        }
    }
    s.trim()
}

fn is_plain_ident(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty() && is_ident_start(b[0]) && b[1..].iter().all(|&c| is_ident_cont(c))
}

fn is_zero_float2(s: &str) -> bool {
    let compact: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    matches!(
        compact.as_str(),
        "float2(0.)" | "float2(0.0)" | "float2(0)" | "float2(0.,0.)" | "float2(0.0,0.0)" | "float2(0,0)"
    )
}

fn is_entry_point_name(name: &str) -> bool {
    matches!(
        name,
        "surface"
            | "displace"
            | "displacement"
            | "lit"
            | "aov"
            | "medium"
            | "camera"
            | "sky"
            | "volume"
    )
}

/// Parse all parameters of a function or struct method.
/// Returns `(parsed_params, has_sensitive_mut_ref)`.
fn parse_all_params(params: &str) -> (Option<Vec<ParamInfo>>, bool) {
    let trimmed = params.trim();
    if trimmed.is_empty() {
        return (Some(Vec::new()), false);
    }
    let mut out = Vec::new();
    let mut parsed_ok = true;
    let mut has_sensitive_mut_ref = false;

    for raw_part in split_top_level_commas(trimmed) {
        let part = strip_top_level_default(raw_part);
        let tokens: Vec<&str> = part.split_whitespace().collect();
        let is_mut_ref = tokens.iter().any(|t| matches!(*t, "out" | "inout" | "ref"));
        if is_mut_ref {
            if tokens
                .iter()
                .any(|t| matches!(*t, "ShadingContext" | "Inputs") || t.starts_with("Attribute"))
            {
                has_sensitive_mut_ref = true;
            }
        }
        let non_qual: Vec<&str> = tokens
            .iter()
            .copied()
            .filter(|t| !matches!(*t, "in" | "out" | "inout" | "ref" | "const" | "uniform"))
            .collect();
        if non_qual.len() < 2 {
            parsed_ok = false;
            continue;
        }
        let last = non_qual[non_qual.len() - 1];
        let ty_tokens = &non_qual[..non_qual.len() - 1];
        if let Some(bracket) = last.find('[') {
            let base = &last[..bracket];
            if is_plain_ident(base) {
                out.push(ParamInfo {
                    kind: ParamKind::Other,
                    name: base.to_owned(),
                    is_mut_ref,
                    unmodified: false,
                });
            } else {
                parsed_ok = false;
            }
            continue;
        }
        if !is_plain_ident(last) {
            parsed_ok = false;
            continue;
        }
        let kind = if ty_tokens == ["ShadingContext"] {
            ParamKind::ShadingContext
        } else if ty_tokens == ["Inputs"] {
            ParamKind::Inputs
        } else if ty_tokens == ["float2"] {
            ParamKind::Float2
        } else {
            ParamKind::Other
        };
        out.push(ParamInfo {
            kind,
            name: last.to_owned(),
            is_mut_ref,
            unmodified: false,
        });
    }
    (if parsed_ok { Some(out) } else { None }, has_sensitive_mut_ref)
}

fn parse_params(params: &str) -> Option<(String, String, Option<String>)> {
    let parts = split_top_level_commas(params);
    if parts.len() != 2 && parts.len() != 3 {
        return None;
    }
    let parse_one = |p: &str, expected_ty: &str| -> Option<String> {
        let tokens: Vec<&str> = p.split_whitespace().collect();
        if tokens.len() != 2 || tokens[0] != expected_ty || !is_plain_ident(tokens[1]) {
            return None;
        }
        Some(tokens[1].to_owned())
    };
    let ctx = parse_one(parts[0], "ShadingContext")?;
    let inputs = parse_one(parts[1], "Inputs")?;
    let off = if parts.len() == 3 {
        Some(parse_one(parts[2], "float2")?)
    } else {
        None
    };
    Some((ctx, inputs, off))
}

fn has_branch_or_loop(body: &str) -> bool {
    body.contains('?')
        || contains_ident(body, "if")
        || contains_ident(body, "for")
        || contains_ident(body, "while")
        || contains_ident(body, "switch")
}

/// Words that let a function write its argument. `PNANOVDB_INOUT` is the vendored grid reader's macro for one.
const WRITABLE: [&str; 4] = ["out", "inout", "ref", "PNANOVDB_INOUT"];

/// Statements that can stand before a parenthesis.
const STATEMENTS: [&str; 8] = ["if", "while", "for", "switch", "return", "else", "case", "do"];

/// Words before a name that are not its type.
fn is_no_type(word: &str) -> bool {
    STATEMENTS.contains(&word) || matches!(word, "in" | "new" | "define")
}

/// Slang's own functions a material can hand its context to. None is in `SLANG_WRITERS`.
const SLANG_READERS: &[&str] = &[
    "float", "float2", "float3", "float4", "float2x2", "float3x3", "float4x4", "int", "int2", "int3", "int4",
    "uint", "uint2", "uint3", "uint4", "bool", "bool2", "bool3", "bool4", "half", "half2", "half3", "half4",
    "abs", "acos", "all", "any", "asfloat", "asin", "atan", "atan2", "ceil", "clamp", "cos", "cosh", "countbits",
    "cross", "ddx", "ddy", "degrees", "determinant", "distance", "dot", "exp", "exp2", "faceforward",
    "firstbithigh", "firstbitlow", "floor", "fmod", "frac", "fwidth", "isfinite", "isinf", "isnan", "ldexp",
    "length", "lerp", "log", "log10", "log2", "mad", "max", "min", "normalize", "pow", "radians", "rcp",
    "reflect", "refract", "reversebits", "round", "rsqrt", "saturate", "select", "sign", "sin", "sinh",
    "smoothstep", "sqrt", "step", "tan", "tanh", "transpose", "trunc",
];

/// Every function of Slang 2026.21 with an overload that can write an argument, but for those that start with
/// `__`. A function of a program with such a name may not be the one its calls reach. Listed by
/// `scripts/slang-writing-functions.py` from the signatures of all 786 functions.
const SLANG_WRITERS: &[&str] = &[
    "CallShader", "DispatchMesh", "InterlockedAdd", "InterlockedAddF16Emulated", "InterlockedAddF16x2",
    "InterlockedAnd", "InterlockedCompareExchange", "InterlockedCompareExchangeFloatBitwise",
    "InterlockedCompareStore", "InterlockedCompareStoreFloatBitwise", "InterlockedExchange", "InterlockedMax",
    "InterlockedMin", "InterlockedOr", "InterlockedXor", "Process2DQuadTessFactorsAvg",
    "Process2DQuadTessFactorsMax", "Process2DQuadTessFactorsMin", "ProcessIsolineTessFactors",
    "ProcessQuadTessFactorsAvg", "ProcessQuadTessFactorsMax", "ProcessQuadTessFactorsMin",
    "ProcessTriTessFactorsAvg", "ProcessTriTessFactorsMax", "ProcessTriTessFactorsMin", "TraceMotionRay",
    "TraceRay", "asuint", "coopVecOuterProductAccumulate", "coopVecReduceSumAccumulate", "frexp", "modf", "mul",
    "sincos", "unmodified", "unused", "updateDiff", "updatePair", "updatePrimal", "workgroupUniformLoad",
];

/// Every identifier in `text` with the offset it starts at.
fn identifiers(text: &str) -> impl Iterator<Item = (usize, &str)> {
    let b = text.as_bytes();
    let mut i = 0;
    std::iter::from_fn(move || {
        while i < b.len() && !is_ident_cont(b[i]) {
            i += 1;
        }
        let start = i;
        while i < b.len() && is_ident_cont(b[i]) {
            i += 1;
        }
        (start < i).then(|| (start, &text[start..i]))
    })
}

fn writable_words(text: &str) -> usize {
    identifiers(text).filter(|(_, word)| WRITABLE.contains(word)).count()
}

/// The identifier `text` ends with, or nothing.
fn last_word(text: &str) -> &str {
    &text[text.bytes().rposition(|c| !is_ident_cont(c)).map_or(0, |i| i + 1)..]
}

/// Every pair of parentheses in `text`, outermost last.
fn parentheses(text: &str) -> Vec<(usize, usize)> {
    let mut open = Vec::new();
    let mut pairs = Vec::new();
    for (i, c) in text.bytes().enumerate() {
        match c {
            b'(' => open.push(i),
            b')' => pairs.extend(open.pop().map(|start| (start, i))),
            _ => {}
        }
    }
    pairs
}

/// What is called or declared with the parentheses that open at `paren`, and the text before it: `tweak` in
/// `tweak(` and in `tweak<T>(`, an empty name for a grouping. `None` where a `>` may be either.
fn name_before(text: &str, paren: usize) -> Option<(&str, &str)> {
    let mut head = text[..paren].trim_end();
    if head.ends_with('>') {
        let mut depth = 0;
        let start = head.bytes().enumerate().rev().take_while(|(_, c)| !matches!(c, b';' | b'{' | b'}')).find_map(|(i, c)| {
            depth += i32::from(c == b'>') - i32::from(c == b'<');
            (depth == 0).then_some(i)
        })?;
        head = head[..start].trim_end();
        if last_word(head).is_empty() {
            return None;
        }
    }
    let name = last_word(head);
    Some((name, head[..head.len() - name.len()].trim_end()))
}

/// The functions and methods that some source text defines.
#[derive(Default)]
struct Functions {
    defined: HashSet<String>,
    /// Those with a definition or declaration that can write an argument or the value it is a method of.
    writing: HashSet<String>,
}

impl Functions {
    fn add(&mut self, text: &str) {
        for (open, close) in parentheses(text) {
            let Some((name, before)) = name_before(text, open) else { continue };
            let statement = &before[before.rfind([';', '{', '}']).map_or(0, |i| i + 1)..];
            if writable_words(&text[open..close]) != 0 || contains_ident(statement, "mutating") {
                self.writing.insert(name.to_owned());
            }
            // `T name(...) {`: no expression has a word, `>` or `]` before a name and a brace after the call.
            let after = text[close + 1..].trim_start();
            let ty = last_word(before);
            if !name.is_empty()
                && !STATEMENTS.contains(&name)
                && if ty.is_empty() { before.ends_with(['>', ']']) } else { !is_no_type(ty) }
                && (after.starts_with('{') || after.starts_with("where"))
            {
                self.defined.insert(name.to_owned());
            }
        }
    }
}

/// The functions of `vork` and of our own modules.
fn library_functions() -> &'static Functions {
    static FUNCTIONS: OnceLock<Functions> = OnceLock::new();
    FUNCTIONS.get_or_init(|| {
        let abi = vork_slang::Abi::openpbr(0);
        let mut functions = Functions::default();
        for source in [abi.native_module(), abi.pick_native_module()]
            .into_iter()
            .chain(vork_slang::library_modules().map(|module| module.source.to_owned()))
        {
            if let Ok(text) = String::from_utf8(mask_source(&source)) {
                functions.add(&text);
            }
        }
        functions
    })
}

/// Whether a program imports modules other than ours. Nothing is known about what their functions write.
fn imports_other_modules(source: &str, masked: &str) -> bool {
    identifiers(masked).filter(|(_, word)| *word == "import").any(|(at, word)| {
        let start = at + word.len();
        let name = masked[start..].find(';').and_then(|end| source.get(start..start + end)).unwrap_or_default().trim();
        !(name == "vork" || vork_slang::library_modules().any(|known| name == known.name.replace('/', ".")))
    })
}

/// The functions that a program can hand its context and inputs to without them being changed: its own and
/// ours, where no function of that name can write an argument, be it Slang's, and Slang's in `SLANG_READERS`.
struct Readers<'a> {
    own: Functions,
    structs: &'a HashMap<String, usize>,
}

impl Readers<'_> {
    fn contains(&self, name: &str) -> bool {
        let library = library_functions();
        !self.own.writing.contains(name)
            && !library.writing.contains(name)
            && !name.starts_with("__")
            && !SLANG_WRITERS.contains(&name)
            && (self.own.defined.contains(name)
                || self.structs.contains_key(name)
                || library.defined.contains(name)
                || SLANG_READERS.contains(&name))
    }

    /// Whether `body` gives nothing away that a function could write, except to one of these functions. A new
    /// value can go anywhere, and so can a local number, because it holds no context.
    fn receive_all_of(&self, body: &str) -> bool {
        let b = body.as_bytes();
        let takes_address = body.match_indices('&').any(|(i, _)| {
            let before = body[..i].trim_end();
            let word = last_word(before);
            !matches!(b.get(i + 1), Some(b'&')) && !before.ends_with('&')
                && if word.is_empty() { !before.ends_with([')', ']']) } else { is_no_type(word) }
        });
        !takes_address && parentheses(body).into_iter().all(|(open, close)| {
            if let Some((name, before)) = name_before(body, open) {
                let grouping = name.is_empty()
                    && (before.is_empty() || before.ends_with(|c: char| "([{};,=+-*/%<>!?:&|^~".contains(c)));
                // The type a method belongs to is not known here, and Slang's own types have some that write.
                let method = before.ends_with('.');
                let known = self.contains(name);
                if method && !known {
                    return false;
                }
                if grouping || STATEMENTS.contains(&name) || known && !method {
                    return true;
                }
            }
            split_top_level_commas(&body[open + 1..close]).into_iter()
                .all(|arg| is_new_value(arg) || is_local_number(body, arg))
        })
    }
}

/// Whether an argument is certainly a new value and not something that exists and can be written: nothing at
/// all, a literal, a negation, the result of an arithmetic operator or of a function, or a member of that.
fn is_new_value(arg: &str) -> bool {
    let arg = arg.trim();
    let b = arg.as_bytes();
    let Some(&first) = b.first() else { return true };
    // An assignment is the variable it wrote.
    if arg.contains('=') || arg.contains("++") || arg.contains("--") {
        return false;
    }
    if first.is_ascii_digit() || matches!(first, b'.' | b'-' | b'+' | b'!' | b'~' | b'{') || matches!(arg, "true" | "false") {
        return true;
    }
    let path = arg.trim_start_matches(|c: char| c == '_' || c == '.' || c.is_ascii_alphanumeric());
    if is_ident_start(first) && path.starts_with('(') {
        return true;
    }
    let mut depth = 0;
    b.iter().enumerate().any(|(i, c)| {
        match c {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            // In front, a `*` reads through a pointer.
            b'+' | b'-' | b'*' | b'/' | b'%' | b'?' => return depth == 0 && i > 0,
            _ => {}
        }
        false
    })
}

/// Whether every declaration of `name` in `body` makes it a number or a vector, and there is one.
fn is_local_number(body: &str, name: &str) -> bool {
    let mut declared = identifiers(body)
        .filter(|(_, word)| *word == name)
        .map(|(at, _)| last_word(body[..at].trim_end()))
        .filter(|before| !before.is_empty() && !is_no_type(before))
        .peekable();
    declared.peek().is_some() && declared.all(|ty| VALUE_RETURN_TYPES.contains(&ty))
}

/// Whether the file can write a value where this parser does not look: through an included file, a macro,
/// an extension or a mutating method, or with a name it cannot read. Such a program is compiled as written.
fn writes_out_of_sight(masked: &str) -> bool {
    if !masked.is_ascii() || masked.contains('\\') {
        return true;
    }
    let mut empty = HashSet::new();
    for line in masked.lines() {
        let define = line.trim_start().strip_prefix('#').and_then(|d| d.trim_start().strip_prefix("define"));
        let Some(define) = define.map(str::trim_start) else { continue };
        let value = define.trim_start_matches(|c: char| c.is_ascii_alphanumeric() || c == '_');
        let name = &define[..define.len() - value.len()];
        let number = value.trim().trim_start_matches('-');
        if value.trim().is_empty() {
            empty.insert(name);
        } else if !(value.starts_with(char::is_whitespace)
            && number.strip_prefix('.').unwrap_or(number).starts_with(|c: char| c.is_ascii_digit())
            && number.chars().all(|c| c.is_ascii_alphanumeric() || c == '.'))
        {
            return true;
        }
    }
    masked.lines().filter(|line| !line.trim_start().starts_with('#')).flat_map(identifiers).any(|(_, word)| {
        // A flag is there to be asked for; in code it would vanish between a value and its member.
        empty.contains(word)
            || matches!(
                word,
                "extension" | "mutating" | "implementing" | "__include" | "__import" | "spirv_asm" | "__intrinsic_asm"
            )
    }) || masked.lines().any(|line| {
        line.trim_start().strip_prefix('#').is_some_and(|directive| directive.trim_start().starts_with("include"))
    })
}

/// All functions in an order with each after those it calls, and which of them are on a cycle of the call graph.
/// Functions that are already in such an order in the file keep it.
fn callees_first(calls: &[Vec<usize>]) -> (Vec<usize>, Vec<bool>) {
    let mut order = Vec::with_capacity(calls.len());
    let mut seen = vec![false; calls.len()];
    for root in 0..calls.len() {
        let mut stack = vec![(root, 0)];
        if std::mem::replace(&mut seen[root], true) {
            continue;
        }
        while let Some((at, next)) = stack.last_mut() {
            if let Some(&callee) = calls[*at].get(*next) {
                *next += 1;
                if !std::mem::replace(&mut seen[callee], true) {
                    stack.push((callee, 0));
                }
            } else {
                order.push(*at);
                stack.pop();
            }
        }
    }
    let on_cycle = (0..calls.len())
        .map(|start| {
            let mut seen = vec![false; calls.len()];
            let mut stack = calls[start].clone();
            while let Some(at) = stack.pop() {
                if at == start {
                    return true;
                }
                if !std::mem::replace(&mut seen[at], true) {
                    stack.extend(&calls[at]);
                }
            }
            false
        })
        .collect();
    (order, on_cycle)
}

/// Find every call `<callee>(args...)` inside `scope` (excluding `decl_start`).
fn find_calls<'a>(scope: &'a str, base_offset: usize, callee: &str, decl_start: usize) -> Option<Vec<Vec<&'a str>>> {
    let b = scope.as_bytes();
    let needle = callee.as_bytes();
    let mut out = Vec::new();
    let mut pos = 0;
    while pos + needle.len() < b.len() {
        if &b[pos..pos + needle.len()] == needle {
            let before_ok = pos == 0 || (!is_ident_cont(b[pos - 1]) && prev_non_ws(b, pos) != Some(b'.'));
            let after = pos + needle.len();
            let after_ok = after < b.len() && !is_ident_cont(b[after]);
            if before_ok && after_ok && base_offset + pos != decl_start {
                let open = skip_ws(b, after);
                if open < b.len() && b[open] == b'(' {
                    let close = find_matching(b, open, b'(', b')')?;
                    out.push(split_top_level_commas(&scope[open + 1..close]));
                }
            }
        }
        pos += 1;
    }
    Some(out)
}

/// The names under which the methods of a struct read its `field` as it is: its own, and that of a constant
/// (`let ctx = context;`), which Slang does not let anyone write, if every method that has the name begins with it.
fn unmodified_names(method_bodies: &[&str], method_param_names: &HashSet<String>, field: &str) -> HashSet<String> {
    // The constants a method begins with, so that they hold in all of it.
    let constants = |body: &'_ str| -> Vec<(usize, String)> {
        let mut found = Vec::new();
        let mut at = 0;
        while let Some(("let", after)) = read_ident(body.as_bytes(), at) {
            let Some((name, after)) = read_ident(body.as_bytes(), after) else { break };
            let Some(end) = body[after..].find(';').map(|end| after + end) else { break };
            if body[after..end].trim_start().strip_prefix('=').is_some_and(|value| value.trim() == field) {
                found.push((after - name.len(), name.to_owned()));
            }
            at = end + 1;
        }
        found
    };
    let holds = |body: &str, name: &str| {
        let declared = constants(body).into_iter().find(|(_, constant)| constant == name).map(|(at, _)| at);
        identifiers(body)
            .filter(|&(at, word)| word == name && !body[..at].trim_end().ends_with('.'))
            .all(|(at, _)| Some(at) == declared || declared.is_some_and(|declared| declared < at) && {
                let before = last_word(body[..at].trim_end());
                (before.is_empty() || STATEMENTS.contains(&before)) && !is_written(body.as_bytes(), at, at + name.len())
            })
    };
    let mut names: HashSet<String> = method_bodies.iter().flat_map(|body| constants(body)).map(|(_, name)| name).collect();
    names.retain(|name| {
        !method_param_names.contains(name)
            && method_bodies.iter().all(|body| !contains_ident(body, "struct") && holds(body, name))
    });
    names.insert(field.to_owned());
    names
}

/// Parse a non-`Inputs` struct body into its `ShadingContext`/`Inputs` fields,
/// method bodies, and verified unmodified aliases inside its methods.
/// Returns `(StructInfo, has_sensitive_mut_ref)`.
fn parse_struct_info(
    masked_str: &str,
    user_src: &str,
    name: Option<String>,
    struct_start: usize,
    body_start: usize,
    body_end: usize,
    struct_end: usize,
) -> Option<(StructInfo, bool)> {
    let body = &masked_str[body_start..body_end];
    let raw_body = &user_src[body_start..body_end];
    let b = body.as_bytes();
    let has_preprocessor = raw_body.contains('#');

    let mut method_bodies: Vec<(usize, usize)> = Vec::new();
    let mut method_param_names: HashSet<String> = HashSet::new();
    let mut has_sensitive_mut_ref = false;
    let mut ctx_fields: Vec<String> = Vec::new();
    let mut inputs_fields: Vec<String> = Vec::new();

    let mut i = 0usize;
    while i < b.len() {
        i = skip_ws(b, i);
        if i >= b.len() {
            break;
        }
        if b[i] == b'#' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b[i] == b'[' {
            let close = find_matching(b, i, b'[', b']')?;
            i = close + 1;
            continue;
        }
        let stmt_start = i;
        while i < b.len() && b[i] != b';' && b[i] != b'{' && b[i] != b'(' {
            i += 1;
        }
        if i >= b.len() {
            break;
        }
        if b[i] == b';' {
            let decl = body[stmt_start..i].trim();
            if !decl.contains('=') && !decl.contains('[') {
                let tokens: Vec<&str> = decl
                    .split_whitespace()
                    .filter(|t| !matches!(*t, "public" | "internal" | "private"))
                    .collect();
                if tokens.len() == 2 && is_plain_ident(tokens[1]) {
                    if tokens[0] == "ShadingContext" {
                        ctx_fields.push(tokens[1].to_owned());
                    } else if tokens[0] == "Inputs" {
                        inputs_fields.push(tokens[1].to_owned());
                    }
                }
            }
            i += 1;
        } else if b[i] == b'(' {
            let close_paren = find_matching(b, i, b'(', b')')?;
            let params_str = &body[i + 1..close_paren];
            let (parsed_params, sens) = parse_all_params(params_str);
            has_sensitive_mut_ref |= sens;
            if let Some(params) = parsed_params {
                for p in params {
                    method_param_names.insert(p.name);
                }
            }
            let next = skip_ws(b, close_paren + 1);
            if next < b.len() && b[next] == b'{' {
                let close_brace = find_matching(b, next, b'{', b'}')?;
                method_bodies.push((body_start + next + 1, body_start + close_brace));
                i = close_brace + 1;
            } else {
                while i < b.len() && b[i] != b';' {
                    i += 1;
                }
                i = (i + 1).min(b.len());
            }
        } else if b[i] == b'{' {
            let close_brace = find_matching(b, i, b'{', b'}')?;
            i = close_brace + 1;
        }
    }

    let method_strs: Vec<&str> = method_bodies
        .iter()
        .map(|&(s, e)| &masked_str[s..e])
        .collect();

    let ctx_field = if !has_preprocessor && ctx_fields.len() == 1 {
        let f = &ctx_fields[0];
        if !method_param_names.contains(f)
            && method_strs.iter().all(|mb| !mutates_or_shadows_param(mb, f))
        {
            Some(f.clone())
        } else {
            None
        }
    } else {
        None
    };

    let inputs_field = if !has_preprocessor && inputs_fields.len() == 1 {
        let f = &inputs_fields[0];
        if !method_param_names.contains(f)
            && method_strs.iter().all(|mb| !mutates_or_shadows_param(mb, f))
        {
            Some(f.clone())
        } else {
            None
        }
    } else {
        None
    };

    let ctx_aliases = match ctx_field.as_deref() {
        Some(f) => unmodified_names(&method_strs, &method_param_names, f),
        None => HashSet::new(),
    };
    let inputs_aliases = match inputs_field.as_deref() {
        Some(f) => unmodified_names(&method_strs, &method_param_names, f),
        None => HashSet::new(),
    };

    Some((
        StructInfo {
            name,
            struct_start,
            struct_end,
            method_bodies,
            has_preprocessor,
            ctx_field,
            inputs_field,
            ctx_aliases,
            inputs_aliases,
            ctx_sources: None,
            inputs_sources: None,
        },
        has_sensitive_mut_ref,
    ))
}

/// Check if identifier at `pos` inside `body` is the first argument of `bump(<var>, ...)`.
fn is_bump_first_arg(body: &[u8], pos: usize, ident_len: usize) -> bool {
    let mut prev = pos;
    while prev > 0 && body[prev - 1].is_ascii_whitespace() {
        prev -= 1;
    }
    if prev == 0 || body[prev - 1] != b'(' {
        return false;
    }
    let mut p = prev - 1;
    while p > 0 && body[p - 1].is_ascii_whitespace() {
        p -= 1;
    }
    let mut word_start = p;
    while word_start > 0 && is_ident_cont(body[word_start - 1]) {
        word_start -= 1;
    }
    if &body[word_start..p] != b"bump" {
        return false;
    }
    if word_start > 0 && prev_non_ws(body, word_start) == Some(b'.') {
        return false;
    }
    let after = skip_ws(body, pos + ident_len);
    after < body.len() && (body[after] == b',' || body[after] == b')')
}

/// Find where the `ShadingContext` and `Inputs` fields of every instance of `struct S` come from: a plain
/// identifier in the function that declares it, assigned right after the declaration (`S h = {}; h.context = ctx;`)
/// and unchanged from there on.
fn verify_struct_carrier(
    s: &mut StructInfo,
    masked_str: &str,
    fns: &[FnInfo],
    gives_away: &[bool],
    struct_counts: &HashMap<String, usize>,
) {
    let Some(struct_name) = s.name.as_deref() else {
        return;
    };
    if struct_counts.get(struct_name).copied().unwrap_or(0) != 1
        || s.has_preprocessor
        || (s.ctx_field.is_none() && s.inputs_field.is_none())
    {
        return;
    }

    let b = masked_str.as_bytes();
    let needle = struct_name.as_bytes();
    let mut instantiations: Vec<(usize, String, usize)> = Vec::new();
    let mut pos = 0usize;
    while pos + needle.len() <= b.len() {
        if &b[pos..pos + needle.len()] == needle {
            let before_ok = pos == 0 || !is_ident_cont(b[pos - 1]);
            let after_ok = pos + needle.len() == b.len() || !is_ident_cont(b[pos + needle.len()]);
            if before_ok && after_ok {
                if pos >= s.struct_start && pos < s.struct_end {
                    pos += needle.len();
                    continue;
                }
                // Must appear strictly inside a parsed function body as `S <var> = {};` or `S <var>;`.
                let Some(caller_idx) = fns
                    .iter()
                    .position(|f| pos >= f.body_start && pos + needle.len() <= f.body_end)
                else {
                    return;
                };
                let caller = &fns[caller_idx];
                if caller.has_preprocessor || gives_away[caller_idx] {
                    return;
                }
                let rel_pos = pos - caller.body_start;
                let caller_body = &masked_str[caller.body_start..caller.body_end];
                let cb = caller_body.as_bytes();
                let prev_ch = prev_non_ws(cb, rel_pos);
                if !matches!(prev_ch, None | Some(b';') | Some(b'{') | Some(b'}')) {
                    return;
                }
                let Some((var_name, after_var)) = read_ident(cb, rel_pos + needle.len()) else {
                    return;
                };
                let var_rel_start = after_var - var_name.len();
                let next = skip_ws(cb, after_var);
                if next >= cb.len() {
                    return;
                }
                let decl_ok = if cb[next] == b';' {
                    true
                } else if cb[next] == b'=' && cb.get(next + 1) != Some(&b'=') {
                    let ob = skip_ws(cb, next + 1);
                    if ob < cb.len() && cb[ob] == b'{' {
                        let cb_idx = skip_ws(cb, ob + 1);
                        if cb_idx < cb.len() && cb[cb_idx] == b'}' {
                            let semi = skip_ws(cb, cb_idx + 1);
                            semi < cb.len() && cb[semi] == b';'
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    false
                };
                if !decl_ok {
                    return;
                }
                instantiations.push((caller_idx, var_name.to_owned(), var_rel_start));
            }
        }
        pos += 1;
    }

    if instantiations.is_empty() {
        return;
    }

    let mut ctx_sources = Vec::new();
    let mut inputs_sources = Vec::new();
    for &(caller_idx, ref var, declared) in &instantiations {
        let caller = &fns[caller_idx];
        let body = &masked_str[caller.body_start..caller.body_end];
        let b = body.as_bytes();
        // Two of one name could not be told apart.
        if instantiations.iter().filter(|(idx, name, _)| *idx == caller_idx && name == var).count() != 1
            || contains_ident(body, "struct")
        {
            return;
        }
        // The fields are filled right after the declaration, so nothing can skip or repeat it.
        let mut filled = vec![declared];
        let mut fields = HashMap::new();
        let mut at = body[declared..].find(';').map_or(b.len(), |end| declared + end + 1);
        while let Some((word, after)) = read_ident(b, at) {
            let Some(end) = body[after..].find(';').map(|end| after + end) else { break };
            let Some((field, value)) = body[after..end].trim_start().strip_prefix('.').and_then(|rest| rest.split_once('=')) else { break };
            if word != var {
                break;
            }
            let (field, value) = (field.trim(), value.trim());
            if !is_plain_ident(field) || value.contains(['=', '{']) || fields.insert(field, value).is_some() {
                return;
            }
            filled.push(after - word.len());
            at = end + 1;
        }
        // From there on it is only handed to `bump`, which cannot write it.
        if identifiers(body)
            .filter(|&(i, name)| name == var && prev_non_ws(b, i) != Some(b'.') && !filled.contains(&i))
            .any(|(i, name)| i < at || !is_bump_first_arg(b, i, name.len()))
        {
            return;
        }
        for (field, sources) in [(&s.ctx_field, &mut ctx_sources), (&s.inputs_field, &mut inputs_sources)] {
            let value = field.as_deref().and_then(|field| fields.get(field)).filter(|value| is_plain_ident(value));
            sources.extend(value.map(|value| (caller_idx, (*value).to_owned())));
        }
    }
    // Every instance must have its field from the function it is in.
    s.ctx_sources = Some(ctx_sources).filter(|sources| sources.len() == instantiations.len());
    s.inputs_sources = Some(inputs_sources).filter(|sources| sources.len() == instantiations.len());
}

/// Rewrite pure multi-caller helpers in `program_{tag}` to precompute their
/// zero-offset evaluation once per `vork_surface_{tag}` call.
/// Returns `Some(rewritten_source)` if at least one helper or attribute was precomputed.
pub(crate) fn memoize_surface_helpers(source: &str, tag: &str) -> Option<String> {
    let wrapper_line = "\n#line 1 \"<vork program wrapper>\"\n";
    let user_end = if let Some(pos) = source.rfind(wrapper_line) {
        pos + 1
    } else {
        let wrapper_marker = format!("vork_surface_{tag}");
        let wrapper_pos = source.find(&wrapper_marker)?;
        source[..wrapper_pos].rfind('\n').map_or(0, |n| n + 1)
    };
    let user_src = &source[..user_end];
    let masked = mask_source(user_src);
    let masked_str = std::str::from_utf8(&masked).ok()?;
    if writes_out_of_sight(masked_str) || imports_other_modules(user_src, masked_str) {
        return None;
    }

    let mut i = 0usize;
    let mut parsed_writable = 0usize;
    let mut fn_counts: HashMap<String, usize> = HashMap::new();
    let mut struct_counts: HashMap<String, usize> = HashMap::new();
    let mut fns: Vec<FnInfo> = Vec::new();
    let mut structs: Vec<StructInfo> = Vec::new();
    let mut inputs_attrs: Vec<(String, String)> = Vec::new();
    let mut inputs_struct_end: Option<usize> = None;
    let mut inputs_struct_count = 0usize;
    let mut inputs_has_preprocessor = false;
    let mut inputs_has_methods = false;

    while i < masked.len() {
        i = skip_ws(&masked, i);
        if i >= masked.len() {
            break;
        }
        if masked[i] == b'#' {
            while i < masked.len() && masked[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if masked[i] == b'[' {
            let close = find_matching(&masked, i, b'[', b']')?;
            i = close + 1;
            continue;
        }
        let item_start = i;
        let Some((first_tok, mut pos)) = read_ident(&masked, i) else {
            i += 1;
            continue;
        };
        if matches!(first_tok, "import" | "__exported" | "typedef" | "using") {
            while pos < masked.len() && masked[pos] != b';' {
                pos += 1;
            }
            i = (pos + 1).min(masked.len());
            continue;
        }
        if first_tok == "static" {
            let next = read_ident(&masked, pos).map(|(t, _)| t);
            if next != Some("const") {
                return None;
            }
            while pos < masked.len() && masked[pos] != b';' {
                if masked[pos] == b'{' {
                    pos = find_matching(&masked, pos, b'{', b'}')?;
                }
                pos += 1;
            }
            i = (pos + 1).min(masked.len());
            continue;
        }
        if matches!(first_tok, "struct" | "enum" | "interface") {
            let struct_name = if first_tok == "struct" {
                read_ident(&masked, pos).map(|(n, _)| n.to_owned())
            } else {
                None
            };
            let mut brace = pos;
            while brace < masked.len() && masked[brace] != b'{' && masked[brace] != b';' {
                brace += 1;
            }
            if brace < masked.len() && masked[brace] == b'{' {
                let close = find_matching(&masked, brace, b'{', b'}')?;
                let body = &masked_str[brace + 1..close];
                let raw_body = &user_src[brace + 1..close];
                pos = skip_ws(&masked, close + 1);
                if pos < masked.len() && masked[pos] == b';' {
                    pos += 1;
                }
                if struct_name.as_deref() == Some("Inputs") {
                    inputs_struct_count += 1;
                    inputs_has_preprocessor |= raw_body.contains('#');
                    inputs_has_methods |= body.contains('{');
                    inputs_attrs = parse_inputs_attributes(body);
                    inputs_struct_end = Some(pos);
                } else {
                    if let Some(ref sn) = struct_name {
                        *struct_counts.entry(sn.clone()).or_insert(0) += 1;
                    }
                    let (sinfo, sens_mut_ref) = parse_struct_info(
                        masked_str,
                        user_src,
                        struct_name,
                        item_start,
                        brace + 1,
                        close,
                        pos,
                    )?;
                    if sens_mut_ref {
                        return None;
                    }
                    structs.push(sinfo);
                }
                i = pos;
            } else {
                i = (brace + 1).min(masked.len());
            }
            continue;
        }
        let mut ret_tok = first_tok;
        if matches!(ret_tok, "public" | "internal" | "export" | "inline") {
            let (t, next_pos) = read_ident(&masked, pos)?;
            ret_tok = t;
            pos = next_pos;
            if matches!(ret_tok, "struct" | "enum" | "interface" | "static") {
                i = pos - ret_tok.len();
                continue;
            }
        }
        let name_start = skip_ws(&masked, pos);
        let Some((name, after_name)) = read_ident(&masked, name_start) else {
            while pos < masked.len() && masked[pos] != b';' {
                pos += 1;
            }
            i = (pos + 1).min(masked.len());
            continue;
        };
        let paren = skip_ws(&masked, after_name);
        if paren >= masked.len() || masked[paren] != b'(' {
            while pos < masked.len() && masked[pos] != b';' {
                if masked[pos] == b'{' {
                    pos = find_matching(&masked, pos, b'{', b'}')?;
                }
                pos += 1;
            }
            i = (pos + 1).min(masked.len());
            continue;
        }
        let close_paren = find_matching(&masked, paren, b'(', b')')?;
        let brace = skip_ws(&masked, close_paren + 1);
        if brace >= masked.len() || masked[brace] != b'{' {
            i = (brace + 1).min(masked.len());
            continue;
        }
        let close_brace = find_matching(&masked, brace, b'{', b'}')?;
        let fn_end = close_brace + 1;
        *fn_counts.entry(name.to_owned()).or_insert(0) += 1;

        let params_str = &masked_str[paren + 1..close_paren];
        let body_str = &masked_str[brace + 1..close_brace];
        let raw_body = &user_src[brace + 1..close_brace];
        let has_preprocessor = raw_body.contains('#');

        parsed_writable += writable_words(params_str);
        let (mut all_params, has_sensitive_mut_ref) = parse_all_params(params_str);
        if has_sensitive_mut_ref {
            return None;
        }
        if let Some(ref mut ps) = all_params {
            for p in ps.iter_mut() {
                p.unmodified = !p.is_mut_ref
                    && !has_preprocessor
                    && !mutates_or_shadows_param(body_str, &p.name);
            }
        }

        let parsed = parse_params(params_str);
        let (ctx_param, inputs_param, off_param) = match parsed {
            Some((c, inp, o)) => (Some(c), Some(inp), o),
            None => (None, None, None),
        };
        let mutates_off = off_param
            .as_deref()
            .is_some_and(|o| mutates_or_shadows_param(body_str, o));
        let pure_candidate = VALUE_RETURN_TYPES.contains(&ret_tok)
            && ctx_param.is_some()
            && !is_entry_point_name(name)
            && !name.starts_with("vork_")
            && !name.starts_with("_vork_")
            && !has_preprocessor
            && body_str.contains('(')
            && !contains_ident(body_str, "trace")
            && !contains_ident(body_str, "blend")
            && !contains_ident(body_str, "add")
            && !body_str.contains("vork_")
            && !ctx_param
                .as_deref()
                .is_some_and(|c| mutates_or_shadows_param(body_str, c))
            && !inputs_param
                .as_deref()
                .is_some_and(|p| mutates_or_shadows_param(body_str, p));

        let is_surface_side = !matches!(name, "displace" | "displacement" | "lit" | "aov")
            && !contains_ident(params_str, "DisplacementContext")
            && !contains_ident(params_str, "Lighting");

        fns.push(FnInfo {
            ret: ret_tok.to_owned(),
            name: name.to_owned(),
            params: all_params,
            ctx_param,
            inputs_param,
            off_param,
            fn_start: item_start,
            name_start,
            name_end: after_name,
            body_start: brace + 1,
            body_end: close_brace,
            fn_end,
            pure_candidate,
            mutates_off,
            has_control_flow: has_branch_or_loop(body_str),
            has_preprocessor,
            is_surface_side,
        });
        i = fn_end;
    }

    if !fns.iter().any(|f| f.pure_candidate) && inputs_attrs.is_empty() {
        return None;
    }
    // A writable parameter anywhere but on the functions above (a generic function, a method) has callers
    // that are not checked below.
    if writable_words(masked_str) != parsed_writable {
        return None;
    }

    // A function that gives its context or inputs to anything but a reader may not have them unmodified after.
    let mut own = Functions::default();
    own.add(masked_str);
    let readers = Readers { own, structs: &struct_counts };
    let gives_away: Vec<bool> =
        fns.iter().map(|f| !readers.receive_all_of(&masked_str[f.body_start..f.body_end])).collect();
    for (f, _) in fns.iter_mut().zip(&gives_away).filter(|(_, gives_away)| **gives_away) {
        for p in f.params.iter_mut().flatten() {
            p.unmodified = false;
        }
    }

    let fn_index: HashMap<&str, usize> = fns
        .iter()
        .enumerate()
        .filter(|(_, f)| fn_counts.get(&f.name).copied().unwrap_or(0) == 1)
        .map(|(idx, f)| (f.name.as_str(), idx))
        .collect();

    // Verify carrier structs (e.g. `Bump_0 : BumpHeight`) whose `ShadingContext` and
    // `Inputs` fields are proven to be initialized solely from calling functions' identifiers.
    for s in &mut structs {
        if !s.method_bodies.iter().all(|&(start, end)| readers.receive_all_of(&masked_str[start..end])) {
            s.ctx_aliases.clear();
            s.inputs_aliases.clear();
        } else {
            verify_struct_carrier(s, masked_str, &fns, &gives_away, &struct_counts);
        }
    }

    // Collect every call site to each top-level function from function bodies and struct
    // method bodies, and verify that no unaccounted call sites exist elsewhere in `masked_str`.
    let mut fn_calls_to: Vec<Vec<(usize, Vec<&str>)>> = vec![Vec::new(); fns.len()];
    let mut struct_calls_to: Vec<Vec<(usize, Vec<&str>)>> = vec![Vec::new(); fns.len()];
    let mut struct_callees: Vec<Vec<usize>> = vec![Vec::new(); structs.len()];
    let mut callees: Vec<Vec<(usize, bool)>> = vec![Vec::new(); fns.len()];
    let mut may_nonzero: HashSet<usize> = HashSet::new();
    let mut struct_called: HashSet<usize> = HashSet::new();

    for (s_idx, s) in structs.iter().enumerate() {
        for &(ms, me) in &s.method_bodies {
            let mb = &masked_str[ms..me];
            for (callee_idx, callee) in fns.iter().enumerate() {
                if !contains_ident(mb, &callee.name) {
                    continue;
                }
                let Some(calls) = find_calls(mb, ms, &callee.name, callee.name_start) else {
                    continue;
                };
                if calls.is_empty() {
                    continue;
                }
                struct_called.insert(callee_idx);
                may_nonzero.insert(callee_idx);
                struct_callees[s_idx].push(callee_idx);
                for args in calls {
                    struct_calls_to[callee_idx].push((s_idx, args));
                }
            }
        }
        struct_callees[s_idx].sort_unstable();
        struct_callees[s_idx].dedup();
    }

    for (caller_idx, caller) in fns.iter().enumerate() {
        let body = &masked_str[caller.body_start..caller.body_end];
        for (callee_idx, callee) in fns.iter().enumerate() {
            if !contains_ident(body, &callee.name) {
                continue;
            }
            let Some(calls) = find_calls(body, caller.body_start, &callee.name, callee.name_start) else {
                continue;
            };
            if calls.is_empty() {
                continue;
            }
            let mut direct_nonzero = false;
            if callee.off_param.is_some() {
                for args in &calls {
                    if args.len() == 3 {
                        let off_arg = args[2];
                        let passes_unmodified_caller_off = !caller.mutates_off
                            && caller.off_param.as_deref() == Some(off_arg);
                        if !is_zero_float2(off_arg) && !passes_unmodified_caller_off {
                            direct_nonzero = true;
                        }
                    } else {
                        direct_nonzero = true;
                    }
                }
            }
            if direct_nonzero {
                may_nonzero.insert(callee_idx);
            }
            for args in calls {
                fn_calls_to[callee_idx].push((caller_idx, args));
            }
            if caller_idx != callee_idx {
                callees[caller_idx].push((callee_idx, direct_nonzero));
            }
        }
    }

    // Every mention of a function other than its definition must be one of the calls found above.
    let mut mentions: HashMap<&str, usize> = HashMap::new();
    for (at, word) in identifiers(masked_str) {
        if prev_non_ws(&masked, at) != Some(b'.') {
            *mentions.entry(word).or_insert(0) += 1;
        }
    }
    let unaccounted_calls: Vec<bool> = fns
        .iter()
        .enumerate()
        .map(|(idx, f)| mentions[f.name.as_str()] != 1 + fn_calls_to[idx].len() + struct_calls_to[idx].len())
        .collect();

    // Propagate `may_nonzero` transitively.
    let mut changed = true;
    while changed {
        changed = false;
        for (caller_idx, edges) in callees.iter().enumerate() {
            if may_nonzero.contains(&caller_idx) {
                for &(callee_idx, _) in edges {
                    if may_nonzero.insert(callee_idx) {
                        changed = true;
                    }
                }
            }
        }
    }

    // Compute reachability (all reachable AND unconditionally reachable) from `surface`.
    let surf_idx_opt = fn_index.get("surface").copied();
    let mut reachable: HashSet<usize> = HashSet::new();
    let mut uncond_reachable: HashSet<usize> = HashSet::new();
    if let Some(surf_idx) = surf_idx_opt {
        reachable.insert(surf_idx);
        let mut stack = vec![surf_idx];
        while let Some(u) = stack.pop() {
            for &(v, _) in &callees[u] {
                if reachable.insert(v) {
                    stack.push(v);
                }
            }
            let u_body = &masked_str[fns[u].body_start..fns[u].body_end];
            for (s_idx, s) in structs.iter().enumerate() {
                if s.name.as_deref().is_some_and(|sn| contains_ident(u_body, sn)) {
                    for &v in &struct_callees[s_idx] {
                        if reachable.insert(v) {
                            stack.push(v);
                        }
                    }
                }
            }
        }

        uncond_reachable.insert(surf_idx);
        let mut ustack = vec![surf_idx];
        while let Some(u) = ustack.pop() {
            if fns[u].has_control_flow || fns[u].has_preprocessor {
                continue;
            }
            for &(v, _) in &callees[u] {
                if uncond_reachable.insert(v) {
                    ustack.push(v);
                }
            }
            let u_body = &masked_str[fns[u].body_start..fns[u].body_end];
            if contains_ident(u_body, "bump") {
                for (s_idx, s) in structs.iter().enumerate() {
                    if s.name.as_deref().is_some_and(|sn| contains_ident(u_body, sn)) {
                        for &v in &struct_callees[s_idx] {
                            if uncond_reachable.insert(v) {
                                ustack.push(v);
                            }
                        }
                    }
                }
            }
        }
    }

    // Greatest fixed point proving which function parameters and carrier-struct fields
    // carry the unmodified `surface` entry `ShadingContext` and `Inputs` at EVERY call site.
    let mut entry_ctx: Vec<Vec<bool>> = fns
        .iter()
        .enumerate()
        .map(|(fi, f)| {
            let Some(ref ps) = f.params else {
                return Vec::new();
            };
            let is_surf = surf_idx_opt == Some(fi);
            let eligible_fn = if is_surf {
                ps.len() == 2
                    && ps[0].kind == ParamKind::ShadingContext
                    && ps[1].kind == ParamKind::Inputs
                    && !f.has_preprocessor
                    && !unaccounted_calls[fi]
            } else {
                reachable.contains(&fi)
                    && fn_counts.get(&f.name).copied().unwrap_or(0) == 1
                    && !is_entry_point_name(&f.name)
                    && !f.has_preprocessor
                    && !unaccounted_calls[fi]
            };
            ps.iter()
                .enumerate()
                .map(|(pi, p)| {
                    eligible_fn
                        && p.kind == ParamKind::ShadingContext
                        && p.unmodified
                        && (!is_surf || pi == 0)
                })
                .collect()
        })
        .collect();

    let inputs_struct_ok =
        inputs_struct_count == 1 && !inputs_has_preprocessor && !inputs_has_methods;
    let mut entry_inputs: Vec<Vec<bool>> = fns
        .iter()
        .enumerate()
        .map(|(fi, f)| {
            let Some(ref ps) = f.params else {
                return Vec::new();
            };
            let is_surf = surf_idx_opt == Some(fi);
            let eligible_fn = if is_surf {
                inputs_struct_ok
                    && ps.len() == 2
                    && ps[0].kind == ParamKind::ShadingContext
                    && ps[1].kind == ParamKind::Inputs
                    && !f.has_preprocessor
                    && !unaccounted_calls[fi]
            } else {
                inputs_struct_ok
                    && reachable.contains(&fi)
                    && fn_counts.get(&f.name).copied().unwrap_or(0) == 1
                    && !is_entry_point_name(&f.name)
                    && !f.has_preprocessor
                    && !unaccounted_calls[fi]
            };
            ps.iter()
                .enumerate()
                .map(|(pi, p)| {
                    eligible_fn
                        && p.kind == ParamKind::Inputs
                        && p.unmodified
                        && (!is_surf || pi == 1)
                })
                .collect()
        })
        .collect();

    let mut struct_entry_ctx: Vec<bool> = structs.iter().map(|s| s.ctx_sources.is_some()).collect();
    let mut struct_entry_inputs: Vec<bool> = structs
        .iter()
        .map(|s| inputs_struct_ok && s.inputs_sources.is_some())
        .collect();

    let param_is_proven = |proven: &[Vec<bool>], caller_idx: usize, ident: &str| -> bool {
        let Some(ref ps) = fns[caller_idx].params else {
            return false;
        };
        ps.iter()
            .enumerate()
            .any(|(pi, p)| proven[caller_idx].get(pi).copied().unwrap_or(false) && p.name == ident)
    };

    let mut fp_changed = true;
    while fp_changed {
        fp_changed = false;
        for (si, s) in structs.iter().enumerate() {
            if struct_entry_ctx[si] {
                let ok = s.ctx_sources.as_ref().is_some_and(|srcs| {
                    srcs.iter()
                        .all(|(cidx, rhs)| param_is_proven(&entry_ctx, *cidx, rhs))
                });
                if !ok {
                    struct_entry_ctx[si] = false;
                    fp_changed = true;
                }
            }
            if struct_entry_inputs[si] {
                let ok = s.inputs_sources.as_ref().is_some_and(|srcs| {
                    srcs.iter()
                        .all(|(cidx, rhs)| param_is_proven(&entry_inputs, *cidx, rhs))
                });
                if !ok {
                    struct_entry_inputs[si] = false;
                    fp_changed = true;
                }
            }
        }
        for fi in 0..fns.len() {
            let Some(ref ps) = fns[fi].params else {
                continue;
            };
            let arity = ps.len();
            for pi in 0..arity {
                if entry_ctx[fi][pi] {
                    let fn_ok = fn_calls_to[fi].iter().all(|(cidx, args)| {
                        args.len() == arity
                            && is_plain_ident(args[pi])
                            && param_is_proven(&entry_ctx, *cidx, args[pi])
                    });
                    let struct_ok = struct_calls_to[fi].iter().all(|(si, args)| {
                        args.len() == arity
                            && struct_entry_ctx[*si]
                            && is_plain_ident(args[pi])
                            && structs[*si].ctx_aliases.contains(args[pi])
                    });
                    if !fn_ok || !struct_ok {
                        entry_ctx[fi][pi] = false;
                        fp_changed = true;
                    }
                }
                if entry_inputs[fi][pi] {
                    let fn_ok = fn_calls_to[fi].iter().all(|(cidx, args)| {
                        args.len() == arity
                            && is_plain_ident(args[pi])
                            && param_is_proven(&entry_inputs, *cidx, args[pi])
                    });
                    let struct_ok = struct_calls_to[fi].iter().all(|(si, args)| {
                        args.len() == arity
                            && struct_entry_inputs[*si]
                            && is_plain_ident(args[pi])
                            && structs[*si].inputs_aliases.contains(args[pi])
                    });
                    if !fn_ok || !struct_ok {
                        entry_inputs[fi][pi] = false;
                        fp_changed = true;
                    }
                }
            }
        }
    }

    // A shared helper returns a value computed beforehand, so what it reads must be computed before it.
    let calls: Vec<Vec<usize>> = fns
        .iter()
        .enumerate()
        .map(|(idx, f)| {
            let body = &masked_str[f.body_start..f.body_end];
            let through_structs = structs
                .iter()
                .zip(&struct_callees)
                .filter(|(s, _)| s.name.as_deref().is_some_and(|name| contains_ident(body, name)))
                .flat_map(|(_, callees)| callees);
            let mut calls: Vec<usize> = callees[idx].iter().map(|(callee, _)| callee).chain(through_structs).copied().collect();
            if fn_calls_to[idx].iter().any(|(caller, _)| *caller == idx) {
                calls.push(idx);
            }
            calls.sort_unstable();
            calls.dedup();
            calls
        })
        .collect();
    let (order, on_cycle) = callees_first(&calls);

    // Select candidates that are pure, single-definition, unconditionally reached
    // from `surface`, proven to receive unmodified entry `(ctx, inputs)` at every
    // call site, not on a cycle, and called >= 2 times, in the order to compute them.
    let mut selected: Vec<usize> = Vec::new();
    for idx in order {
        let cand = &fns[idx];
        if !cand.pure_candidate
            || on_cycle[idx]
            || fn_counts.get(&cand.name).copied().unwrap_or(0) != 1
            || !uncond_reachable.contains(&idx)
            || !entry_ctx[idx].first().copied().unwrap_or(false)
            || !entry_inputs[idx].get(1).copied().unwrap_or(false)
        {
            continue;
        }
        let total_calls = fn_calls_to[idx].len() + struct_calls_to[idx].len();
        if total_calls >= 2 {
            selected.push(idx);
        }
    }

    // Select `Attribute<T>` fields of `Inputs` that are unconditionally read on
    // every `surface()` call and read >= 2 times (either statically or inside a
    // multi-caller helper / bump height), restricting both counting and span
    // replacement strictly to calls whose `(inputs, ctx)` operands are proven
    // unmodified entry bindings at every call site.
    let mut selected_attrs: Vec<(String, String)> = Vec::new();
    let mut attr_replacements: Vec<(usize, usize, String)> = Vec::new();
    if inputs_struct_ok && inputs_struct_end.is_some() {
        if !inputs_attrs.is_empty()
            && !fn_counts.contains_key("read_attribute")
            && !fn_index.contains_key("lit")
            && !fn_index.contains_key("aov")
        {
            let attr_map: HashMap<&str, &str> = inputs_attrs
                .iter()
                .map(|(n, ty)| (n.as_str(), ty.as_str()))
                .collect();
            let mut static_counts: HashMap<String, usize> = HashMap::new();
            let mut dynamic_multi: HashSet<String> = HashSet::new();
            let mut uncond_read: HashSet<String> = HashSet::new();
            let mut all_spans: Vec<(usize, usize, String)> = Vec::new();

            // Count incoming calls to each function so an attribute read inside a
            // helper called >= 2 times (like `image_uv_0` or bump height) is detected.
            let mut fn_call_counts: Vec<usize> = vec![0; fns.len()];
            for idx in 0..fns.len() {
                fn_call_counts[idx] = fn_calls_to[idx].len() + struct_calls_to[idx].len();
                if struct_called.contains(&idx) {
                    fn_call_counts[idx] = fn_call_counts[idx].max(2);
                }
            }
            // Propagate multi-call status down the call graph (if caller is called >= 2x,
            // callees are executed >= 2x dynamically).
            let mut multi_exec: HashSet<usize> = (0..fns.len())
                .filter(|&idx| fn_call_counts[idx] >= 2)
                .collect();
            let mut prop = true;
            while prop {
                prop = false;
                for (caller_idx, edges) in callees.iter().enumerate() {
                    if multi_exec.contains(&caller_idx) {
                        for &(callee_idx, _) in edges {
                            if multi_exec.insert(callee_idx) {
                                prop = true;
                            }
                        }
                    }
                }
            }

            for (idx, f) in fns.iter().enumerate() {
                if !f.is_surface_side || f.has_preprocessor {
                    continue;
                }
                let Some(ref ps) = f.params else {
                    continue;
                };
                let entry_inputs_names: Vec<&str> = ps
                    .iter()
                    .enumerate()
                    .filter(|(pi, _)| entry_inputs[idx].get(*pi).copied().unwrap_or(false))
                    .map(|(_, p)| p.name.as_str())
                    .collect();
                let entry_ctx_names: Vec<&str> = ps
                    .iter()
                    .enumerate()
                    .filter(|(pi, _)| entry_ctx[idx].get(*pi).copied().unwrap_or(false))
                    .map(|(_, p)| p.name.as_str())
                    .collect();
                if entry_inputs_names.is_empty() || entry_ctx_names.is_empty() {
                    continue;
                }
                let body = &masked_str[f.body_start..f.body_end];
                if !body.contains("read_attribute") {
                    continue;
                }
                let spans = find_proven_read_attribute_calls(
                    body,
                    f.body_start,
                    &attr_map,
                    &entry_inputs_names,
                    &entry_ctx_names,
                );
                let is_uncond = uncond_reachable.contains(&idx) && !f.has_control_flow;
                let is_multi = multi_exec.contains(&idx);
                for (s, e, field) in spans {
                    *static_counts.entry(field.clone()).or_insert(0) += 1;
                    if is_uncond {
                        uncond_read.insert(field.clone());
                    }
                    if is_multi {
                        dynamic_multi.insert(field.clone());
                    }
                    all_spans.push((s, e, field));
                }
            }

            let mut chosen_set: HashSet<String> = HashSet::new();
            for (field, ty) in &inputs_attrs {
                let sc = static_counts.get(field).copied().unwrap_or(0);
                if uncond_read.contains(field) && (sc >= 2 || dynamic_multi.contains(field)) {
                    chosen_set.insert(field.clone());
                    selected_attrs.push((field.clone(), ty.clone()));
                }
            }
            for (s, e, field) in all_spans {
                if chosen_set.contains(&field) {
                    attr_replacements.push((s, e, format!("_vork_mattr_{field}")));
                }
            }
        }
    }

    if selected.is_empty() && selected_attrs.is_empty() {
        return None;
    }

    // Locate the insertion point inside `vork_surface_<tag>` right before `surface(ctx, inputs)` is called.
    // In `vork-slang`, `vork_surface_<tag>` decodes `ctx` and `inputs` and then runs either:
    //   `vork_begin_blend(0xffffffffu);` or `Closure c = surface(ctx, inputs);` or `Hair c = surface(ctx, inputs);`.
    let wrapper_tail = &source[user_end..];
    let call_anchors = [
        "    vork_begin_blend(0xffffffffu);",
        "    Closure c = surface(ctx, inputs);",
        "    Hair c = surface(ctx, inputs);",
    ];
    let mut insert_offsets: Vec<usize> = Vec::new();
    for anchor in call_anchors {
        let mut search = 0;
        while let Some(rel) = wrapper_tail[search..].find(anchor) {
            insert_offsets.push(user_end + search + rel);
            search += rel + anchor.len();
        }
    }
    if insert_offsets.is_empty() {
        return None;
    }
    insert_offsets.sort_unstable();
    insert_offsets.dedup();

    // Build `_vork_precompute_memo(ctx, inputs)`: first precompute repeated attributes,
    // then the selected helper functions, each after those it reads.
    let mut precompute = String::from("\nvoid _vork_precompute_memo(ShadingContext ctx,Inputs inputs) {");
    for (field, _) in &selected_attrs {
        let _ = write!(
            precompute,
            "_vork_mattr_{field}=read_attribute(inputs.{field},ctx);"
        );
    }
    for &idx in &selected {
        let cand = &fns[idx];
        if cand.off_param.is_some() {
            let _ = write!(
                precompute,
                "_vork_mval_{name}=_vork_mimpl_{name}(ctx,inputs,float2(0.));",
                name = cand.name
            );
        } else {
            let _ = write!(
                precompute,
                "_vork_mval_{name}=_vork_mimpl_{name}(ctx,inputs);",
                name = cand.name
            );
        }
    }
    precompute.push_str("}\n");

    // Collect all non-overlapping edits and apply from highest byte offset to lowest.
    let mut edits: Vec<(usize, usize, u8, String)> = Vec::new();
    if let Some(inputs_end) = inputs_struct_end {
        if !selected_attrs.is_empty() {
            let mut decls = String::from("\n");
            for (field, ty) in &selected_attrs {
                let _ = writeln!(decls, "static AttributeSample<{ty}> _vork_mattr_{field};");
            }
            edits.push((inputs_end, inputs_end, 0, decls));
        }
    }
    for (s, e, rep) in attr_replacements {
        edits.push((s, e, 1, rep));
    }
    for &idx in &selected {
        let cand = &fns[idx];
        let ctx = cand.ctx_param.as_deref().unwrap();
        let inputs = cand.inputs_param.as_deref().unwrap();
        let wrapper = if let Some(off) = &cand.off_param {
            if may_nonzero.contains(&idx) {
                format!(
                    "\n{ret} {name}(ShadingContext {ctx},Inputs {inputs},float2 {off}) {{\
                    if({off}.x==0. && {off}.y==0.) return _vork_mval_{name};\
                    return _vork_mimpl_{name}({ctx},{inputs},{off});\
                    }}\n",
                    ret = cand.ret,
                    name = cand.name,
                )
            } else {
                format!(
                    "\n{ret} {name}(ShadingContext {ctx},Inputs {inputs},float2 {off}) {{\
                    return _vork_mval_{name};\
                    }}\n",
                    ret = cand.ret,
                    name = cand.name,
                )
            }
        } else {
            format!(
                "\n{ret} {name}(ShadingContext {ctx},Inputs {inputs}) {{\
                return _vork_mval_{name};\
                }}\n",
                ret = cand.ret,
                name = cand.name,
            )
        };
        let global = format!("static {ret} _vork_mval_{name};\n", ret = cand.ret, name = cand.name);
        let impl_name = format!("_vork_mimpl_{}", cand.name);
        edits.push((cand.fn_start, cand.fn_start, 0, global));
        edits.push((cand.name_start, cand.name_end, 1, impl_name));
        edits.push((cand.fn_end, cand.fn_end, 2, wrapper));
    }
    edits.push((user_end, user_end, 3, precompute));
    for &offset in &insert_offsets {
        edits.push((offset, offset, 4, "    _vork_precompute_memo(ctx, inputs);\n".to_owned()));
    }
    edits.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(b.2.cmp(&a.2)));

    let mut out = source.to_owned();
    for (s, e, _, rep) in edits {
        out.replace_range(s..e, &rep);
    }

    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn precomputes_multi_caller_pure_helpers_zero_only_without_branch() {
        let src = r#"
import vork;
struct Inputs { Image tex; };
float4 blender_image(Image image, float2 uv, ShadingContext ctx) {
    ctx.duv_dx[0] = float2(0.);
    return sample(image, uv, ctx);
}
float3 node_a(ShadingContext ctx, Inputs inputs, float2 off) {
    return blender_image(inputs.tex, off, ctx).rgb;
}
float3 node_b(ShadingContext ctx, Inputs inputs, float2 off) {
    return node_a(ctx, inputs, off) * 0.5;
}
Closure surface(ShadingContext ctx, Inputs inputs) {
    float3 x = node_a(ctx, inputs, float2(0.)) + node_b(ctx, inputs, float2(0.));
    Closure c = {}; c.base_color = x; return c;
}
public void vork_surface_abc(float4 a[4], uint base, out float4 r[4]) {
    ShadingContext ctx = {}; Inputs inputs = {};
    Closure c = surface(ctx, inputs);
}
"#;
        let rewritten = memoize_surface_helpers(src, "abc").expect("node_a should be memoized");
        assert!(rewritten.contains("static float3 _vork_mval_node_a;"));
        assert!(rewritten.contains("return _vork_mval_node_a;"));
        assert!(!rewritten.contains("off.x==0. && off.y==0."), "zero-only node_a needs no branch");
        assert!(!rewritten.contains("_vork_mval_node_b"), "single-caller node_b skipped");
        assert!(rewritten.contains("_vork_precompute_memo(ctx, inputs);"));
    }

    #[test]
    fn precomputes_shared_bump_and_albedo_helper_with_offset_guard() {
        let src = r#"
import vork;
struct Inputs { Image tex; };
float3 node_h(ShadingContext ctx, Inputs inputs, float2 off) {
    return float3(sample(inputs.tex, off, ctx).r);
}
struct Bump_0 : BumpHeight {
    ShadingContext context; Inputs parameters; float2 origin;
    float evaluate(float2 delta) {
        let ctx = context; let inputs = parameters; let off = origin + delta;
        return node_h(ctx, inputs, off).x;
    }
};
float3 node_n(ShadingContext ctx, Inputs inputs, float2 off) {
    Bump_0 h = {}; h.context = ctx; h.parameters = inputs; h.origin = off;
    return bump(h, ctx.NORMAL, ctx.position_dx, ctx.position_dy);
}
Closure surface(ShadingContext ctx, Inputs inputs) {
    Closure c = {};
    c.geometry_normal = node_n(ctx, inputs, float2(0.));
    c.base_color = node_h(ctx, inputs, float2(0.));
    return c;
}
public void vork_surface_bmp(float4 a[4], uint base, out float4 r[4]) {
    ShadingContext ctx = {}; Inputs inputs = {};
    Closure c = surface(ctx, inputs);
}
"#;
        let rewritten = memoize_surface_helpers(src, "bmp").expect("node_h should be memoized");
        assert!(rewritten.contains("static float3 _vork_mval_node_h;"));
        assert!(rewritten.contains("if(off.x==0. && off.y==0.) return _vork_mval_node_h;"));
        assert!(rewritten.contains("_vork_precompute_memo(ctx, inputs);"));
    }

    #[test]
    fn skips_helper_when_caller_mutates_context() {
        let src = r#"
struct Inputs {};
float3 helper(ShadingContext ctx, Inputs inputs) {
    return float3(ctx.POSITION.x);
}
Closure surface(ShadingContext ctx, Inputs inputs) {
    float3 a = helper(ctx, inputs);
    ctx.POSITION += float3(1.);
    float3 b = helper(ctx, inputs);
    Closure c = {}; c.base_color = a + b; return c;
}
public void vork_surface_mut(float4 a[4], uint base, out float4 r[4]) {
    Closure c = surface(ctx, inputs);
}
"#;
        assert!(memoize_surface_helpers(src, "mut").is_none());
    }

    #[test]
    fn places_precompute_before_outlined_wrapper_directives() {
        let src = r#"
import vork;
struct Inputs { Image tex; };
float3 node_a(ShadingContext ctx, Inputs inputs, float2 off) {
    return sample(inputs.tex, off, ctx).rgb;
}
Blend surface(ShadingContext ctx, Inputs inputs) {
    Closure a = {}; a.base_color = node_a(ctx, inputs, float2(0.));
    Closure b = {}; b.base_color = node_a(ctx, inputs, float2(0.)) * 0.5;
    return blend(a, b, 0.25);
}
#line 1 "<vork program wrapper>"
#ifdef VORK_PATH_SLANG_OUTLINE
public void vork_surface_out(float4 a[4], uint base, uint lobe, float u, out float4 r[4], out float4 lobes) {
    ShadingContext ctx = {}; Inputs inputs = {};
    vork_begin_blend(0xffffffffu);
}
#else
public void vork_surface_out(float4 a[4], uint base, uint lobe, float u, out float4 r[4], out float4 lobes) {
    ShadingContext ctx = {}; Inputs inputs = {};
    vork_begin_blend(0xffffffffu);
}
#endif
"#;
        let rewritten = memoize_surface_helpers(src, "out").expect("node_a should be memoized");
        let pre_pos = rewritten.find("void _vork_precompute_memo(").unwrap();
        let ifdef_pos = rewritten.find("#ifdef VORK_PATH_SLANG_OUTLINE").unwrap();
        assert!(pre_pos < ifdef_pos, "_vork_precompute_memo must be defined outside #ifdef VORK_PATH_SLANG_OUTLINE");
        assert_eq!(rewritten.matches("_vork_precompute_memo(ctx, inputs);").count(), 2);
    }

    #[test]
    fn precomputes_repeated_attribute_reads() {
        let src = r#"
import vork;
struct Inputs { Image tex; Attribute<float2> uv_0; };
float3 image_uv(ShadingContext ctx, Inputs inputs, float2 off) {
    let uv = read_attribute(inputs.uv_0, ctx);
    float2 p = uv.value + uv.dx * off.x + uv.dy * off.y;
    return float3(p, 0.);
}
float3 sample_tex(ShadingContext ctx, Inputs inputs, float2 off) {
    float3 p = image_uv(ctx, inputs, off);
    off.x += 1.; float3 px = image_uv(ctx, inputs, off); off.x -= 1.;
    off.y += 1.; float3 py = image_uv(ctx, inputs, off); off.y -= 1.;
    return sample(inputs.tex, p.xy, ctx).rgb + px * 0. + py * 0.;
}
Closure surface(ShadingContext ctx, Inputs inputs) {
    Closure c = {}; c.base_color = sample_tex(ctx, inputs, float2(0.)); return c;
}
#line 1 "<vork program wrapper>"
public void vork_surface_attr(float4 a[4], uint base, out float4 r[4]) {
    ShadingContext ctx = {}; Inputs inputs = {};
    Closure c = surface(ctx, inputs);
}
"#;
        let rewritten = memoize_surface_helpers(src, "attr").expect("uv_0 should be precomputed");
        assert!(rewritten.contains("static AttributeSample<float2> _vork_mattr_uv_0;"));
        assert!(rewritten.contains("_vork_mattr_uv_0=read_attribute(inputs.uv_0,ctx);"));
        assert!(rewritten.contains("let uv = _vork_mattr_uv_0;"));
        assert_eq!(rewritten.matches("read_attribute(inputs.uv_0").count(), 1);
    }

    #[test]
    fn preserves_modified_inputs_copy_and_helper_called_with_modified_copy() {
        // Case 1: Only one proven read of `inputs.uv_0` alongside `copied.uv_0` and
        // a helper called with both `inputs` and a modified copy `alt` -> nothing rewritten.
        let src_once = r#"
import vork;
struct Inputs { Attribute<float2> uv_0; Attribute<float2> uv_1; };
float2 read_both(ShadingContext ctx, Inputs inputs) {
    Inputs copied = inputs;
    copied.uv_0 = inputs.uv_1;
    float a = read_attribute(inputs.uv_0, ctx).value.x;
    float b = read_attribute(copied.uv_0, ctx).value.x;
    return float2(a, b);
}
float read_uv0(ShadingContext ctx, Inputs inputs) {
    return read_attribute(inputs.uv_0, ctx).value.x;
}
Closure surface(ShadingContext ctx, Inputs inputs) {
    float2 both = read_both(ctx, inputs);
    Inputs alt = inputs;
    alt.uv_0 = inputs.uv_1;
    float c0 = read_uv0(ctx, inputs);
    float c1 = read_uv0(ctx, alt);
    return unlit(float3(both.x + (c0 - both.x), both.y, c1));
}
#line 1 "<vork program wrapper>"
public void vork_surface_copy(float4 a[4], uint base, out float4 r[4]) {
    ShadingContext ctx = {}; Inputs inputs = {};
    Closure c = surface(ctx, inputs);
}
"#;
        assert!(
            memoize_surface_helpers(src_once, "copy").is_none(),
            "modified Inputs copy and helper with modified copy must not be memoized or aliased"
        );

        // Case 2: Two proven reads of `inputs.uv_0` (surface + read_both) CAN precompute
        // `_vork_mattr_uv_0`, while `read_attribute(copied.uv_0, ctx)` and `read_uv0`
        // (called with `alt`) must remain untouched.
        let src_mixed = r#"
import vork;
struct Inputs { Attribute<float2> uv_0; Attribute<float2> uv_1; };
float2 read_both(ShadingContext ctx, Inputs inputs) {
    Inputs copied = inputs;
    copied.uv_0 = inputs.uv_1;
    float a = read_attribute(inputs.uv_0, ctx).value.x;
    float b = read_attribute(copied.uv_0, ctx).value.x;
    return float2(a, b);
}
float read_uv0(ShadingContext ctx, Inputs inputs) {
    return read_attribute(inputs.uv_0, ctx).value.x;
}
Closure surface(ShadingContext ctx, Inputs inputs) {
    float direct = read_attribute(inputs.uv_0, ctx).value.x;
    float2 both = read_both(ctx, inputs);
    Inputs alt = inputs;
    alt.uv_0 = inputs.uv_1;
    float c0 = read_uv0(ctx, inputs);
    float c1 = read_uv0(ctx, alt);
    return unlit(float3(direct + both.x + c0, both.y, c1));
}
#line 1 "<vork program wrapper>"
public void vork_surface_mix(float4 a[4], uint base, out float4 r[4]) {
    ShadingContext ctx = {}; Inputs inputs = {};
    Closure c = surface(ctx, inputs);
}
"#;
        let rewritten = memoize_surface_helpers(src_mixed, "mix")
            .expect("proven unmodified reads of uv_0 should still precompute");
        assert!(rewritten.contains("static AttributeSample<float2> _vork_mattr_uv_0;"));
        assert!(
            rewritten.contains("float a = _vork_mattr_uv_0.value.x;"),
            "proven read inside read_both should use cached uv_0"
        );
        assert!(
            rewritten.contains("float direct = _vork_mattr_uv_0.value.x;"),
            "proven read in surface should use cached uv_0"
        );
        assert!(
            rewritten.contains("float b = read_attribute(copied.uv_0, ctx).value.x;"),
            "read from modified Inputs copy must remain untouched"
        );
        assert!(
            rewritten.contains("float read_uv0(ShadingContext ctx, Inputs inputs) {\n    return read_attribute(inputs.uv_0, ctx).value.x;\n}"),
            "helper called with modified Inputs copy must neither be memoized nor have its read rewritten"
        );
        assert!(!rewritten.contains("_vork_mval_read_uv0"));
    }

    #[test]
    fn preserves_distinct_shading_contexts() {
        let src = r#"
import vork;
struct Inputs { Attribute<float2> uv_0; };
float read_uv(ShadingContext ctx, Inputs inputs) {
    return read_attribute(inputs.uv_0, ctx).value.x;
}
Closure surface(ShadingContext ctx, Inputs inputs) {
    ShadingContext alt_ctx = ctx;
    alt_ctx.POSITION += float3(1., 0., 0.);
    float a = read_attribute(inputs.uv_0, ctx).value.x;
    float b = read_attribute(inputs.uv_0, alt_ctx).value.x;
    float c0 = read_uv(ctx, inputs);
    float c1 = read_uv(alt_ctx, inputs);
    return unlit(float3(a + c0, b, c1));
}
#line 1 "<vork program wrapper>"
public void vork_surface_ctx(float4 a[4], uint base, out float4 r[4]) {
    ShadingContext ctx = {}; Inputs inputs = {};
    Closure c = surface(ctx, inputs);
}
"#;
        assert!(
            memoize_surface_helpers(src, "ctx").is_none(),
            "reads and helpers using a distinct ShadingContext must not be conflated"
        );
    }

    #[test]
    fn skips_mutated_or_shadowed_inputs_and_struct_body_reads() {
        let mutated_inputs = r#"
import vork;
struct Inputs { Attribute<float2> uv_0; Attribute<float2> uv_1; };
Closure surface(ShadingContext ctx, Inputs inputs) {
    float a = read_attribute(inputs.uv_0, ctx).value.x;
    inputs.uv_0 = inputs.uv_1;
    float b = read_attribute(inputs.uv_0, ctx).value.x;
    return unlit(float3(a, b, 0.));
}
#line 1 "<vork program wrapper>"
public void vork_surface_mi(float4 a[4], uint base, out float4 r[4]) {
    ShadingContext ctx = {}; Inputs inputs = {};
    Closure c = surface(ctx, inputs);
}
"#;
        assert!(memoize_surface_helpers(mutated_inputs, "mi").is_none());

        let shadowed_inputs = r#"
import vork;
struct Inputs { Attribute<float2> uv_0; Attribute<float2> uv_1; };
Closure surface(ShadingContext ctx, Inputs inputs) {
    float a = read_attribute(inputs.uv_0, ctx).value.x;
    float b = 0.;
    {
        Inputs inputs = inputs;
        inputs.uv_0 = inputs.uv_1;
        b = read_attribute(inputs.uv_0, ctx).value.x;
    }
    return unlit(float3(a, b, 0.));
}
#line 1 "<vork program wrapper>"
public void vork_surface_sh(float4 a[4], uint base, out float4 r[4]) {
    ShadingContext ctx = {}; Inputs inputs = {};
    Closure c = surface(ctx, inputs);
}
"#;
        assert!(memoize_surface_helpers(shadowed_inputs, "sh").is_none());

        let paren_mutated = r#"
import vork;
struct Inputs { Attribute<float2> uv_0; Attribute<float2> uv_1; };
Closure surface(ShadingContext ctx, Inputs inputs) {
    float a = read_attribute(inputs.uv_0, ctx).value.x;
    (inputs).uv_0 = inputs.uv_1;
    float b = read_attribute(inputs.uv_0, ctx).value.x;
    return unlit(float3(a, b, 0.));
}
#line 1 "<vork program wrapper>"
public void vork_surface_pm(float4 a[4], uint base, out float4 r[4]) {
    ShadingContext ctx = {}; Inputs inputs = {};
    Closure c = surface(ctx, inputs);
}
"#;
        assert!(memoize_surface_helpers(paren_mutated, "pm").is_none());

        let struct_body_read = r#"
import vork;
struct Inputs { Attribute<float2> uv_0; Attribute<float2> uv_1; };
struct Reader {
    ShadingContext ctx; Inputs inputs;
    float eval() { return read_attribute(inputs.uv_0, ctx).value.x; }
};
Closure surface(ShadingContext ctx, Inputs inputs) {
    float a = read_attribute(inputs.uv_0, ctx).value.x;
    Reader r = {}; r.ctx = ctx; r.inputs = inputs; r.inputs.uv_0 = inputs.uv_1;
    return unlit(float3(a, r.eval(), 0.));
}
#line 1 "<vork program wrapper>"
public void vork_surface_sb(float4 a[4], uint base, out float4 r[4]) {
    ShadingContext ctx = {}; Inputs inputs = {};
    Closure c = surface(ctx, inputs);
}
"#;
        assert!(
            memoize_surface_helpers(struct_body_read, "sb").is_none(),
            "direct read_attribute inside struct body must never be rewritten"
        );
    }

    #[test]
    fn verifies_bump_carrier_inputs_and_rejects_modified_bump_carrier() {
        let modified_bump = r#"
import vork;
struct Inputs { Attribute<float2> uv_0; Attribute<float2> uv_1; };
float3 node_h(ShadingContext ctx, Inputs inputs, float2 off) {
    let uv = read_attribute(inputs.uv_0, ctx);
    return float3(uv.value + off, 0.);
}
struct Bump_0 : BumpHeight {
    ShadingContext context; Inputs parameters; float2 origin;
    float evaluate(float2 delta) {
        let ctx = context; let inputs = parameters; let off = origin + delta;
        return node_h(ctx, inputs, off).x;
    }
};
float3 node_n(ShadingContext ctx, Inputs inputs, float2 off) {
    Inputs copied = inputs;
    copied.uv_0 = inputs.uv_1;
    Bump_0 h = {}; h.context = ctx; h.parameters = copied; h.origin = off;
    return bump(h, ctx.NORMAL, ctx.position_dx, ctx.position_dy);
}
Closure surface(ShadingContext ctx, Inputs inputs) {
    Closure c = {};
    c.geometry_normal = node_n(ctx, inputs, float2(0.));
    c.base_color = node_h(ctx, inputs, float2(0.));
    return c;
}
#line 1 "<vork program wrapper>"
public void vork_surface_mbmp(float4 a[4], uint base, out float4 r[4]) {
    ShadingContext ctx = {}; Inputs inputs = {};
    Closure c = surface(ctx, inputs);
}
"#;
        assert!(
            memoize_surface_helpers(modified_bump, "mbmp").is_none(),
            "BumpHeight carrier constructed with modified Inputs must disqualify callee memoization"
        );

        let valid_bump = r#"
import vork;
struct Inputs { Attribute<float2> uv_0; };
float3 node_h(ShadingContext ctx, Inputs inputs, float2 off) {
    let uv = read_attribute(inputs.uv_0, ctx);
    return float3(uv.value + off, 0.);
}
struct Bump_0 : BumpHeight {
    ShadingContext context; Inputs parameters; float2 origin;
    float evaluate(float2 delta) {
        let ctx = context; let inputs = parameters; let off = origin + delta;
        return node_h(ctx, inputs, off).x;
    }
};
float3 node_n(ShadingContext ctx, Inputs inputs, float2 off) {
    Bump_0 h = {}; h.context = ctx; h.parameters = inputs; h.origin = off;
    return bump(h, ctx.NORMAL, ctx.position_dx, ctx.position_dy);
}
Closure surface(ShadingContext ctx, Inputs inputs) {
    Closure c = {};
    c.geometry_normal = node_n(ctx, inputs, float2(0.));
    c.base_color = node_h(ctx, inputs, float2(0.));
    return c;
}
#line 1 "<vork program wrapper>"
public void vork_surface_vbmp(float4 a[4], uint base, out float4 r[4]) {
    ShadingContext ctx = {}; Inputs inputs = {};
    Closure c = surface(ctx, inputs);
}
"#;
        let rewritten = memoize_surface_helpers(valid_bump, "vbmp")
            .expect("proven BumpHeight carrier should allow uv_0 and node_h memoization");
        assert!(rewritten.contains("static AttributeSample<float2> _vork_mattr_uv_0;"));
        assert!(rewritten.contains("let uv = _vork_mattr_uv_0;"));
        assert!(rewritten.contains("static float3 _vork_mval_node_h;"));
    }

    /// A material whose `surface` calls every helper often enough to be selected.
    fn material(helpers: &str, body: &str) -> String {
        format!(
            "import vork;\nstruct Inputs {{ float scale; }};\n{helpers}\n\
             Closure surface(ShadingContext ctx, Inputs inputs) {{\n{body}\n}}\n\
             #line 1 \"<vork program wrapper>\"\n\
             public void vork_surface_t(float4 a[4], uint base, out float4 r[4]) {{\n    \
             ShadingContext ctx = {{}}; Inputs inputs = {{}};\n    Closure c = surface(ctx, inputs);\n}}\n"
        )
    }

    /// The names `_vork_precompute_memo` computes, in the order it computes them.
    fn computed(rewritten: &str) -> Vec<&str> {
        let start = rewritten.find("void _vork_precompute_memo(").unwrap();
        let line = rewritten[start..].lines().next().unwrap();
        line.split("_vork_mval_").skip(1).map(|t| t.split('=').next().unwrap()).collect()
    }

    #[test]
    fn a_helper_is_computed_after_every_helper_it_reads() {
        // `a` reads `b` directly; `d` reads `b` through a helper that is not repeated.
        let src = material(
            "float a(ShadingContext ctx, Inputs inputs) { return b(ctx, inputs) * 2.; }\n\
             float d(ShadingContext ctx, Inputs inputs) { return once(ctx, inputs) + 1.; }\n\
             float once(ShadingContext ctx, Inputs inputs) { return b(ctx, inputs) * 3.; }\n\
             float b(ShadingContext ctx, Inputs inputs) { return sin(ctx.POSITION.x * inputs.scale); }",
            "return unlit(float3(a(ctx, inputs) + a(ctx, inputs), d(ctx, inputs) + d(ctx, inputs), b(ctx, inputs)));",
        );
        let rewritten = memoize_surface_helpers(&src, "t").unwrap();
        assert_eq!(computed(&rewritten), ["b", "a", "d"]);

        // Through the method of a height a bump evaluates.
        let src = material(
            "float3 n(ShadingContext ctx, Inputs inputs, float2 off) {\n\
             Height h = {}; h.context = ctx; h.parameters = inputs; h.origin = off;\n\
             return bump(h, ctx.NORMAL, ctx.position_dx, ctx.position_dy); }\n\
             struct Height : BumpHeight { ShadingContext context; Inputs parameters; float2 origin;\n\
             float evaluate(float2 delta) { return height(context, parameters, origin + delta); } };\n\
             float height(ShadingContext ctx, Inputs inputs, float2 off) { return sin(ctx.POSITION.x + off.x); }",
            "Closure c = {}; c.geometry_normal = n(ctx, inputs, float2(0.)); c.coat_normal = n(ctx, inputs, float2(0.));\n\
             c.base_color = float3(height(ctx, inputs, float2(0.))); return c;",
        );
        let rewritten = memoize_surface_helpers(&src, "t").unwrap();
        assert_eq!(computed(&rewritten), ["height", "n"]);
    }

    #[test]
    fn a_bump_whose_context_was_written_shares_nothing() {
        let source = |write: &str| material(
            &format!("float height(ShadingContext ctx, Inputs inputs, float2 off) {{ return sin(ctx.POSITION.x + off.x); }}\n\
             struct Height : BumpHeight {{ ShadingContext context; Inputs parameters; float2 origin;\n\
             float evaluate(float2 delta) {{ return height(context, parameters, origin + delta); }} }};\n\
             float3 n(ShadingContext ctx, Inputs inputs, float2 off) {{\n\
             Height h = {{}}; h.context = ctx; h.parameters = inputs; h.origin = off; {write}\n\
             return bump(h, ctx.NORMAL, ctx.position_dx, ctx.position_dy); }}"),
            "Closure c = {}; c.geometry_normal = n(ctx, inputs, float2(0.)); c.base_color = float3(height(ctx, inputs, float2(0.))); return c;",
        );
        assert!(memoize_surface_helpers(&source(""), "t").is_some());
        for write in ["if (ctx.front_facing) h.context = ctx;", "h.context = ctx;", "{ h.origin = off; }", "Height g = h;", "h.context.time = 1.;", "(h.context.time) = 1.;", "++(h.context.time);", "(h.context).time += 1.;", "++h.context.time;"] {
            assert!(memoize_surface_helpers(&source(write), "t").is_none(), "{write}");
        }
    }

    #[test]
    fn a_bump_that_may_not_have_its_inputs_shares_nothing() {
        let source = |fill: &str| material(
            &format!("float height(ShadingContext ctx, Inputs inputs, float2 off) {{ return sin(ctx.POSITION.x + off.x) * inputs.scale; }}\n\
             struct Height : BumpHeight {{ ShadingContext context; Inputs parameters; float2 origin;\n\
             float evaluate(float2 delta) {{ return height(context, parameters, origin + delta); }} }};\n\
             float3 n(ShadingContext ctx, Inputs inputs, float2 off) {{\n\
             Height h = {{}}; {fill} return bump(h, ctx.NORMAL, ctx.position_dx, ctx.position_dy); }}"),
            "Closure c = {}; c.geometry_normal = n(ctx, inputs, float2(0.)); c.base_color = float3(height(ctx, inputs, float2(0.))); return c;",
        );
        let shares = |fill: &str| memoize_surface_helpers(&source(fill), "t").is_some();
        assert!(shares("h.context=ctx; h . parameters = inputs; h.origin = off + float2(0., 0.);"));
        for fill in [
            "h.context = ctx;",
            "h.context = ctx; if (ctx.front_facing) h.parameters = inputs;",
            "h.context = ctx; if (ctx.front_facing) { h.parameters = inputs; }",
            "h.context = ctx; while (false) h.parameters = inputs;",
            "h.context = ctx; h.parameters = inputs; h.parameters = {};",
            "h.context = ctx; h.parameters.scale = inputs.scale;",
            "Inputs other = {}; h.context = ctx; h.parameters = other;",
        ] {
            assert!(!shares(fill), "{fill}");
        }
    }

    #[test]
    fn a_bump_shares_only_what_it_reads_unmodified() {
        let source = |body: &str| material(
            &format!("float height(ShadingContext ctx, Inputs inputs, float2 off) {{ return sin(ctx.POSITION.x + off.x) * inputs.scale; }}\n\
             struct Height : BumpHeight {{ ShadingContext context; Inputs parameters; float2 origin;\n\
             float evaluate(float2 delta) {{ {body} }} }};\n\
             float3 n(ShadingContext ctx, Inputs inputs, float2 off) {{\n\
             Height h = {{}}; h.context = ctx; h.parameters = inputs; h.origin = off;\n\
             return bump(h, ctx.NORMAL, ctx.position_dx, ctx.position_dy); }}"),
            "Closure c = {}; c.geometry_normal = n(ctx, inputs, float2(0.)); c.base_color = float3(height(ctx, inputs, float2(0.))); return c;",
        );
        let shares = |body: &str| memoize_surface_helpers(&source(body), "t").is_some_and(|text| text.contains("_vork_mval_height"));
        assert!(shares("return height(context, parameters, origin + delta);"));
        assert!(shares("let c = context; let p = parameters; let o = origin + delta; return height(c, p, o);"));
        for body in [
            "Inputs p = parameters; float a = height(context, p, origin + delta); ++(p.scale); return height(context, p, origin + delta) - a;",
            "Inputs p = parameters; p.scale = 2.; return height(context, p, origin + delta);",
            "var p = parameters; (p.scale) += 2.; return height(context, p, origin + delta);",
            "let p = parameters; { Inputs p = {}; return height(context, p, origin + delta); }",
            "let p = parameters; { Inputs a, p; return height(context, p, origin + delta); }",
            "float a; { let p = parameters; a = height(context, p, origin + delta); } return a - height(context, p, origin + delta);",
            "{ Inputs a, parameters; return height(context, parameters, origin + delta); }",
        ] {
            assert!(!shares(body), "{body}");
        }
    }

    #[test]
    fn a_helper_mentioned_other_than_in_a_call_is_left_alone() {
        let source = |other: &str| material(
            &format!("float h(ShadingContext ctx, Inputs inputs) {{ return sin(ctx.POSITION.x); }}\n\
             float changed(ShadingContext ctx, Inputs inputs) {{ ctx.POSITION.x = 1.; return {other}; }}"),
            "return unlit(float3(h(ctx, inputs), h(ctx, inputs), changed(ctx, inputs)));",
        );
        assert!(memoize_surface_helpers(&source("ctx.POSITION.x"), "t").is_some());
        for other in ["h(ctx, inputs)", "\n#if 1\nh\n#else\nsin\n#endif\n(ctx, inputs)", "(h)(ctx, inputs)", "call(h, ctx, inputs)"] {
            assert!(memoize_surface_helpers(&source(other), "t").is_none(), "{other}");
        }
    }

    #[test]
    fn helpers_already_in_order_keep_it() {
        let src = material(
            "float x(ShadingContext ctx, Inputs inputs) { return sin(ctx.POSITION.x); }\n\
             float y(ShadingContext ctx, Inputs inputs) { return sin(ctx.POSITION.y); }\n\
             float z(ShadingContext ctx, Inputs inputs) { return y(ctx, inputs) + x(ctx, inputs); }",
            "return unlit(float3(x(ctx, inputs), y(ctx, inputs), z(ctx, inputs) + z(ctx, inputs)));",
        );
        assert_eq!(computed(&memoize_surface_helpers(&src, "t").unwrap()), ["x", "y", "z"]);
    }

    #[test]
    fn a_helper_that_reaches_itself_is_left_alone() {
        let src = material(
            "float a(ShadingContext ctx, Inputs inputs) { return b(ctx, inputs) * 2.; }\n\
             float b(ShadingContext ctx, Inputs inputs) { return a(ctx, inputs) * .5; }\n\
             float own(ShadingContext ctx, Inputs inputs) { return own(ctx, inputs) * .5; }\n\
             float c(ShadingContext ctx, Inputs inputs) { return sin(ctx.POSITION.x); }",
            "return unlit(float3(a(ctx, inputs) + a(ctx, inputs), b(ctx, inputs) + own(ctx, inputs), c(ctx, inputs) + c(ctx, inputs)));",
        );
        assert_eq!(computed(&memoize_surface_helpers(&src, "t").unwrap()), ["c"]);
    }

    /// Whether `h`, read before and after `statement`, is computed once.
    fn shared(extra: &str, statement: &str) -> bool {
        let helper = format!("{extra}\nfloat h(ShadingContext ctx, Inputs inputs) {{ return sin(ctx.POSITION.x); }}");
        let body = format!("float before = h(ctx, inputs); {statement} return unlit(float3(before, h(ctx, inputs), 0.));");
        memoize_surface_helpers(&material(&helper, &body), "t").is_some()
    }

    #[test]
    fn nothing_is_shared_when_a_call_may_write_the_context() {
        assert!(shared("", ""));
        let pair = "struct Pair<A, B> { A a; B b; };\nvoid second(Pair<float, float> a, inout float3 p) { p.x += a.a; }";
        for (what, extra, statement) in [
            ("a function", "void tweak(inout float3 p) { p.x += 1.; }", "tweak(ctx.POSITION);"),
            ("parentheses", "void tweak(inout float3 p) { p.x += 1.; }", "tweak((ctx.POSITION));"),
            ("a member of parentheses", "void tweak(inout float3 p) { p.x += 1.; }", "tweak((ctx).POSITION);"),
            ("a choice in parentheses", "void tweak(inout float3 p) { p.x += 1.; }", "tweak((before > 0. ? ctx : ctx).POSITION);"),
            ("an element of parentheses", "void tweak(inout float2 p) { p.x += 1.; }", "tweak((ctx.duv_dx)[0]);"),
            ("a cast", "void tweak(inout float3 p) { p.x += 1.; }", "tweak((float3)ctx.POSITION);"),
            ("a pointer", "void tweak(inout float3 p) { p.x += 1.; }", "tweak(*ctx.POSITION);"),
            ("a name that is a word elsewhere", "void define(inout float3 p) { p.x += 1.; }", "define(ctx.POSITION);"),
            ("a name with other letters", "void \u{e9}(inout float3 p) { p.x += 1.; }", "\u{e9}(ctx.POSITION);"),
            ("a name over two lines", "void tweak(inout float3 p) { p.x += 1.; }", "twe\\\nak(ctx.POSITION);"),
            ("an element", "void tweak(inout float2 p) { p.x += 1.; }", "tweak(ctx.duv_dx[0]);"),
            ("a generic function", "void tweak<T>(inout T value) {}\nstruct Close {};", "tweak(ctx);"),
            ("explicit type arguments", "void tweak<T>(inout T value) {}\nstruct Close {};", "tweak<float3>(ctx.POSITION);"),
            ("a generic parameter type", pair, "Pair<float, float> a = {}; second(a, ctx.POSITION);"),
            ("a generic argument", pair, "second(Pair<float, float>(1., 2.), ctx.POSITION);"),
            ("a default value", "void third(float a, bool b = 1 < 2, inout float3 p = {}) { p.x += a; }", "third(1., true, ctx.POSITION);"),
            ("a function with a generic result", "Optional<float> tweak(inout ShadingContext c) { c.POSITION.x += 1.; return none; }\nstruct Close {};", "tweak(ctx);"),
            ("a method", "struct Mover { void tweak(inout float3 p) { p.x += 1.; } };", "Mover m = {}; m.tweak(ctx.POSITION);"),
            ("a constructor", "struct Maker { __init(inout float3 p) { p.x += 1.; } };", "Maker m = Maker(ctx.POSITION);"),
            ("an overload", "float tweak(float p) { return p; }\nvoid tweak(inout float3 p) { p.x += 1.; }", "tweak(ctx.POSITION);"),
            ("Slang's function of the same name", "struct Wave { float sincos(float x) { return x; } };", "float s; sincos(1., s, ctx.POSITION.x);"),
            ("Slang's function of the same name as a function", "float modf(float x) { return x; }", "modf(1., ctx.POSITION.x);"),
            ("a method that may be Slang's", "struct Wave { float at(float3 p) { return p.x; } };", "Wave w = {}; w.at(ctx.POSITION);"),
            ("another variable of its name", "", "{ ShadingContext a, ctx; before += h(ctx, inputs); }"),
            ("another variable of its name in a loop", "", "for (ShadingContext a, ctx; before < 1.;) before += h(ctx, inputs);"),
            ("an increment", "", "++ctx.POSITION.x;"),
            ("an increment of parentheses", "", "++(ctx.POSITION.x);"),
            ("a decrement of nested parentheses", "", "--((ctx.POSITION).x);"),
            ("an increment after parentheses", "", "(ctx.POSITION.x)++;"),
            ("an assignment to parentheses", "", "((ctx).POSITION).x = 1.;"),
            ("a function named as one of Slang's", "float sin(inout float3 p) { p.x += 1.; return p.x; }", "sin(ctx.POSITION);"),
            ("an extension", "extension ShadingContext { [mutating] void tweak() { this.POSITION.x += 1.; } }\nstruct Close {};", "ctx.tweak();"),
            ("a method nobody knows", "", "ctx.tweak();"),
            ("a macro", "#define TWEAK(c) c.POSITION.x += 1.", "TWEAK(ctx);"),
            ("a macro that renames", "#define change swap_in\nvoid swap_in(inout float3 p) { p.x += 1.; }", "change(ctx.POSITION);"),
            ("a macro that selects a member", "#define CHANNEL .x", "ctx.POSITION CHANNEL = 1.;"),
            ("a macro that is nothing", "#define NOTHING", "ctx.POSITION NOTHING .x = 1.;"),
            ("a macro that assigns", "#define SET = 1.", "ctx.POSITION.x SET;"),
            ("a word that may be a macro of the compiler", "", "ctx.POSITION SOMETHING;"),
            ("an included file", "#include \"mine.slang\"", "tweak(ctx);"),
            ("a library function", "import std.normal_filter;", "face_tangent(ctx.front_facing, ctx.TANGENT, ctx.tangent_sign);"),
            ("a Slang function", "", "float s; sincos(1., s, ctx.POSITION.x);"),
            ("a function nobody knows", "", "tweak(ctx.POSITION);"),
            ("its address", "", "let p = &ctx.POSITION; *p = float3(0.);"),
            ("its address in a call", "", "float before2 = max(1., 2.); __atomic_add(&ctx.POSITION.x, 1.);"),
        ] {
            assert!(!shared(extra, statement), "written through {what}");
        }
    }

    /// What such a module holds is not looked at: its functions can write, and can have the names of ours.
    #[test]
    fn nothing_is_shared_with_a_module_of_the_user() {
        for import in ["import mine;", "import \"mine.slang\";", "import lib.mine;", "__exported import mine;", "import std.mine;", "import mine"] {
            assert!(!shared(import, "tweak(ctx.POSITION);"), "{import}");
            assert!(!shared(import, ""), "{import}");
        }
        assert!(shared("import std.normal_filter;\nimport blender.vector;", ""));
    }

    #[test]
    fn a_reader_receives_the_context() {
        assert!(shared("float f(float3 p) { return p.x; }", "before += f(ctx.POSITION) + f((ctx.POSITION));"));
        assert!(shared("float f<T>(T p) { return 1.; }\nstruct Close {};", "before += f<float3>(ctx.POSITION);"));
        assert!(shared("struct Noise { float at(float3 p) { return p.x; } };", "Noise n = {}; before += n.at(ctx.POSITION * 1.);"));
        assert!(shared("", "before += float(ctx.front_facing && ctx.POSITION.x > ctx.POSITION.y) + float(ctx.object_id & 3u);"));
        assert!(shared("void tweak(inout float3 p) { p.x += 1.; }", "float3 p = ctx.POSITION; tweak(p); before += p.x;"));
        assert!(shared("void tweak(inout float3 p) { p.x += 1.; }", "tweak(ctx.POSITION + 1.);"), "a new value");
        // Not a number, so it may hold the context; the copy itself is what is written.
        assert!(!shared("", "ShadingContext moved = ctx; tweak(moved);"));
    }

    /// The list can only be right if no name on it is also a function that writes.
    #[test]
    fn no_reader_has_the_name_of_a_function_that_writes() {
        let library = library_functions();
        for name in ["sample", "read_attribute", "unlit", "bump", "blend"] {
            assert!(library.defined.contains(name) && !library.writing.contains(name), "{name}");
        }
        for name in ["face_tangent", "write_aov"] {
            assert!(library.writing.contains(name), "{name}");
        }
        assert!(!library.writing.contains(""), "an operator of ours writes its operand");
        assert!(SLANG_READERS.iter().all(|name| !SLANG_WRITERS.contains(name)));
        assert_eq!(vork_slang::VERSION, "2026.21", "run scripts/slang-writing-functions.py for the new Slang");
    }

    #[test]
    fn writing_a_local_does_not_stop_sharing() {
        let src = material(
            "import std.normal_filter;\n#define STEPS 4u\n#define STD_ATTRIBUTE_color\n\
             float h(ShadingContext ctx, Inputs inputs) { float s; float c; sincos(ctx.POSITION.x * 2., s, c); return s; }",
            "float3 t = ctx.TANGENT; float w = 1.; face_tangent(!ctx.front_facing, t, w);\n\
             return unlit(float3(h(ctx, inputs), h(ctx, inputs), w));",
        );
        assert_eq!(computed(&memoize_surface_helpers(&src, "t").unwrap()), ["h"]);
    }
}
