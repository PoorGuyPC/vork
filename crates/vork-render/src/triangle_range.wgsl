// For |coordinate| <= L, edge components are <= 2L and cross components
// <= 8L². The squared normal is <= 192L⁴, or 0.75 × 2^128 at L = 2^30.
const LIMIT = 1073741824.0;
@group(0) @binding(0) var<storage,read> ids: array<u32>;
@group(0) @binding(1) var<storage,read> objects: array<GpuObject>;
@group(0) @binding(2) var<storage,read> records: array<f32>;
@group(0) @binding(3) var<storage,read_write> failure: atomic<u32>;

fn supported(id: u32) -> bool {
    let base = objects[id].reserved + 6u;
    let lo = vec3(records[base], records[base+1u], records[base+2u]);
    let hi = vec3(records[base+3u], records[base+4u], records[base+5u]);
    if !all(abs(lo) <= vec3f(LIMIT)) || !all(abs(hi) <= vec3f(LIMIT)) { return false; }
    let extent = vec4f(max(abs(lo), abs(hi)), 1.0);
    let m = objects[id].model;
    return dot(abs(m[0]), extent) <= LIMIT && dot(abs(m[1]), extent) <= LIMIT
        && dot(abs(m[2]), extent) <= LIMIT;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) grid: vec3u) {
    let i = gid.x + gid.y * grid.x * 64u;
    if i >= arrayLength(&ids) { return; }
    let id = ids[i];
    if !supported(id) { atomicMax(&failure, i + 1u); }
}
