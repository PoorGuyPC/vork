struct FieldRequest {
    float3 origin;
    float lower;
    float3 direction;
    float upper;
    uint mask;
    uint only_object;
};
import implicit_bounds;
bool field_overlaps(FieldRequest ray,float3x4 inverse) {
    let p=mul(inverse,float4(ray.origin,1.));
    let d=mul(inverse,float4(ray.direction,0.));
    // Preserve invalid-input reporting by the grid routine.
    if(!all(isfinite(p)) || !all(isfinite(d)) || all(d==0.) ||
       !isfinite(ray.lower) || !isfinite(ray.upper)) return true;
    float first,last;
    float3 entry,exit_normal;
    if(!implicit_bounds(p,d,first,last,entry,exit_normal)) return false;
    return max(ray.lower,first)<=min(ray.upper,last);
}
