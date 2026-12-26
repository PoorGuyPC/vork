using namespace metal::raytracing;
[[host_name("vork_triangle_coverage")]]
#ifdef VORK_FILTERED_CURVES
[[intersection(triangle,instancing,triangle_data,world_space_data,curve_data)]]
#else
[[intersection(triangle,instancing,triangle_data,world_space_data)]]
#endif
bool triangle_coverage(uint instance [[instance_id]],uint object [[user_instance_id]],uint primitive [[primitive_id]],
    float2 uv [[barycentric_coord]],float3 direction [[world_space_direction]],float4x3 inverse [[world_to_object_transform]],
    ray_data VorkCoveragePayload& payload [[payload]]) {
    return evaluate_candidate(instance,object,primitive,uv,direction,inverse,float3(0),payload);
}
#ifdef VORK_FILTERED_CURVES
[[host_name("vork_curve_coverage")]]
[[intersection(curve,instancing,triangle_data,world_space_data,curve_data)]]
bool curve_coverage(uint instance [[instance_id]],uint object [[user_instance_id]],uint primitive [[primitive_id]],
    float u [[curve_parameter]],float distance [[distance]],float3 origin [[world_space_origin]],
    float3 direction [[world_space_direction]],float4x3 inverse [[world_to_object_transform]],
    ray_data VorkCoveragePayload& payload [[payload]]) {
    return evaluate_candidate(instance,object,primitive,float2(-2.0f,u),direction,inverse,origin+distance*direction,payload);
}
#endif
#ifdef VORK_FILTERED_POINTS
struct BoundsResult {
    bool accept [[accept_intersection]];
    float distance [[distance]];
};
[[host_name("vork_bounds_coverage")]]
#ifdef VORK_FILTERED_CURVES
[[intersection(bounding_box,instancing,triangle_data,world_space_data,curve_data)]]
#else
[[intersection(bounding_box,instancing,triangle_data,world_space_data)]]
#endif
BoundsResult bounds_coverage(uint instance [[instance_id]],uint object [[user_instance_id]],uint primitive [[primitive_id]],
    float3 origin [[world_space_origin]],float3 direction [[world_space_direction]],float4x3 inverse [[world_to_object_transform]],
    float3 localOrigin [[origin]],float3 localDirection [[direction]],float minimum [[min_distance]],float maximum [[max_distance]],
    ray_data VorkCoveragePayload& payload [[payload]]) {
    BoundsResult hit;
    hit.accept=evaluate_candidate(instance,object,primitive,float2(-1.0f,0),direction,inverse,origin,payload,
        &hit.distance,localOrigin,localDirection,float2(minimum,maximum));
    return hit;
}
#endif
