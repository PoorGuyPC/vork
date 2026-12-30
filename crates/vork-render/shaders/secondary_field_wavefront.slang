import hit_eval_wavefront;
import secondary_field_candidates;
import secondary_field_query;
import field_queue;
import dielectric_scene;
import loop_bound;
import vork_constants;
import hit_geometry;
import surface;

// A request reserves its final list node before the worker runs. The last
// bin counts overlaps. Its IDs alias sorted IDs until scatter, and the
// unoccupied closure planes hold the interval and the miss contribution.
bool secondary_field_overlap<G:IHitGeometry>(G g,uint2 fields,RayDesc desc,DielectricHit triangle,uint mask,bool gi) {
#ifndef VORK_NO_IMPLICIT
    let ray=FieldRequest(desc.Origin,desc.TMin,desc.Direction,
        triangle.t<0. ? desc.TMax : triangle.t,mask,~0u);
    return overlaps_secondary_field(g,fields,gi,ray);
#else
    return false;
#endif
}
uint queue_secondary_field(RayDesc desc,DielectricHit triangle,float2 footprint,float4 miss,uint original) {
    uint slot;
    InterlockedAdd(hit_eval_bins[0],1u,slot);
    if(slot>=hit_eval_config.y) { loop_report(REG_LOOP_SITE_MERGE_FIELD); return ~0u; }
    uint pos;
    InterlockedAdd(hit_eval_bins[hit_wf_bin_count_at(hit_eval_config.z-1u)],1u,pos);
    hit_eval_bins[hit_wf_sorted_at(pos)]=slot;
    hit_eval_requests[4u*slot]=asfloat(uint4(triangle.instance,triangle.primitive,triangle.object,original==~0u ? slot : original));
    hit_eval_requests[4u*slot+1u]=float4(triangle.barycentrics,footprint);
    hit_eval_requests[4u*slot+2u]=float4(desc.Direction,triangle.t);
    hit_eval_requests[4u*slot+3u]=float4(desc.Origin,desc.TMax);
    hit_eval_transfer[slot]=miss;
    return slot;
}

uint secondary_field_slot(uint lane) {
    let bin=hit_eval_config.z-1u;
    // Prefix leaves immutable offsets. Clear only the transient count.
    if(lane==0u) hit_eval_bins[hit_wf_bin_count_at(bin)]=0u;
    if(lane>=hit_eval_bins[0]-hit_eval_bins[hit_wf_bin_offset_at(bin)]) return ~0u;
    let slot=hit_eval_bins[hit_wf_sorted_at(lane)];
    return slot;
}

DielectricHit secondary_field_result<C:IProgram,G:IHitGeometry>(G g,uint2 fields,uint slot,uint mask,bool gi,
    out uint original,out float2 footprint,out float3 direction,out float3 point) {
    let ids=asuint(hit_eval_requests[4u*slot]);
    let bary=hit_eval_requests[4u*slot+1u];
    let ray=hit_eval_requests[4u*slot+2u];
    let origin=hit_eval_requests[4u*slot+3u];
    DielectricHit triangle={};
    triangle.instance=ids.x;triangle.primitive=ids.y;triangle.object=ids.z;
    triangle.t=ray.w;triangle.barycentrics=bary.xy;
    let query=FieldRequest(origin.xyz,0.,ray.xyz,triangle.t<0. ? origin.w : triangle.t,mask,~0u);
    let closest=resolve_field_hit<C,G>(g,fields,query,gi,triangle,hit_eval_transfer,hit_eval_config.y,slot);
    original=ids.w;
    footprint=bary.zw;
    direction=ray.xyz;
    point=origin.xyz+ray.xyz*closest.t;
    return closest;
}

void secondary_field_skip(uint slot) {
    hit_eval_requests[4u*slot]=asfloat(uint4(0u,0u,0u,HIT_REQ_FLAG_MISS));
    uint unused;
    InterlockedAdd(hit_eval_bins[hit_wf_bin_count_at(0u)],1u,unused);
}
