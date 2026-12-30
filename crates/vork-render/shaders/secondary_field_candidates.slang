import frame;
import hit_geometry;
import catcher;
import implicit_scene;
import field_crossings;
import field_queue;
import loop_bound;
import vork_constants;

bool field_eligible<G:IHitGeometry>(G g,uint2 fields,uint i,FieldRequest ray,bool gi_occluders) {
    let at=fields.x+3u*i;
    let object=g.word(at+1u);
    return (ray.only_object==~0u || ray.only_object==object) && catcher_keeps(object)
        && (objects[object].metadata.y&ray.mask)!=0u && !collapsed_endpoint(objects[object].model)
        && (!gi_occluders || field_gi_occluder(g,g.word(at+2u)));
}
bool overlaps_secondary_field<G:IHitGeometry>(G g,uint2 fields,bool gi_occluders,FieldRequest ray) {
    for(uint i=0u;i<fields.y;i++) {
        if(!field_eligible(g,fields,i,ray,gi_occluders)) continue;
        let object=g.word(fields.x+3u*i+1u);
        if(field_overlaps(ray,(float3x4)object_normal(object))) return true;
    }
    return false;
}
FieldHit unpack_field_hit(CrossingReply reply) {
    return FieldHit(reply.found(),reply.key().t,asfloat(reply.point.xyz),
        asfloat(reply.geometric.xyz),asfloat(reply.shading.xyz));
}
// Resolve before coverage. A rejected candidate leaves the triangle intact.
// Iterate again even on a position-error tie: different objects can carry
// different error bounds.
bool field_candidate_wins(CrossingReply reply,FieldRequest ray,uint triangle,float triangle_t) {
    return reply.found() && (triangle_t<0. || field_precedes_triangle(
        reply.geometric.w,reply.key().t,triangle,triangle_t,ray.origin,ray.direction));
}
