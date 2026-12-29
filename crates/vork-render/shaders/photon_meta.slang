import vork_constants;

public uint photon_order_float(float v) {
    uint u=asuint(v);
    return (u&0x80000000u)!=0u ? ~u : (u|0x80000000u);
}
public float photon_unorder_float(uint u) {
    return asfloat((u&0x80000000u)!=0u ? (u&0x7fffffffu) : ~u);
}
public void photon_meta_reset(RWStructuredBuffer<uint> buf,uint meta,uint header_words,uint id,uint dispatch_width) {
    let trips=id<header_words ? 1u+(header_words-1u-id)/dispatch_width : 0u;
    for(uint step=0u;step<trips;++step) {
        let w=id+step*dispatch_width;
        buf[meta+w]=(w>=1u && w<4u) ? 0xffffffffu : 0u;
    }
}
public void photon_meta_bounds(RWStructuredBuffer<uint> buf,uint meta,out float3 aabb_min,out float3 aabb_max) {
    aabb_min=float3(
        photon_unorder_float(buf[meta+1u]),
        photon_unorder_float(buf[meta+2u]),
        photon_unorder_float(buf[meta+3u]));
    aabb_max=float3(
        photon_unorder_float(buf[meta+4u]),
        photon_unorder_float(buf[meta+5u]),
        photon_unorder_float(buf[meta+6u]));
}
// Accumulates retained photon bounds across one invocation's strided loop, then
// merges them into the shared metadata header using only atomic updates reduced
// across active lanes in the wave.
public struct PhotonMetaAccumulator {
    public uint3 min_o;
    public uint3 max_o;

    public static PhotonMetaAccumulator empty() {
        return { uint3(0xffffffffu,0xffffffffu,0xffffffffu), uint3(0u,0u,0u) };
    }

    [mutating]
    public void record(float3 position) {
        let o=uint3(photon_order_float(position.x),photon_order_float(position.y),photon_order_float(position.z));
        min_o=min(min_o,o);
        max_o=max(max_o,o);
    }

    public void flush(RWStructuredBuffer<uint> buf,uint meta) {
        // No finite position has order zero.
        if(max_o.x==0u) return;
        let w_min=uint3(WaveActiveMin(min_o.x),WaveActiveMin(min_o.y),WaveActiveMin(min_o.z));
        let w_max=uint3(WaveActiveMax(max_o.x),WaveActiveMax(max_o.y),WaveActiveMax(max_o.z));
        if(WaveIsFirstLane()) {
            uint prev;
            InterlockedOr(buf[meta],1u,prev);
            InterlockedMin(buf[meta+1u],w_min.x,prev);
            InterlockedMin(buf[meta+2u],w_min.y,prev);
            InterlockedMin(buf[meta+3u],w_min.z,prev);
            InterlockedMax(buf[meta+4u],w_max.x,prev);
            InterlockedMax(buf[meta+5u],w_max.y,prev);
            InterlockedMax(buf[meta+6u],w_max.z,prev);
        }
    }
}
