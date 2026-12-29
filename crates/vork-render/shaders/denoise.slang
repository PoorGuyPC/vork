// Shared OIDN workspace: three tightly packed RGB float planes.
import vork_constants;
struct Params { uint count; uint samples; uint guide_alpha; uint width; uint spectral; uint channel; float input_scale; uint grid; uint halo; };
[[vk::binding(0,0)]] ConstantBuffer<Params> params : register(b0);
[[vk::binding(1,0)]] RWStructuredBuffer<float4> accumulation : register(u1);
[[vk::binding(2,0)]] StructuredBuffer<float4> guides : register(t2);
[[vk::binding(3,0)]] RWByteAddressBuffer shared : register(u3);
[[vk::binding(4,0)]] RWStructuredBuffer<float4> output : register(u4);

[[vk::binding(5,0)]] RWStructuredBuffer<uint> bounds : register(u5);

float3 spectral_color(float3 rgb,bool inverse) {
    if(inverse) return float3(
        dot(rgb,float3(DENOISE_FROM_XYZ_00,DENOISE_FROM_XYZ_01,DENOISE_FROM_XYZ_02)),
        dot(rgb,float3(DENOISE_FROM_XYZ_10,DENOISE_FROM_XYZ_11,DENOISE_FROM_XYZ_12)),
        dot(rgb,float3(DENOISE_FROM_XYZ_20,DENOISE_FROM_XYZ_21,DENOISE_FROM_XYZ_22)));
    return float3(
        dot(rgb,float3(DENOISE_TO_XYZ_00,DENOISE_TO_XYZ_01,DENOISE_TO_XYZ_02)),
        dot(rgb,float3(DENOISE_TO_XYZ_10,DENOISE_TO_XYZ_11,DENOISE_TO_XYZ_12)),
        dot(rgb,float3(DENOISE_TO_XYZ_20,DENOISE_TO_XYZ_21,DENOISE_TO_XYZ_22)));
}

[shader("compute")]
[numthreads(DENOISE_GROUP,1,1)]
void pack(uint3 id : SV_DispatchThreadID) {
    if(id.x>=params.width) return;
    uint i=id.y*params.width+id.x; if(i>=params.count) return;
    // Unpack consumes filtered RGB exactly where the surface guide is positive.
    // Four maxima encode an exclusive bounding box; zero is the empty sentinel.
    if ((id.x % DENOISE_GROUP) == 0u && params.channel == 0u) {
        uint end = min(id.x + DENOISE_GROUP, params.width);
        for (uint x = id.x; x < end; ++x) {
            if (guides[2*(id.y*params.width+x)].a > 0.) {
                InterlockedMax(bounds[0], params.width-id.x);
                InterlockedMax(bounds[1], params.count/params.width-id.y);
                InterlockedMax(bounds[2], end);
                InterlockedMax(bounds[3], id.y+1u);
                break;
            }
        }
    }
    float4 p=accumulation[i]/float(params.samples);
    // The denoiser takes associated colour, as Cycles gives OIDN: radiance with
    // no coverage is denoised like any other, and coverage is not filtered.
    float3 color=p.rgb;
    float coverage=params.guide_alpha!=0 ? guides[2*i].a : float(params.samples);
    float3 albedo=coverage>0. ? guides[2*i].rgb/coverage : float3(0.);
    if(params.spectral!=0u) {
        color=float3(spectral_color(color,false)[params.channel]);
        albedo=float3(spectral_color(albedo,false)[params.channel]);
    }
    shared.Store3(i*12,asuint(color*params.input_scale));
    shared.Store3((params.count+i)*12,asuint(albedo));
    // Accumulate unit normals, then retain the anti-aliased average length.
    if(params.channel==0u) {
        float3 n=coverage>0. ? guides[2*i+1].rgb/coverage : float3(0.);
        shared.Store3((2*params.count+i)*12,asuint(n));
    }
}

[shader("compute")]
[numthreads(DENOISE_GROUP,1,1)]
void unpack(uint3 id : SV_DispatchThreadID) {
    if(id.x>=params.width) return;
    uint i=id.y*params.width+id.x; if(i>=params.count) return;
    float4 p=accumulation[i]/float(params.samples);
    float3 filtered=asfloat(shared.Load3(i*12));
    if(params.spectral!=0u) {
        output[i][params.channel]=(filtered.r+filtered.g+filtered.b)/(3.*params.input_scale);
        if(params.channel<2u) return;
        if(guides[2*i].a>0.) p.rgb=spectral_color(output[i].rgb,true);
    } else if(guides[2*i].a>0.) p.rgb=filtered/params.input_scale;
    output[i]=p;
    accumulation[i]=p*float(params.samples);
}

// Measure the packed, pre-exposed plane before ownership passes to OIDN.
// One group per cell, with the same proportional subdivision as CPU metering.
groupshared float light[DENOISE_GROUP];
[shader("compute")]
[numthreads(DENOISE_GROUP,1,1)]
void meter(uint3 cell : SV_GroupID, uint lane : SV_GroupIndex) {
    if (bounds[2] == 0u) return;
    uint2 size = uint2(params.width, params.count / params.width);
    // Anchor pooling at the full-image origin and round moving silhouettes
    // outward so they can reuse committed filters.
    uint2 lo = size - uint2(bounds[0],bounds[1]);
    lo = (max(lo,params.halo) - params.halo) / params.grid * params.grid;
    uint2 hi = uint2(bounds[2],bounds[3]) + params.halo;
    hi = min(size, (hi + params.grid - 1u) / params.grid * params.grid);
    if (cell.x == 0 && cell.y == 0 && lane == 0) {
        bounds[4]=lo.x; bounds[5]=lo.y; bounds[6]=hi.x; bounds[7]=hi.y;
    }
    uint2 extent = hi - lo;
    uint2 cells = (extent + 15u) / 16u;
    if (any(cell.xy >= cells)) return;
    uint2 begin = cell.xy * extent / cells;
    uint2 span = (cell.xy + 1u) * extent / cells - begin;
    uint area = span.x * span.y;
    float sum = 0.;
    // Cells span at most 16 by 16 pixels. Count rounds with a unit
    // increment so the loop bound is explicit even for a partial group.
    uint rounds = (area + DENOISE_GROUP - 1u) / DENOISE_GROUP;
    for (uint roundIndex=0; roundIndex<rounds; ++roundIndex) {
        uint j = roundIndex * DENOISE_GROUP + lane;
        if (j >= area) break;
        uint2 p = lo + begin + uint2(j % span.x, j / span.x);
        float3 rgb = asfloat(shared.Load3((p.y * params.width + p.x)*12));
        sum += dot(max(rgb,0.),float3(.212671,.715160,.072169));
    }
    light[lane] = sum;
    [ForceUnroll] for (uint step=DENOISE_GROUP/2; step>0; step/=2) {
        GroupMemoryBarrierWithGroupSync();
        if (lane < step) light[lane] += light[lane+step];
    }
    if (lane == 0) bounds[8 + cell.y*cells.x + cell.x] = asuint(light[0]/float(area));
}
