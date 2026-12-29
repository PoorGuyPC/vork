// Material records and texture taps (group 1). The record layout is generated.
import vork_constants;

import material_layout;
import std_opacity;

import variant;
__exported import material_bindings;
// Only authored programs have a coverage slot before their parameter words.
bool material_has_coverage_program(MaterialRecord record) {
    return material_words[record.tag.w-2u]!=~0u;
}
bool material_has_interior_medium(uint material) {
    return material!=~0u && (material_records[material].tag.z&REG_FLAG_INTERIOR_MEDIUM)!=0u;
}
// Addresses refer to length-prefixed scene-sized bitsets in the immutable word table.
export bool links_intersection_words(uint a, uint b) {
    if(a==0u || b==0u) return false;
    let count=min(material_words[a],material_words[b]);
    for(uint i=0u;i<count;i++) if((material_words[a+1u+i]&material_words[b+1u+i])!=0u) return true;
    return false;
}


#ifdef VORK_METAL
Texture2D material_texture(uint i) {return material_textures.handles[i];}
SamplerState material_sampler(uint i) {return material_samplers.handles[i];}
#else
Texture2D material_texture(uint i) {return material_textures[NonUniformResourceIndex(i)];}
SamplerState material_sampler(uint i) {return material_samplers[NonUniformResourceIndex(i)];}
#endif
// Private invocation state: path kernels set their camera sampling density;
// raster kernels retain one-pixel texture gradients. Geometry/program
// differentials stay unscaled for tangent frames and finite-difference callbacks.
static float material_texture_scale=1.;
void set_material_texture_sample_count(uint count) {material_texture_scale=rsqrt(max(float(count),1.));}
// How an evaluation reads opacity. It travels with the evaluation's coordinates (Coordinates.opacity_use, and from there
// MaterialUv.opacity_use), so every lobe, the lit stage and the callables of a surface follow the first one. Zero, which
// coordinates start with, is right for rays.
// A cut-out is decided at a point, and a ray keeps the alpha it was accepted
// with: thresholding a mip's average, or accepting a point and then weighting
// it by the average, loses coverage with distance.
static const uint MATERIAL_AT_POINT=0u;
// Raster coverage samples of a blended layer: the average is their probability.
static const uint MATERIAL_AVERAGE=1u;
// The one shading evaluation of an opaque raster layer, whose coverage is already known.
static const uint MATERIAL_COVERED=2u;
// Both readers of a rule ask here. The path tracer has rays alone: the compiler drops the other rules from its shaders.
uint opacity_rule(uint opacity_use) {
#if defined(VORK_QUEUED_PATH) || defined(VORK_PATH_MATERIAL_CALLABLE)
    return MATERIAL_AT_POINT;
#else
    return opacity_use;
#endif
}
// How a material covers, from its record's coverage word (materials.rs, Coverage).
struct MaterialCoverage {
    float word;
    // It has opacity at all.
    bool partial() {return word>0.;}
    // Fractional opacity composes in layers instead of deciding each sample.
    bool blends() {return word==REG_COVERAGE_BLEND;}
    // A cut-out whose distant texels hold the share they cover; the word is then the square of its picture's texel count.
    bool shares() {return word>=REG_COVERAGE_SHARES;}
    // The opacity that a sample reads is a probability.
    bool hashed() {return word==REG_COVERAGE_HASHED || shares();}
};
MaterialCoverage material_coverage(uint r) {return MaterialCoverage(material_records[r].extra.y);}
MaterialCoverage material_coverage(MaterialRecord record) {return MaterialCoverage(record.extra.y);}
// The texture scale for a program's stages. A program computes colour and opacity together, so one whose opacity reads
// an image is evaluated at the point as a whole. A negative scale tells it, across a callable too, that it draws a
// blended layer; gradients mean the same with either sign. surface_at and apply_lit_stage set it around a program;
// a pass that calls programs by other means sets it itself.
float program_texture_scale(uint r,uint opacity_use) {
    let rule=opacity_rule(opacity_use);
    if(rule==MATERIAL_AVERAGE) return -abs(material_texture_scale);
    return rule==MATERIAL_AT_POINT && (material_records[r].tag.z&REG_FLAG_IMAGE_OPACITY)!=0u ? 0. : material_texture_scale;
}
Texture2D material_layer(uint2 word) {return material_texture(word.x&~(REG_MATERIAL_TEXTURE_LUMA|REG_MATERIAL_TEXTURE_LUMA_ALPHA));}
float4 material_texel(uint2 word,float4 value) {
    if ((word.x&REG_MATERIAL_TEXTURE_LUMA)!=0u) return float4(value.rrr,1.);
    if ((word.x&REG_MATERIAL_TEXTURE_LUMA_ALPHA)!=0u) return float4(value.rrr,value.g);
    return value;
}
float4 material_image(uint2 word,float2 uv,float2 dx,float2 dy) {
    return material_texel(word,material_layer(word).SampleGrad(material_sampler(word.y),uv,
        dx*material_texture_scale,dy*material_texture_scale));
}
// The axes along which `uv` is past a clamped edge.
bool2 material_past_edge(uint flags,float2 uv) {
    return select(abs(uv-.5)>.5,flags&uint2(REG_FLAG_CLAMP_U,REG_FLAG_CLAMP_V),uint2(0u))!=uint2(0u);
}
// Opacity there. Only a picture's outermost texels go on past an edge, not the wide area that the edge of a small copy
// holds. So the footprint, `spread` wide, counts along the other axis alone, using only the full-resolution edge.
static const uint MATERIAL_EDGE_STEPS=16u;
float4 material_image_past_edge(uint2 word,float2 uv,float2 spread,bool2 past) {
    spread=select(past,float2(0.),spread);
    uint width,height;material_layer(word).GetDimensions(width,height);
    let extent=max(spread.x*float(width),spread.y*float(height));
    let steps=uint(clamp(ceil(extent),1.,float(MATERIAL_EDGE_STEPS)));
    let count=float(steps);
    var sum=float4(0.);
    [loop] for(uint i=0u;i<min(steps,MATERIAL_EDGE_STEPS);i++) {
        // Stratify adjacent texel pairs across wide footprints. Uniform strides
        // can otherwise sample the same phase of a repeating pattern every time.
        var offset=(float(i)+.5)/count-.5;
        if(extent>count) {
            let pair=i>>1u;
            let phase=(float(reversebits(pair)>>29u)+.5)/8.;
            let start=float(pair)*extent/8.+phase*(extent/8.-2.);
            offset=(start+float(i&1u)+.5)/extent-.5;
        }
        sum+=material_texel(word,material_layer(word).SampleLevel(material_sampler(word.y),uv+spread*offset,0.));
    }
    return sum/count;
}
// Native Image handles address a full-width texture/sampler descriptor. The images that a program's
// opacity depends on name their clamped sides, and are read sharp past them for a blended layer.
float4 material_image(uint address,float2 uv,float2 dx,float2 dy) {
    let flags=material_words[address+1u];
    let word=uint2(material_words[address],flags&~((REG_FLAG_CLAMP_U|REG_FLAG_CLAMP_V)<<REG_MATERIAL_IMAGE_CLAMP_SHIFT));
    // Only raster blends send a negative scale across the program boundary.
#if !defined(VORK_QUEUED_PATH) && !defined(VORK_PATH_MATERIAL_CALLABLE)
    if(material_texture_scale<0.) {
        let past=material_past_edge(flags>>REG_MATERIAL_IMAGE_CLAMP_SHIFT,uv);
        if(any(past)) {return material_image_past_edge(word,uv,sqrt(dx*dx+dy*dy)*-material_texture_scale,past);}
    }
#endif
    return material_image(word,uv,dx,dy);
}
// Texture coordinates and their screen derivatives, taken in uniform control flow so
// taps can sample conditionally with explicit gradients.
struct MaterialUv { float2 TEXCOORD_0; float2 TEXCOORD_1; float2 dx0; float2 dy0; float2 dx1; float2 dy1; float3 filter; uint opacity_use; };
// Named geometry attributes (stream.slang); each module sees only its own defines.
#ifndef VORK_ATTRIBUTES
#define VORK_ATTRIBUTES 0
#endif
static uint attribute_instance_row=0u;
#if VORK_ATTRIBUTES > 0
// The fragment's named attribute values (material_uv fills them); taps flagged
// REG_MATERIAL_ATTRIBUTE_FLAG read one.
static float4 material_attributes[VORK_ATTRIBUTES];
static float4 material_attribute_dx[VORK_ATTRIBUTES];
static float4 material_attribute_dy[VORK_ATTRIBUTES];
#endif
#ifdef VORK_HIT_ATTRIBUTE_TABLE
#ifdef VORK_METAL
import hit_geometry;
#define ATTRIBUTE_STREAM(index) staged_hit_buffers.buffers[index]
#elif defined(VORK_PACKED_SECONDARY_HITS) || defined(VORK_CAMERA_ATTRIBUTE_TABLE)
import hit_geometry;
#define ATTRIBUTE_STREAM(index) staged_hit_buffers[NonUniformResourceIndex(index)]
#else
[[vk::binding(0,3)]] StructuredBuffer<uint> attribute_streams[REG_RAY_HIT_BUFFERS];
#define ATTRIBUTE_STREAM(index) attribute_streams[NonUniformResourceIndex(index)]
#endif
static uint attribute_buffer, attribute_count;
static uint3 attribute_corner;
static float3 attribute_weights;
static float4 attribute_db;
static bool attribute_surface_gradient;
float4 read_attribute_corner(StructuredBuffer<uint> stream,uint word) {
    return asfloat(uint4(stream[word],stream[word+1u],stream[word+2u],stream[word+3u]));
}
#endif

// Three masks followed by up to 32 four-word values, as in install.rs.
uint material_instance_block(uint slot) {
    return attribute_instance_row+(slot/32u)*(3u+32u*4u);
}

bool material_instance_present(uint slot) {
    if (attribute_instance_row==0u) return false;
    return (material_words[material_instance_block(slot)]&(1u<<(slot%32u)))!=0u;
}

uint4 material_instance_words(uint slot) {
    if (attribute_instance_row == 0u) return uint4(0u);
    let at=material_instance_block(slot)+3u+(slot%32u)*4u;
    return uint4(material_words[at],material_words[at+1u],material_words[at+2u],material_words[at+3u]);
}

float4 material_instance_value(uint slot) {
    let raw=material_instance_words(slot);
    if ((material_words[material_instance_block(slot)+1u]&(1u<<(slot%32u)))!=0u) return float4(asint(raw));
    if ((material_words[material_instance_block(slot)+2u]&(1u<<(slot%32u)))!=0u) return float4(raw);
    return asfloat(raw);
}

struct MaterialAttributeSample {
    float4 value;
    float4 dx;
    float4 dy;
};

#ifdef VORK_HIT_ATTRIBUTE_TABLE
float4 material_attribute_difference(float4 a,float4 b,float4 c,float4 center,float2 db) {
    if(attribute_surface_gradient) return (b-a)*db.x+(c-a)*db.y;
    let n=attribute_weights+float3(-db.x-db.y,db);
    return select((a==b)&(a==c),float4(0.),a*n.x+b*n.y+c*n.z-center);
}
#endif

// Keep sample members independent so an inlined caller can discard those it does not use.
MaterialAttributeSample material_attribute_sample(uint slot) {
#ifdef VORK_HIT_ATTRIBUTE_TABLE
    if(material_instance_present(slot)) {
        return {material_instance_value(slot),float4(0.),float4(0.)};
    }
    if(slot>=attribute_count) return {};
    if ((attribute_buffer & 0x80000000u)!=0u) {
        let descriptor=ATTRIBUTE_STREAM(attribute_corner.y)[slot];
        if (descriptor==0xffffffffu) return {};
        let stream=ATTRIBUTE_STREAM(attribute_buffer&0x7fffffffu);
        let first=attribute_corner.x+(descriptor&0xffffffu);
        float4 value=float4(0.);
        [unroll] for(uint i=0u;i<4u;++i) if(i<(descriptor>>24u)) value[i]=asfloat(stream[first+i]);
        return {value,float4(0.),float4(0.)};
    }
    let stream=ATTRIBUTE_STREAM(attribute_buffer);
    let offsets=attribute_corner+slot*4u;
    let a=read_attribute_corner(stream,offsets.x);
    let b=read_attribute_corner(stream,offsets.y);
    let c=read_attribute_corner(stream,offsets.z);
    let w=attribute_weights;
    let center=a*w.x+b*w.y+c*w.z;
    return {center,material_attribute_difference(a,b,c,center,attribute_db.xy),
            material_attribute_difference(a,b,c,center,attribute_db.zw)};
#elif VORK_ATTRIBUTES > 0
    MaterialAttributeSample sample={};
    // Constant element accesses let the driver keep the fixed attribute ABI in
    // scalar registers instead of dynamically indexed per-thread arrays.
    [unroll] for(uint i=0u;i<VORK_ATTRIBUTES;i++) {
        if(slot==i) {
            sample={material_attributes[i],material_attribute_dx[i],material_attribute_dy[i]};
            break;
        }
    }
    let instance=material_instance_present(slot);
    sample.dx=instance ? float4(0.) : sample.dx;
    sample.dy=instance ? float4(0.) : sample.dy;
    return sample;
#else
    return {};
#endif
}

// Scalar lookup for OpenPBR sockets and displacement.
float4 material_attribute(uint slot,uint differential) {
    let sample=material_attribute_sample(slot);
    return differential==0u ? sample.value : (differential==1u ? sample.dx : sample.dy);
}
// One tap: its transformed coordinates and gradients, table word and whether its map
// turns the UV axes (then normal maps take derivative tangents), or a named attribute.
#if VORK_ATTRIBUTES > 0 || defined(VORK_HIT_ATTRIBUTE_TABLE)
struct Tap { float2 uv; float2 dx; float2 dy; float2 filter0; float2 filter1; uint2 word; bool basis; float4 attr_value; bool is_attribute; };
#else
struct Tap { float2 uv; float2 dx; float2 dy; float2 filter0; float2 filter1; uint2 word; bool basis; };
#endif
uint material_byte<V:IVariant>(uint r, uint input) {
    if (V.specialized && !input_textured<V>(input)) {return 0u;}
    return material_records[r].inputs[input/4u][input%4u];
}
Tap material_image_tap(uint w,uint flags,MaterialUv m) {
    let second=(flags&1u)!=0u;
    let t=float2x2(asfloat(material_words[w+2u]),asfloat(material_words[w+3u]),asfloat(material_words[w+4u]),asfloat(material_words[w+5u]));
    let offset=float2(asfloat(material_words[w+6u]),asfloat(material_words[w+7u]));
    let dx=mul(select(second,m.dx1,m.dx0),t);let dy=mul(select(second,m.dy1,m.dy0),t);
    return Tap(mul(select(second,m.TEXCOORD_1,m.TEXCOORD_0),t)+offset,dx,dy,
        sqrt(2.)*(dx*m.filter.x+dy*m.filter.y),sqrt(2.)*dy*m.filter.z,uint2(material_words[w],material_words[w+8u]),(flags&2u)!=0u
#if VORK_ATTRIBUTES > 0 || defined(VORK_HIT_ATTRIBUTE_TABLE)
        ,float4(0.),false
#endif
        );
}
float4 material_sample_one(Tap t) {
#if VORK_ATTRIBUTES > 0 || defined(VORK_HIT_ATTRIBUTE_TABLE)
    if (t.is_attribute) {return t.attr_value;}
#endif
    return material_image(t.word,t.uv,t.dx,t.dy);
}
// Four equal-weight points match the slot's sample-centre covariance. Each
// sub-tap keeps the original derivatives/LOD; their composite footprint adds
// the sample spread without treating the existing bilinear mip as a box.
bool material_filtered(Tap t) {return any(t.filter0!=float2(0.)) || any(t.filter1!=float2(0.));}
Tap material_filter_tap(Tap t,uint index) {
    t.uv+=select(index<2u,t.filter0,t.filter1)*select((index&1u)==0u,1.,-1.);
    return t;
}
float4 material_sample(Tap t) {
    let filtered=material_filtered(t);
    let count=filtered ? 4u : 1u;
    var sum=float4(0.);
    [loop] for(uint i=0u;i<count;i++) sum+=material_sample_one(filtered ? material_filter_tap(t,i) : t);
    return sum/float(count);
}
// The same for the average opacity of a layer. The spread of a slot's samples widens the footprint by its variance.
float4 material_sample_opacity(Tap t,uint flags) {
    let past=material_past_edge(flags,t.uv);
    if(!any(past)) {return material_sample(t);}
    let samples=6.*(t.filter0*t.filter0+t.filter1*t.filter1);
    return material_image_past_edge(t.word,t.uv,sqrt((t.dx*t.dx+t.dy*t.dy)*material_texture_scale*material_texture_scale+samples),past);
}
Tap material_tap<let opacity:bool=false>(uint r,uint tap,MaterialUv m) {
    let w=material_records[r].tag.y+(tap-1u)*REG_MATERIAL_TAP_WORDS;
    let flags=material_words[w+1u];
#if VORK_ATTRIBUTES > 0 || defined(VORK_HIT_ATTRIBUTE_TABLE)
    if ((flags&REG_MATERIAL_ATTRIBUTE_FLAG)!=0u) {
        var value=material_attribute((flags>>REG_MATERIAL_ATTRIBUTE_SLOT_SHIFT)&REG_MATERIAL_ATTRIBUTE_SLOT_MASK,0u);
        if ((flags&REG_MATERIAL_PRODUCT_FLAG)!=0u) {
            let channel=(flags>>REG_MATERIAL_PRODUCT_CHANNEL_SHIFT)&REG_MATERIAL_PRODUCT_CHANNEL_MASK;
            let texel=material_image_tap(w,flags,m);
            let image=opacity ? material_sample_opacity(texel,flags) : material_sample(texel);
            value*=select(channel==4u,image,float4(image[min(channel,3u)]));
        }
        return Tap(float2(0.),float2(0.),float2(0.),float2(0.),float2(0.),uint2(0),false,value,true);
    }
#endif
    return material_image_tap(w,flags,m);
}
float material_value(uint r, uint word) {return material_records[r].values[word/4u][word%4u];}
float3 material_constant_color(uint r, uint word) {return float3(material_value(r,word),material_value(r,word+1u),material_value(r,word+2u));}
// A scalar input: its constant times the bound channel.
#if (defined(VORK_SURFACE_SLANG_OUTLINE) && (defined(VORK_NO_IMPLICIT) || !defined(VORK_CAMERA_SPLIT))) || defined(VORK_PATH_SURFACE_SLANG_OUTLINE)
[noinline]
#endif
float material_float<V:IVariant>(uint r, uint input, uint word, MaterialUv m) {
    let b=material_byte<V>(r,input);let value=material_value(r,word);
    if ((b&REG_MATERIAL_TAP_INDEX_MASK)==0u) {return value;}
    return value*material_sample(material_tap(r,b&REG_MATERIAL_TAP_INDEX_MASK,m))[min(b>>28u,3u)];
}
// A colour input: its constant times the bound RGB, or one channel repeated.
#if (defined(VORK_SURFACE_SLANG_OUTLINE) && (defined(VORK_NO_IMPLICIT) || !defined(VORK_CAMERA_SPLIT))) || defined(VORK_PATH_SURFACE_SLANG_OUTLINE)
[noinline]
#endif
float3 material_color<V:IVariant>(uint r, uint input, uint word, MaterialUv m) {
    let b=material_byte<V>(r,input);let value=material_constant_color(r,word);
    if ((b&REG_MATERIAL_TAP_INDEX_MASK)==0u) {return value;}
    let texel=material_sample(material_tap(r,b&REG_MATERIAL_TAP_INDEX_MASK,m));
    return value*select((b>>28u)==4u,texel.rgb,float3(texel[min(b>>28u,3u)]));
}
float4 material_sample_level(Tap t,float lod) {
#if VORK_ATTRIBUTES > 0 || defined(VORK_HIT_ATTRIBUTE_TABLE)
    if (t.is_attribute) {return t.attr_value;}
#endif
    return material_texel(t.word,material_layer(t.word).SampleLevel(material_sampler(t.word.y),t.uv,lod));
}
// The average opacity over a footprint, for a layer of a raster blend.
float material_opacity_average<V:IVariant>(uint r,MaterialUv m) {
    let b=material_byte<V>(r,MATERIAL_OPACITY);let value=material_value(r,MATERIAL_OPACITY_WORD);
    let tap=b&REG_MATERIAL_TAP_INDEX_MASK;
    if(tap==0u) {return value;}
    let t=material_tap<true>(r,tap,m);let channel=min(b>>28u,3u);
#if VORK_ATTRIBUTES > 0 || defined(VORK_HIT_ATTRIBUTE_TABLE)
    if(t.is_attribute) {return value*t.attr_value[channel];}
#endif
    return value*material_sample_opacity(t,material_words[material_records[r].tag.y+(tap-1u)*REG_MATERIAL_TAP_WORDS+1u])[channel];
}
// A cut-out for the raster camera. The mips of its picture hold the share of an area
// that covers (opacity_mips.rs), a chance for each sample; nearer leaves are cut at a
// point. The share is read one level finer than colour, because a chance per sample
// makes the blur of an edge noise. Every masked sample runs this, so it costs one tap
// and one read: `texels`, the square of the picture's texel count, comes with the record.
static const float MATERIAL_SHARE_SHARPER=1.;
float material_cutout(uint r,float texels,MaterialUv m) {
    let w=material_records[r].tag.y+((material_byte<Unspecialized>(r,MATERIAL_OPACITY)&REG_MATERIAL_TAP_INDEX_MASK)-1u)*REG_MATERIAL_TAP_WORDS;
    let flags=material_words[w+1u];
    let t=material_image_tap(w,flags,m);
    // The pixel's area on the picture. The product of its sides would be far larger where a stretched picture is turned.
    let area=dot(t.dx,float2(t.dy.y,-t.dy.x))*material_texture_scale*material_texture_scale;
    let footprint=min(area*area*texels,1e30);
    let far=footprint>=exp2(4.*(1.+MATERIAL_SHARE_SHARPER)) && !any(material_past_edge(flags,t.uv));
    let share=material_texel(t.word,material_layer(t.word).SampleLevel(material_sampler(t.word.y),t.uv,
        far ? .25*log2(footprint)-MATERIAL_SHARE_SHARPER : 0.)).a;
    return far ? share : std_opacity(material_value(r,MATERIAL_OPACITY_WORD)*share,material_value(r,MATERIAL_CUTOFF_WORD));
}
// A scalar input decided at a point, which has neither a footprint nor a sample spread.
float material_point<V:IVariant>(uint r,uint input,uint word,MaterialUv m) {
    let b=material_byte<V>(r,input);let value=material_value(r,word);
    if ((b&REG_MATERIAL_TAP_INDEX_MASK)==0u) {return value;}
#if VORK_ATTRIBUTES > 0 || defined(VORK_HIT_ATTRIBUTE_TABLE)
    // An attribute times an image reads the image inside its tap.
    let scale=material_texture_scale;material_texture_scale=0.;m.filter=float3(0.);
    let t=material_tap(r,b&REG_MATERIAL_TAP_INDEX_MASK,m);
    material_texture_scale=scale;
#else
    let t=material_tap(r,b&REG_MATERIAL_TAP_INDEX_MASK,m);
#endif
    return value*material_sample_level(t,0.)[min(b>>28u,3u)];
}
// Std evaluation shared by raster and ray consumers:
// geometry_opacity, times vertex alpha for glTF records (tag z bit 2).
float material_alpha<V:IVariant>(uint r, MaterialUv m, float color_alpha) {
    let rule=opacity_rule(m.opacity_use);
    // No reads at all: the driver compiles them for every opaque camera material.
    if(rule==MATERIAL_COVERED) return 1.;
    let vertex=(material_records[r].tag.z&REG_FLAG_VERTEX_ALPHA)!=0u;
    // Constant opacity costs a shader compiled for it nothing more.
    if(V.specialized && !input_textured<V>(MATERIAL_OPACITY) && !input_textured<V>(MATERIAL_CUTOFF)) {
        let opacity=material_value(r,MATERIAL_OPACITY_WORD);
        return std_opacity(select(vertex,opacity*color_alpha,opacity),material_value(r,MATERIAL_CUTOFF_WORD));
    }
    let coverage=material_coverage(r);
    // Interpolated ones round; any 16-bit alpha below one is smaller than this.
    if(rule==MATERIAL_AVERAGE && coverage.shares() && (!vertex || color_alpha>=.99999)) return material_cutout(r,coverage.word,m);
    let cutoff=material_point<V>(r,MATERIAL_CUTOFF,MATERIAL_CUTOFF_WORD,m);
    let opacity=rule==MATERIAL_AVERAGE && cutoff<0. ? material_opacity_average<V>(r,m)
        : material_point<V>(r,MATERIAL_OPACITY,MATERIAL_OPACITY_WORD,m);
    return std_opacity(select(vertex,opacity*color_alpha,opacity),cutoff);
}
// The compact candidate table contains UV/alpha corners, not named data.
// Only bound opacity attributes require the consumer's full hit reconstruction.
bool material_alpha_attribute(uint r) {
#if VORK_ATTRIBUTES > 0 || defined(VORK_HIT_ATTRIBUTE_TABLE)
    let opacity=material_byte<Unspecialized>(r,MATERIAL_OPACITY)&REG_MATERIAL_TAP_INDEX_MASK;
    let cutoff=material_byte<Unspecialized>(r,MATERIAL_CUTOFF)&REG_MATERIAL_TAP_INDEX_MASK;
    return (opacity!=0u && (material_words[material_records[r].tag.y+(opacity-1u)*REG_MATERIAL_TAP_WORDS+1u]&REG_MATERIAL_ATTRIBUTE_FLAG)!=0u)
        || (cutoff!=0u && (material_words[material_records[r].tag.y+(cutoff-1u)*REG_MATERIAL_TAP_WORDS+1u]&REG_MATERIAL_ATTRIBUTE_FLAG)!=0u);
#else
    return false;
#endif
}
float material_constant_alpha(uint r) {
    return std_opacity(material_value(r,MATERIAL_OPACITY_WORD),material_value(r,MATERIAL_CUTOFF_WORD));
}
bool material_blocks_connection(uint r) {
    return (material_records[r].tag.z&(REG_FLAG_OPAQUE_BLOCKER|REG_FLAG_VERTEX_ALPHA))==REG_FLAG_OPAQUE_BLOCKER;
}
bool material_alpha_bound<V:IVariant>(uint r) {
    return (material_byte<V>(r,MATERIAL_OPACITY)&REG_MATERIAL_TAP_INDEX_MASK)!=0u ||
        (material_byte<V>(r,MATERIAL_CUTOFF)&REG_MATERIAL_TAP_INDEX_MASK)!=0u;
}
// Unqualified signatures serve compute passes; specialized raster paths use V.
uint material_byte(uint r,uint input) {return material_byte<Unspecialized>(r,input);}
float material_float(uint r,uint input,uint word,MaterialUv m) {return material_float<Unspecialized>(r,input,word,m);}
float3 material_color(uint r,uint input,uint word,MaterialUv m) {return material_color<Unspecialized>(r,input,word,m);}
float material_alpha(uint r,MaterialUv m,float color_alpha) {return material_alpha<Unspecialized>(r,m,color_alpha);}

// The object header points to its material-attribute row, or zero.
void material_instance_attributes(uint object_header) {
#ifdef VORK_HIT_ATTRIBUTE_TABLE
    attribute_instance_row=material_words[object_header+REG_OBJECT_ATTRIBUTE_ROW_WORD];
#elif VORK_ATTRIBUTES > 0
    let row=material_words[object_header+REG_OBJECT_ATTRIBUTE_ROW_WORD];
    attribute_instance_row=row;
    [unroll] for(uint slot=0u;slot<VORK_ATTRIBUTES;slot++) {
        if(material_instance_present(slot)) {
            material_attributes[slot]=material_instance_value(slot);
        }
    }
#endif
}

// Authored programs and textured imports preserve covered-sample evaluation.
bool material_sampled(uint r) {
    return material_records[r].tag.x!=0u || (material_records[r].tag.z&REG_FLAG_SAMPLE_MATERIAL)!=0u;
}
