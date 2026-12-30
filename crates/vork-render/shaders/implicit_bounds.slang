import vork_constants;

// The producer and grid walker must agree on parallel rays and touching faces.
bool implicit_bounds(float3 origin,float3 direction,out float box_near,out float box_far,
                     out float3 entry_normal,out float3 exit_normal) {
    box_near=-REG_FP32_MAX;box_far=REG_FP32_MAX;
    entry_normal=0.;exit_normal=0.;
    [unroll] for(uint axis=0u;axis<3u;axis++) {
        if(direction[axis]==0.) {
            if(origin[axis]<-1. || origin[axis]>1.) return false;
        } else {
            float a=(-1.-origin[axis])/direction[axis];
            float b=(1.-origin[axis])/direction[axis];
            float first=min(a,b),last=max(a,b);
            if(first>box_near) {box_near=first;entry_normal=0.;entry_normal[axis]=direction[axis]>0. ? -1. : 1.;}
            if(last<box_far) {box_far=last;exit_normal=0.;exit_normal[axis]=direction[axis]>0. ? 1. : -1.;}
        }
    }
    return true;
}
