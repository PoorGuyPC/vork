//! The host side of a normal map's tangent frame; `libraries/std/normal_filter.slang` holds the shader side.
use glam::DVec3;

/// glTF's `TANGENT.w`, in `bitangent = cross(normal, tangent) * w`, from the direction in which
/// the image coordinate V grows along the surface. A normal map's Y (green) points up in the
/// picture while image V grows downwards, so the map's bitangent is minus `position_dv`. Raw
/// MikkTSpace on glTF UVs gives the opposite sign.
pub fn handedness(normal: DVec3, tangent: DVec3, position_dv: DVec3) -> f64 {
    if normal.cross(tangent).dot(position_dv) > 0. { -1. } else { 1. }
}
