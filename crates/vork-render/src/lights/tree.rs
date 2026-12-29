//! Spatial source selection; path transport consumes evaluated analytic sources.
//! Bounds/powers are proposal guides, never radiance or visibility certificates.
use super::Light;
use crate::Vec3;
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Kind {
    Analytic,
    #[cfg(test)]
    Mesh,
    #[cfg(test)]
    Environment = 3,
}
#[derive(Clone, Copy)]
pub(crate) struct Source {
    pub kind: Kind,
    /// Index in the existing light / ray-instance / implicit-field table.
    pub identity: u32,
    pub bounds: (Vec3, Vec3),
    pub power: f64,
    pub infinite: bool,
    pub emission_cone: Option<(Vec3, f32)>,
    /// Spotlight axis and outer half angle, for segment-selection bounds.
    pub cone: Option<(Vec3, f32)>,
    /// Emission axis of a one-sided lamp; zero for one that shines all round.
    pub facing: Vec3,
    /// Whether reflections and refractions show this lamp.
    pub mirrored: [bool; 2],
    /// Consecutive sources with one run key share their bounds. The tree keeps
    /// them in one subtree whose leftmost leaf is the first of them.
    pub run: Option<u32>,
}
/// Four explicit 16-byte lanes; identical to LightTreeNode in light_tree.slang.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct Node {
    pub lower_power: [f32; 4],
    /// Upper bound, then the range flag: positive for a subtree holding an
    /// infinite source, zero for finite, negative for a finite leaf with an
    /// emission cone (see [`Node::set_emission_cone`]). Read it through
    /// [`Node::infinite`] and [`Node::emission_cone`]; light_tree.slang has the
    /// matching `light_tree_infinite` and `light_tree_emission_cone`.
    pub upper_infinite: [f32; 4],
    /// left, right, parent, number of descendant sources. MAX children = leaf.
    /// A leaf with an emission cone keeps its axis in the right-child word.
    pub links: [u32; 4],
    /// Leaves store kind, installed identity and input index. For bounded internal
    /// spot cones the first two lanes store axis identity + 1 and cosine bits.
    /// Lane 2 of a non-root internal node packs its mean facing and whether
    /// reflections and refractions show any of its lamps
    /// ([`Node::set_emission`]); on the root it is the light-link flag.
    /// Lane 3 maps active rank to leaf in analytic trees.
    pub source: [u32; 4],
}
const AXIS_STEPS: u32 = vork_slang::renderer_registry::REG_LIGHT_TREE_AXIS_STEPS;
const FACING_STEPS: u32 = vork_slang::renderer_registry::REG_LIGHT_TREE_FACING_STEPS;
impl Node {
    /// Mean emission direction, each component in ten bits, then one bit each
    /// for lamps that reflections and refractions show.
    fn set_emission(&mut self, mean: Vec3, mirrored: [bool; 2]) {
        let encode = |x: f32| ((x.clamp(-1., 1.) + 1.) * FACING_STEPS as f32).round() as u32;
        self.source[2] = encode(mean.x) | (encode(mean.y) << 10) | (encode(mean.z) << 20)
            | (u32::from(mirrored[0]) << 30) | (u32::from(mirrored[1]) << 31);
    }
    /// Both children of an internal node in one record, so that a walk loads 64
    /// bytes per level. Lanes 0 and 1 hold each child's box center and power,
    /// lanes 2 and 3 what LightTreeChild in light_tree.slang unpacks.
    pub(crate) fn pair(children: [(u32, &Node); 2], cone_axis: impl Fn(u32) -> Vec3) -> Self {
        let half_up = |x: f32| {
            let h = half::f16::from_f32(x);
            let h = if h.to_f32() < x { half::f16::from_bits(h.to_bits() + 1) } else { h };
            u32::from(h.min(half::f16::MAX).to_bits())
        };
        let [a, b] = children.map(|(index, node)| {
            let (lower, upper) = (Vec3::from_slice(&node.lower_power), Vec3::from_slice(&node.upper_infinite));
            let (center, extent) = (lower * 0.5 + upper * 0.5, upper * 0.5 - lower * 0.5);
            let leaf = node.links[3] == 1;
            let infinite = node.infinite();
            let mut words = [half_up(extent.x) | (half_up(extent.y) << 16), half_up(extent.z), node.source[2],
                index | (u32::from(infinite) << 30) | (u32::from(leaf) << 31)];
            if leaf {
                words[0] = node.source[1];
            } else if node.source[0] != 0 {
                // A spotlight group has no facing. Its enclosing cone takes that
                // word, one step of the axis and of the cosine wider.
                let mut cone = Node::zeroed();
                cone.set_emission(cone_axis(node.source[0] - 1).normalize_or_zero(), [node.source[2] >> 30 & 1 != 0, node.source[2] >> 31 != 0]);
                words[2] = cone.source[2];
                let widened = (f32::from_bits(node.source[1]).acos() + 2. / FACING_STEPS as f32).cos();
                let cosine = half::f16::from_f32(widened);
                let cosine = if cosine.to_f32() > widened { half::f16::from_bits(cosine.to_bits().saturating_sub(1)) } else { cosine };
                if widened > 0. { words[1] |= u32::from(cosine.to_bits()) << 16; }
            }
            (center.extend(node.lower_power[3]).to_array(), words)
        });
        Node { lower_power: a.0, upper_infinite: b.0, links: a.1, source: b.1 }
    }
    pub(crate) fn infinite(&self) -> bool {
        self.upper_infinite[3] > 0.
    }
    /// A leaf only needs its first child sentinel. Store the axis as quantized
    /// azimuth (low half) and polar angle in the second, and widen the half
    /// angle by one quantization step so the decoded cone still encloses it.
    fn set_emission_cone(&mut self, axis: Vec3, half_angle: f32) {
        let steps = AXIS_STEPS as f32;
        let encode = |x: f32| (x * steps).round() as u32;
        let phi = axis.y.atan2(axis.x).rem_euclid(std::f32::consts::TAU);
        self.links[1] = encode(phi / std::f32::consts::TAU)
            | (encode(axis.z.clamp(-1., 1.).acos() / std::f32::consts::PI) << 16);
        self.upper_infinite[3] = -(half_angle + std::f32::consts::TAU / steps);
    }
    /// The decoded axis and widened half angle, as the shader reads them.
    #[cfg(test)]
    pub(crate) fn emission_cone(&self) -> Option<(Vec3, f32)> {
        (self.upper_infinite[3] < 0.).then(|| {
            let steps = AXIS_STEPS as f32;
            let phi = (self.links[1] & 0xffff) as f32 * (std::f32::consts::TAU / steps);
            let polar = (self.links[1] >> 16) as f32 * (std::f32::consts::PI / steps);
            (Vec3::new(polar.sin() * phi.cos(), polar.sin() * phi.sin(), polar.cos()), -self.upper_infinite[3])
        })
    }
}
pub(crate) struct Tree {
    pub nodes: Vec<Node>,
    /// Input source index -> node; continuation-hit PDF replay needs no scan.
    pub leaves: Vec<u32>,
}

/// Current evaluated analytic-source guides, in shared-light identity order.
pub(crate) fn analytic_sources(lights: &[Light]) -> Vec<Source> {
    let mut out = Vec::new();
    for (identity, light) in lights.iter().enumerate() {
        let p = Vec3::from_slice(&light.position).as_dvec3();
        let kind = light.position[3] as u32;
        let radius = if kind == 3 {
            (Vec3::from_slice(&light.emitter_u).as_dvec3().abs() + Vec3::from_slice(&light.emitter_v).as_dvec3().abs())
                * 0.5
        } else {
            glam::DVec3::splat(if kind == 0 { 0. } else { f64::from(light.params[1]) })
        };
        // Continuation rays are culled against these boxes. Round nonzero
        // extents outward even when adding the radius rounds back to the center.
        let mut lower = (p - radius).as_vec3();
        let mut upper = (p + radius).as_vec3();
        for axis in 0..3 {
            if radius[axis] > 0. {
                lower[axis] = lower[axis].next_down().max(f32::MIN);
                upper[axis] = upper[axis].next_up().min(f32::MAX);
            }
        }
        out.push(Source {
            kind: Kind::Analytic,
            identity: identity as u32,
            bounds: (lower, upper),
            power: light.selection_power(),
            infinite: kind == 0,
            emission_cone: (kind == 3 && light.emitter_v[3] != 0.).then(||
                (Vec3::from_slice(&light.direction), light.emitter_v[3].max(0.).atan())),
            cone: if kind == 3 {
                Some((
                    Vec3::from_slice(&light.direction).normalize_or_zero(),
                    std::f32::consts::FRAC_PI_2,
                ))
            } else {
                (kind == 2 && light.direction[3] > 0.).then(|| {
                    (
                        Vec3::from_slice(&light.direction).normalize_or_zero(),
                        light.direction[3].min(1.).acos(),
                    )
                })
            },
            facing: if kind == 3 { Vec3::from_slice(&light.direction).normalize_or_zero() } else { Vec3::ZERO },
            mirrored: [crate::constants::RAY_SPECULAR, crate::constants::RAY_TRANSMISSION]
                .map(|ray| light.shadow_offsets[crate::constants::LIGHT_CONTRIBUTION_WORD] & ray != 0),
            run: None,
        });
    }
    out
}

/// Where a node's lamps are cut in two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Splits {
    /// In halves, the shallowest tree. Raster lighting and gathered light take
    /// several lamps per pixel and gain less from a better group than the
    /// deeper walk costs them.
    Halves,
    /// Where the groups are tight and face one way. Path tracing takes one lamp
    /// per hit, so what a group hides is its noise.
    Cheapest,
}
/// What a set of units adds to the cost of a split; sums and unions only.
#[derive(Clone, Copy)]
struct Share {
    units: usize,
    lower: Vec3,
    upper: Vec3,
    power: f64,
    /// Emission axes and solid angles (in units of 2 pi), weighted by power.
    axis: glam::DVec3,
    solid: f64,
}
impl Share {
    const NONE: Self = Self {
        units: 0, lower: Vec3::INFINITY, upper: Vec3::NEG_INFINITY, power: 0., axis: glam::DVec3::ZERO, solid: 0.,
    };
    fn of(source: &Source, scale: f64) -> Self {
        let power = source.power / scale;
        let (axis, angle) = source.cone.unwrap_or((Vec3::ZERO, std::f32::consts::PI));
        Self {
            units: 1, lower: source.bounds.0, upper: source.bounds.1, power,
            axis: axis.as_dvec3() * power, solid: (1. - f64::from(angle).cos()) * power,
        }
    }
    fn with(self, other: Self) -> Self {
        Self {
            units: self.units + other.units,
            lower: self.lower.min(other.lower),
            upper: self.upper.max(other.upper),
            power: self.power + other.power,
            axis: self.axis + other.axis,
            solid: self.solid + other.solid,
        }
    }
    /// A group is chosen by its average, so it costs what that average hides:
    /// its size, and how far its lamps point apart. Lamps with one axis shine
    /// into their own solid angle, opposed ones into the whole sphere.
    fn cost(&self, floor: f64) -> f64 {
        let size = (self.upper.as_dvec3() - self.lower.as_dvec3()).length_squared();
        (size + floor) * (self.solid + self.power - self.axis.length()).min(2. * self.power)
    }
}
/// Reorders `units` for the cheapest split in position or orientation that
/// leaves each side at most `room` units, and returns the first side's length.
/// None when no key tells the units apart.
fn split_cheapest(sources: &[Source], units: &mut [Unit], room: usize, floor: f64) -> Option<usize> {
    // Few units are compared one by one, more of them in slots of equal width.
    const SLOTS: usize = 32;
    let exact = units.len() <= SLOTS;
    let key = |unit: &Unit, axis: usize| {
        let source = &sources[unit.first];
        if axis < 3 {
            f64::from(source.bounds.0[axis]) + f64::from(source.bounds.1[axis])
        } else {
            source.cone.map_or(0., |(dir, _)| f64::from(dir[axis - 3]))
        }
    };
    let sort = |units: &mut [Unit], axis: usize| {
        units.sort_unstable_by(|a, b| key(a, axis).total_cmp(&key(b, axis)).then(a.first.cmp(&b.first)));
    };
    let slot = |value: f64, (low, high): (f64, f64)| {
        ((SLOTS as f64 * ((value - low) / (high - low))) as usize).min(SLOTS - 1)
    };
    let mut best = (f64::INFINITY, 0, 0, (0., 0.));
    for axis in 0..6 {
        let range = units.iter().map(|u| key(u, axis))
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), k| (low.min(k), high.max(k)));
        if range.0 >= range.1 { continue; }
        let mut slots = [Share::NONE; SLOTS];
        if exact {
            sort(units, axis);
            for (slot, unit) in slots.iter_mut().zip(units.iter()) { *slot = unit.share; }
        } else {
            for unit in units.iter() {
                let slot = &mut slots[slot(key(unit, axis), range)];
                *slot = slot.with(unit.share);
            }
        }
        let mut after = [Share::NONE; SLOTS];
        for i in (1..SLOTS).rev() { after[i - 1] = after[i].with(slots[i]); }
        let mut before = Share::NONE;
        for (cut, (slot, after)) in slots.iter().zip(&after).enumerate() {
            before = before.with(*slot);
            if before.units == 0 || after.units == 0 || before.units.max(after.units) > room { continue; }
            let cost = before.cost(floor) + after.cost(floor);
            if cost < best.0 { best = (cost, axis, cut, range); }
        }
    }
    let (cost, axis, cut, range) = best;
    if cost == f64::INFINITY { return None; }
    if exact {
        sort(units, axis);
        return Some(cut + 1);
    }
    let mut split = 0;
    for i in 0..units.len() {
        if slot(key(&units[i], axis), range) <= cut {
            units.swap(i, split);
            split += 1;
        }
    }
    Some(split)
}

// Compare balanced partitions in position and orientation. A shared emission
// axis reduces a child's solid angle; opposed axes expand it to a full sphere.
fn split_directional(sources: &[Source], units: &mut [Unit], scale: f64, extent: f64) {
    let key = |i: usize, axis: usize| {
        let source = sources[i];
        if axis < 3 {
            f64::from(source.bounds.0[axis]) + f64::from(source.bounds.1[axis])
        } else {
            source.cone.map_or(0., |(dir, _)| f64::from(dir[axis - 3]))
        }
    };
    let cost = |group: &[Unit]| {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        let mut power = 0.;
        let axis = sources[group[0].first].cone.map(|(dir, _)| dir);
        let mut opening = 0_f32;
        for i in group.iter().flat_map(|unit| unit.first..unit.first + unit.count) {
            let s = sources[i];
            lo = lo.min(s.bounds.0);
            hi = hi.max(s.bounds.1);
            power += s.power / scale;
            let angle = match (axis, s.cone) {
                (Some(a), Some((b, angle))) => a.cross(b).length().atan2(a.dot(b)) + angle,
                _ => std::f32::consts::PI,
            };
            opening = opening.max(angle);
        }
        let size = hi.as_dvec3() - lo.as_dvec3();
        let area = size.length_squared();
        let solid_angle = 1. - f64::from(opening.min(std::f32::consts::PI)).cos();
        power * (area + extent * f64::EPSILON) * (solid_angle + f64::EPSILON)
    };
    let mid = units.len() / 2;
    let partition = |group: &mut [Unit], axis| {
        group.select_nth_unstable_by(mid, |a, b| {
            key(a.first, axis).total_cmp(&key(b.first, axis)).then(a.first.cmp(&b.first))
        });
    };
    let mut best = (f64::INFINITY, 0);
    for axis in 0..6 {
        partition(units, axis);
        let score = cost(&units[..mid]) + cost(&units[mid..]);
        if score < best.0 {
            best = (score, axis);
        }
    }
    partition(units, best.1);
}

impl Tree {
    pub(crate) fn build(sources: &[Source], splits: Splits) -> Result<Self> {
        ensure!(
            sources.len() <= (1 << 24),
            "light tree exceeds the 24-bit uniform source-coordinate capacity"
        );
        for s in sources {
            ensure!(
                s.power.is_finite()
                    && s.power >= 0.
                    && s.bounds.0.is_finite()
                    && s.bounds.1.is_finite()
                    && s.bounds.0.cmple(s.bounds.1).all(),
                "invalid light-tree guide"
            );
        }
        let scale = sources
            .iter()
            .map(|s| s.power)
            .fold(0., f64::max)
            .max(f64::MIN_POSITIVE);
        let mut tree = Self {
            nodes: Vec::with_capacity(sources.len().saturating_mul(2)),
            leaves: vec![0; sources.len()],
        };
        // A unit is one source or one run of consecutive sources with equal
        // bounds. Splits never cut a unit, so a run is one subtree.
        let mut units = Vec::with_capacity(sources.len());
        for (id, s) in sources.iter().enumerate() {
            match units.last_mut() {
                Some(Unit { first, count, share }) if s.run.is_some() && s.run == sources[*first].run => {
                    // Shader replay skips a run's subtree from its first leaf.
                    ensure!(s.bounds == sources[*first].bounds && s.infinite == sources[*first].infinite,
                        "light tree run {} has unequal bounds", s.run.unwrap_or_default());
                    *count += 1;
                    let member = Share::of(s, scale);
                    *share = Share { units: 1, ..share.with(member) };
                }
                _ => units.push(Unit { first: id, count: 1, share: Share::of(s, scale) }),
            }
        }
        if !units.is_empty() {
            tree.build_range(sources, &mut units, u32::MAX, scale, splits, LEVELS);
        }
        Ok(tree)
    }
    fn build_range(
        &mut self,
        sources: &[Source],
        units: &mut [Unit],
        parent: u32,
        scale: f64,
        splits: Splits,
        levels: u32,
    ) -> u32 {
        // A lone run splits by input order. Its sources share their bounds and
        // axis, so the halving below puts the run's first source at its
        // leftmost leaf.
        let mut members = Vec::new();
        let (units, levels) = match units {
            [unit] if unit.count > 1 => {
                members.extend((unit.first..unit.first + unit.count)
                    .map(|first| Unit { first, count: 1, share: Share::of(&sources[first], scale) }));
                (&mut members[..], LEVELS)
            }
            units => (units, levels),
        };
        let index = self.nodes.len() as u32;
        self.nodes.push(Node::zeroed());
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        let mut power = 0.;
        let mut infinite = false;
        let mut facing = glam::DVec3::ZERO;
        let mut mirrored = [false; 2];
        let mut count = 0;
        for unit in units.iter() {
            for s in &sources[unit.first..unit.first + unit.count] {
                lo = lo.min(s.bounds.0);
                hi = hi.max(s.bounds.1);
                power += s.power / scale;
                facing += s.facing.as_dvec3() * (s.power / scale);
                infinite |= s.infinite;
                mirrored = std::array::from_fn(|i| mirrored[i] | s.mirrored[i]);
            }
            count += unit.count;
        }
        let facing = if power > 0. { (facing / power).as_vec3() } else { Vec3::ZERO };
        // Explicitly discard subnormal guides so CPU and GPU agree even on
        // devices that flush subnormal inputs. The uniform mixture retains these
        // sources; guide quantization changes variance, never source support.
        let power = power as f32;
        let power = if power < f32::MIN_POSITIVE { 0. } else { power };
        let mut node = Node {
            lower_power: lo.extend(power).to_array(),
            upper_infinite: hi.extend(if infinite { 1. } else { 0. }).to_array(),
            links: [u32::MAX, u32::MAX, parent, count as u32],
            source: [0; 4],
        };
        if count == 1 {
            let id = units[0].first;
            node.source = [sources[id].kind as u32, sources[id].identity, id as u32, 0];
            if let Some((axis, half_angle)) = sources[id].emission_cone {
                node.set_emission_cone(axis, half_angle);
            }
            self.leaves[id] = index;
        } else {
            if parent != u32::MAX {
                node.set_emission(facing, mirrored);
            }
            // Enclose the descendant directions around one installed axis. The
            // segment sampler shifts this cone's apex to enclose the node box.
            let axis_source = sources[units[0].first];
            if let Some((axis, _)) = axis_source.cone {
                let width = units.iter().flat_map(|u| u.first..u.first + u.count).try_fold(0_f32, |bound, i| {
                    let (other, angle) = sources[i].cone?;
                    let separation = axis.cross(other).length().atan2(axis.dot(other));
                    Some(bound.max(separation + angle))
                });
                if let Some(width) = width.filter(|a| *a < std::f32::consts::FRAC_PI_2) {
                    node.source[0] = axis_source.identity + 1;
                    node.source[1] = width.cos().to_bits();
                }
            }
            // Infinite sources form a separate subtree.
            let extent = hi.as_dvec3() - lo.as_dvec3();
            let finite = units.iter().filter(|u| !sources[u.first].infinite).count();
            let half = units.len() / 2;
            let (split, below) = if finite > 0 && finite < units.len() {
                units.sort_unstable_by_key(|u| (sources[u.first].infinite, u.first));
                (finite, LEVELS)
            } else if splits == Splits::Cheapest {
                let room = 1_usize << (levels - 1);
                let split = split_cheapest(sources, units, room, extent.length_squared() * f64::EPSILON).unwrap_or_else(|| {
                    units.sort_unstable_by_key(|u| u.first);
                    half
                });
                (split, levels - 1)
            } else if units.len() > 2 && units.iter().any(|u| sources[u.first].cone.is_some()) {
                split_directional(sources, units, scale, extent.length_squared());
                (half, levels - 1)
            } else {
                let axis = if extent.x >= extent.y && extent.x >= extent.z { 0 } else if extent.y >= extent.z { 1 } else { 2 };
                let center = |i: usize| f64::from(sources[i].bounds.0[axis]) + f64::from(sources[i].bounds.1[axis]);
                units.select_nth_unstable_by(half, |a, b| {
                    center(a.first).total_cmp(&center(b.first)).then(a.first.cmp(&b.first))
                });
                (half, levels - 1)
            };
            let (a, b) = units.split_at_mut(split);
            node.links[0] = self.build_range(sources, a, index, scale, splits, below);
            node.links[1] = self.build_range(sources, b, index, scale, splits, below);
        }
        self.nodes[index as usize] = node;
        index
    }
}
#[derive(Clone, Copy)]
struct Unit {
    first: usize,
    count: usize,
    share: Share,
}
/// Levels of the units' subtree and of a coincident run's, the bound of the
/// shader's walks. Splits are as uneven as the lamps ask for within it: a side
/// never gets more units than the levels left can hold.
const LEVELS: u32 = u32::BITS;
#[cfg(test)]
#[path = "tree_tests.rs"]
mod tests;
