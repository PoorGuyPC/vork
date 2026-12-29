//! Mips of a picture whose alpha is its opacity.
//!
//! What shows of a covered area is the colour of its covered part, so a mip
//! holds the alpha-weighted mean colour beside the mean alpha. A plain mean
//! mixes in whatever the file stores where nothing shows, usually black, and
//! foliage and decals darken with distance. Texels with no opacity take the
//! colour of the nearest covered area, so bilinear edges stay clean too.
//!
//! A cut-out shows a point or not, so its mips hold the share of the area at or
//! above the threshold instead of the mean alpha. Raster samples of a distant
//! cut-out take that share as their probability. A mean compared with the
//! threshold, rescaled or not, loses thin leaves or fills gaps between them.
use crate::constants::TEXTURE_MIP_TEXELS_PER_WORKER;

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Texels {
    Srgb8,
    Linear8,
    Linear16,
    Half,
}
impl Texels {
    pub(crate) fn bytes(self) -> usize {
        if matches!(self, Self::Half | Self::Linear16) { 8 } else { 4 }
    }
    fn alpha(self, texel: &[u8]) -> f32 {
        match self {
            Self::Half => half::f16::from_ne_bytes([texel[6], texel[7]]).to_f32(),
            Self::Linear16 => f32::from(u16::from_ne_bytes([texel[6], texel[7]])) / 65535.,
            _ => f32::from(texel[3]) / 255.,
        }
    }
    fn decode(self, texel: &[u8], codes: &[f32; 256]) -> [f32; 4] {
        let alpha = self.alpha(texel);
        let colour = |i: usize| match self {
            Self::Half => half::f16::from_ne_bytes([texel[i * 2], texel[i * 2 + 1]]).to_f32(),
            Self::Linear16 => f32::from(u16::from_ne_bytes([texel[i * 2], texel[i * 2 + 1]])) / 65535.,
            _ => codes[usize::from(texel[i])],
        };
        [colour(0), colour(1), colour(2), alpha]
    }
    fn encode(self, value: [f32; 4], texel: &mut [u8], srgb: &SrgbCodes) {
        for (i, v) in value.into_iter().enumerate() {
            match self {
                Self::Half => texel[i * 2..i * 2 + 2].copy_from_slice(&half::f16::from_f32(v).to_ne_bytes()),
                Self::Linear16 => texel[i * 2..i * 2 + 2].copy_from_slice(&((v * 65535.).round() as u16).to_ne_bytes()),
                Self::Srgb8 if i < 3 => texel[i] = srgb.nearest(v),
                _ => texel[i] = (v * 255.).round() as u8,
            }
        }
    }
}

/// The nearest sRGB code of a linear value without its power function, which would be most of the work.
struct SrgbCodes {
    /// The linear value halfway to the next code.
    limits: [f32; 255],
    /// The code at the start of each of 1024 equal steps.
    starts: [u8; 1025],
}
impl SrgbCodes {
    fn new() -> Self {
        let limits = std::array::from_fn(|i| crate::texture_source::decode_srgb((i as f32 + 0.5) / 255.));
        let starts = std::array::from_fn(|i| limits.partition_point(|&limit| limit <= i as f32 / 1024.) as u8);
        Self { limits, starts }
    }
    fn nearest(&self, value: f32) -> u8 {
        let value = value.clamp(0., 1.);
        let mut code = self.starts[(value * 1024.) as usize];
        while code < 255 && self.limits[usize::from(code)] <= value { code += 1; }
        code
    }
}

fn halves(size: (usize, usize)) -> (usize, usize) {
    ((size.0 / 2).max(1), (size.1 / 2).max(1))
}

/// Rows of `out`, `width` items each, split over the machine's threads.
fn rows<T: Send>(out: &mut [T], width: usize, fill: impl Fn(usize, &mut [T]) + Sync) {
    let height = out.len() / width;
    let workers = std::thread::available_parallelism().map_or(1, usize::from)
        .min(out.len() / TEXTURE_MIP_TEXELS_PER_WORKER).clamp(1, height);
    let share = height.div_ceil(workers);
    std::thread::scope(|scope| {
        for (index, part) in out.chunks_mut(width * share).enumerate() {
            let fill = &fill;
            let mut run = move || for (y, row) in part.chunks_mut(width).enumerate() { fill(index * share + y, row); };
            if workers == 1 { run(); } else { scope.spawn(run); }
        }
    });
}

/// The source texels under a target texel on one axis, with their share of it.
fn overlaps(at: usize, target: usize, source: usize) -> impl Iterator<Item = (usize, f32)> {
    let scale = source as f32 / target as f32;
    let (lo, hi) = (at as f32 * scale, (at + 1) as f32 * scale);
    (lo as usize..(hi.ceil() as usize).min(source)).map(move |i| (i, hi.min(i as f32 + 1.) - lo.max(i as f32)))
}

/// Where a picture's alpha shows: at or above the threshold, over whole texels when magnified without filtering.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Cut {
    pub threshold: f32,
    pub nearest: bool,
    pub repeat: [bool; 2],
}

/// The share of a quarter texel at or above the threshold, bilinear between its corners.
fn quarter([a, b, c, d]: [f32; 4], threshold: f32) -> f32 {
    // Each line from `a..c` to `b..d` crosses the threshold at most once, at a place known exactly.
    // Between the lines through a crossing of either side that part varies smoothly, and
    // three Gauss points add it up.
    let crossing = |from: f32, to: f32| if (from >= threshold) == (to >= threshold) { 0. } else { (threshold - from) / (to - from) };
    let (left, right) = (crossing(a, c), crossing(b, d));
    let mut sum = 0.;
    for (start, end) in [(0., left.min(right)), (left.min(right), left.max(right)), (left.max(right), 1.)] {
        let length = end - start;
        if length <= 0. { continue; }
        for (at, weight) in [(0.112_701_67, 5. / 18.), (0.5, 8. / 18.), (0.887_298_35, 5. / 18.)] {
            let v = start + at * length;
            let (from, to) = (a + v * (c - a), b + v * (d - b));
            sum += weight * length * match (from >= threshold, to >= threshold) {
                (true, true) => 1.,
                (false, false) => 0.,
                _ => (from.max(to) - threshold) / (from - to).abs(),
            };
        }
    }
    sum
}

/// The share of a texel that a bilinear read shows at or above the threshold, from the alphas around it.
fn shown(near: [[f32; 3]; 3], threshold: f32) -> f32 {
    let centre = near[1][1];
    let mut sum = 0.;
    for y in [0, 2] {
        for x in [0, 2] {
            let (beside, below, across) = (near[1][x], near[y][1], near[y][x]);
            let corners = [centre, (centre + beside) / 2., (centre + below) / 2., (centre + beside + below + across) / 4.];
            sum += match corners.iter().filter(|&&alpha| alpha >= threshold).count() {
                0 => 0.,
                4 => 1.,
                _ => quarter(corners, threshold),
            };
        }
    }
    sum / 4.
}

/// Texels looked at together: most of a cut-out is clear, and a clear run needs no more work.
const RUN: usize = 16;

/// The full-size picture as its mips read it.
struct Picture<'a> {
    base: &'a [u8],
    size: (usize, usize),
    texels: Texels,
    cut: Option<Cut>,
    codes: [f32; 256],
    /// How many 8-bit codes lie below the threshold.
    below: u16,
}
impl Picture<'_> {
    fn texel(&self, x: usize, y: usize) -> &[u8] {
        let bytes = self.texels.bytes();
        &self.base[(y * self.size.0 + x) * bytes..][..bytes]
    }
    fn alpha(&self, x: usize, y: usize) -> f32 { self.texels.alpha(self.texel(x, y)) }
    /// One row of what shows: colour times opacity, and opacity. A run marked clear shows nothing and is not written.
    fn row(&self, y: usize, out: &mut [[f32; 4]], clear: &mut [bool]) {
        let weighted = |[r, g, b, _]: [f32; 4], alpha: f32| [r * alpha, g * alpha, b * alpha, alpha];
        let colour = |x| self.texels.decode(self.texel(x, y), &self.codes);
        let Some(Cut { threshold, nearest, repeat }) = self.cut else {
            for (x, out) in out.iter_mut().enumerate() { let texel = colour(x); *out = weighted(texel, texel[3]); }
            return;
        };
        if nearest {
            for (x, out) in out.iter_mut().enumerate() {
                *out = if self.alpha(x, y) >= threshold { weighted(colour(x), 1.) } else { [0.; 4] };
            }
            return;
        }
        // Mirroring repeats the edge texel just like clamping.
        let neighbours = |i: usize, size: usize, wrap: bool| [
            if i == 0 && wrap { size - 1 } else { i.saturating_sub(1) },
            i,
            if i + 1 == size && wrap { 0 } else { (i + 1).min(size - 1) },
        ];
        let lines = neighbours(y, self.size.1, repeat[1]);
        // Most texels lie wholly inside or outside the shape, which the nine around them tell.
        let (width, bytes) = (self.size.0, self.texels.bytes());
        let mut covers = vec![0u8; width];
        for y in lines {
            let line = &self.base[y * width * bytes..][..width * bytes];
            if bytes == 4 {
                for (covers, texel) in covers.iter_mut().zip(line.as_chunks::<4>().0) { *covers += u8::from(u16::from(texel[3]) >= self.below); }
            } else {
                for (covers, texel) in covers.iter_mut().zip(line.chunks_exact(bytes)) { *covers += u8::from(self.texels.alpha(texel) >= threshold); }
            }
        }
        for ((run, out), clear) in out.chunks_mut(RUN).enumerate().zip(clear) {
            let start = run * RUN;
            *clear = covers[start.saturating_sub(1)..(start + RUN + 1).min(width)].iter().fold(0, |any, covers| any | covers) == 0;
            if repeat[0] && ((start == 0 && covers[width - 1] != 0) || (start + out.len() == width && covers[0] != 0)) {
                *clear = false;
            }
            if *clear { continue; }
            for (x, out) in (start..).zip(out) {
                let columns = neighbours(x, width, repeat[0]);
                *out = match columns.map(|x| covers[x]).iter().sum::<u8>() {
                    0 => [0.; 4],
                    9 => weighted(colour(x), 1.),
                    _ => {
                        let near = lines.map(|y| columns.map(|x| self.alpha(x, y)));
                        let mut texel = colour(x);
                        if texel[3] <= 0. {
                            // A clear texel's own colour never shows; an edge over it has its neighbours'.
                            let mut sum = [0.; 4];
                            for texel in lines.iter().flat_map(|&y| columns.map(|x| self.texels.decode(self.texel(x, y), &self.codes))) {
                                for (sum, value) in sum.iter_mut().zip(weighted(texel, texel[3])) { *sum += value; }
                            }
                            texel = sum.map(|value| value / sum[3]);
                        }
                        weighted(texel, shown(near, threshold))
                    }
                };
            }
        }
    }
}

/// Stop as soon as the coarsest mip can represent a nonzero share.
/// For a smaller shape use floating-point mips, including for compressed uploads.
pub(crate) fn sparse(base: &[u8], width: u32, height: u32, cut: Cut) -> bool {
    let size = (width as usize, height as usize);
    let minimum = (size.0 * size.1) as f64 / 510.;
    let below = (0..=255u8).take_while(|&code| f32::from(code) / 255. < cut.threshold).count() as u16;
    let picture = Picture { base, size, texels: Texels::Linear8, cut: Some(cut), codes: [0.; 256], below };
    let mut line = vec![[0.; 4]; size.0];
    let mut clear = vec![false; size.0.div_ceil(RUN)];
    let mut area = 0.;
    for y in 0..size.1 {
        line.fill([0.; 4]);
        picture.row(y, &mut line, &mut clear);
        area += line.iter().map(|pixel| f64::from(pixel[3])).sum::<f64>();
        if area >= minimum { return false; }
    }
    area > 0.
}

/// Every level from the full size to one texel, tightly packed. The mips of a
/// cut-out hold the share that shows. The picture comes back
/// alone when its alpha is the same everywhere and is not cut: a plain mean is right then.
pub(crate) fn levels(base: Vec<u8>, width: u32, height: u32, texels: Texels, cut: Option<Cut>) -> Vec<Vec<u8>> {
    levels_as(base, width, height, texels, cut, texels)
}

pub(crate) fn levels_as(base: Vec<u8>, width: u32, height: u32, texels: Texels, cut: Option<Cut>, output: Texels) -> Vec<Vec<u8>> {
    let bytes = texels.bytes();
    let first = texels.alpha(&base);
    if cut.is_none() && base.chunks_exact(bytes).all(|texel| texels.alpha(texel) == first) {
        return vec![base];
    }
    let codes: [f32; 256] = std::array::from_fn(|i| {
        let v = i as f32 / 255.;
        if texels == Texels::Srgb8 { crate::texture_source::decode_srgb(v) } else { v }
    });
    let mut sizes = vec![(width as usize, height as usize)];
    while *sizes.last().unwrap() != (1, 1) {
        sizes.push(halves(*sizes.last().unwrap()));
    }
    let below = (0..=255u8).filter(|&code| cut.is_some_and(|cut| f32::from(code) / 255. < cut.threshold)).count() as u16;
    let picture = Picture { base: &base, size: sizes[0], texels, cut, codes, below };
    // means[i] is level i + 1.
    let mut means: Vec<Vec<[f32; 4]>> = Vec::with_capacity(sizes.len() - 1);
    for pair in sizes.windows(2) {
        let (from, to) = (pair[0], pair[1]);
        let mut next = vec![[0.; 4]; to.0 * to.1];
        let above = means.last();
        rows(&mut next, to.0, |y, row| {
            let mut line = vec![[0.; 4]; from.0];
            let mut clear = vec![false; from.0.div_ceil(RUN)];
            for (sy, wy) in overlaps(y, to.1, from.1) {
                match above {
                    None => picture.row(sy, &mut line, &mut clear),
                    Some(level) => for (line, [r, g, b, a]) in line.iter_mut().zip(&level[sy * from.0..]) { *line = [r * a, g * a, b * a, *a]; },
                }
                if from.0 == 2 * to.0 {
                    for ((out, line), _) in row.chunks_mut(RUN / 2).zip(line.chunks(RUN)).zip(&clear).filter(|(_, clear)| !**clear) {
                        for (out, two) in out.iter_mut().zip(line.as_chunks::<2>().0) {
                            for c in 0..4 { out[c] += wy * (two[0][c] + two[1][c]); }
                        }
                    }
                } else {
                    for (x, out) in row.iter_mut().enumerate() {
                        for (sx, wx) in overlaps(x, to.0, from.0).filter(|(sx, _)| !clear[sx / RUN]) {
                            for c in 0..4 { out[c] += wy * wx * line[sx][c]; }
                        }
                    }
                }
            }
            let area = (from.0 as f32 / to.0 as f32) * (from.1 as f32 / to.1 as f32);
            for out in row.iter_mut().filter(|out| out[3] > 0.) {
                let [r, g, b, a] = *out;
                *out = [r / a, g / a, b / a, (a / area).min(1.)];
            }
        });
        means.push(next);
    }
    // The last level is one texel, with opacity unless nothing shows, so every gap finds a colour above it.
    for i in (1..means.len()).rev() {
        let (lower, upper) = means.split_at_mut(i);
        let (size, parent) = (sizes[i], sizes[i + 1]);
        let upper = &upper[0];
        let columns: Vec<usize> = (0..size.0).map(|x| x * parent.0 / size.0).collect();
        rows(&mut lower[i - 1], size.0, |y, row| {
            let line = &upper[y * parent.1 / size.1 * parent.0..][..parent.0];
            for (texel, &x) in row.iter_mut().zip(&columns).filter(|(texel, _)| texel[3] <= 0.) {
                let above = line[x];
                *texel = [above[0], above[1], above[2], 0.];
            }
        });
    }
    let srgb = SrgbCodes::new();
    // Always integrate the original codes. Only the upload representation
    // changes for sparse masks. Round level zero towards the same side of
    // the inclusive cut if nearest-half would cross it.
    let base = if output == texels {
        base
    } else {
        debug_assert_eq!(output, Texels::Half);
        let threshold = cut.unwrap().threshold;
        let mut full = vec![0; base.len() / bytes * output.bytes()];
        rows(&mut full, sizes[0].0 * output.bytes(), |y, row| {
            for (x, pixel) in row.chunks_exact_mut(output.bytes()).enumerate() {
                let value = texels.decode(picture.texel(x, y), &codes);
                output.encode(value, pixel, &srgb);
                let visible = value[3] >= threshold;
                if visible != (output.alpha(pixel) >= threshold) {
                    let code = u16::from_ne_bytes([pixel[6], pixel[7]]);
                    let adjusted = if visible { code + 1 } else { code - 1 };
                    pixel[6..].copy_from_slice(&adjusted.to_ne_bytes());
                }
            }
        });
        full
    };
    let texels = output;
    let bytes = output.bytes();
    let mut result = vec![base];
    result.extend(means.iter().zip(&sizes[1..]).map(|(level, size)| {
        let mut out = vec![0; level.len() * bytes];
        rows(&mut out, size.0 * bytes, |y, row| {
            let level = &level[y * size.0..];
            if bytes > 4 {
                for (texel, value) in row.chunks_exact_mut(bytes).zip(level) { texels.encode(*value, texel, &srgb); }
                return;
            }
            // Gaps repeat one colour over long runs.
            let mut last = ([f32::NAN; 4], [0; 4]);
            for (texel, value) in row.as_chunks_mut::<4>().0.iter_mut().zip(level) {
                if *value != last.0 {
                    last.0 = *value;
                    texels.encode(*value, &mut last.1, &srgb);
                }
                *texel = last.1;
            }
        });
        out
    }));
    if let [full, upper, ..] = result.as_mut_slice() {
        let (size, parent, colour) = (sizes[0], sizes[1], bytes / 4 * 3);
        let above: Vec<usize> = (0..size.0).map(|x| x * parent.0 / size.0 * bytes).collect();
        rows(full, size.0 * bytes, |y, row| {
            let line = &upper[y * parent.1 / size.1 * parent.0 * bytes..][..parent.0 * bytes];
            if bytes == 4 {
                let line: Vec<[u8; 4]> = above.iter().map(|&at| [line[at], line[at + 1], line[at + 2], 0]).collect();
                for (texel, above) in row.as_chunks_mut::<4>().0.iter_mut().zip(line) { *texel = if texel[3] == 0 { above } else { *texel }; }
                return;
            }
            for (texel, &at) in row.chunks_exact_mut(bytes).zip(&above) {
                if texels.alpha(texel) > 0. { continue; }
                texel[..colour].copy_from_slice(&line[at..][..colour]);
                texel[colour..].fill(0);
            }
        });
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mip_holds_the_colour_of_what_shows() {
        // One orange texel in 16 over black that nothing shows.
        let mut base = [0u8, 0, 0, 0].repeat(12 * 8);
        for y in (0..8).step_by(4) {
            for x in (0..12).step_by(4) { base[(y * 12 + x) * 4..][..4].copy_from_slice(&[200, 100, 50, 255]); }
        }
        for texels in [Texels::Srgb8, Texels::Linear8] {
            let levels = levels(base.clone(), 12, 8, texels, None);
            assert_eq!(levels.iter().map(|level| level.len() / 4).collect::<Vec<_>>(), [96, 24, 6, 1]);
            for (index, level) in levels.iter().enumerate() {
                assert!(level.chunks_exact(4).all(|texel| texel[..3] == [200, 100, 50]), "{texels:?} level {index}");
                let mean = level.chunks_exact(4).map(|texel| f32::from(texel[3])).sum::<f32>() / (level.len() / 4) as f32;
                assert!((mean - 255. / 16.).abs() < 0.6, "{texels:?} level {index} keeps {mean} of 255");
            }
        }
    }

    #[test]
    fn partly_covered_colours_count_by_their_opacity() {
        let half = |v: f32| half::f16::from_f32(v).to_ne_bytes();
        let base: Vec<u8> = [[1., 0., 0., 0.75], [0., 1., 0., 0.25]].into_iter().flatten().flat_map(half).collect();
        let levels = levels(base.clone(), 2, 1, Texels::Half, None);
        assert_eq!(levels[0], base);
        assert_eq!(levels[1], [0.75, 0.25, 0., 0.5].into_iter().flat_map(half).collect::<Vec<_>>());
    }

    #[test]
    fn odd_sizes_weigh_texels_by_area() {
        // Three texels to one: the middle and outer ones count alike.
        let base = [[30, 0, 0, 255], [60, 0, 0, 255], [90, 0, 0, 0u8]].concat();
        let levels = levels(base.clone(), 3, 1, Texels::Linear8, None);
        assert_eq!(levels[1], [45, 0, 0, 170]);
    }

    fn smooth(threshold: f32) -> Option<Cut> { Some(Cut { threshold, nearest: false, repeat: [true; 2] }) }

    #[test]
    fn seams_follow_each_sampler_axis() {
        for (w, h, axis) in [(2, 1, 0), (1, 2, 1)] {
            for (wrap, expected) in [(true, 0.1), (false, 0.3)] {
                let mut cut = smooth(0.9).unwrap();
                cut.repeat[axis] = wrap;
                let levels = levels(vec![255,255,255,255, 0,0,0,0], w, h, Texels::Linear8, Some(cut));
                assert!((Texels::Linear8.alpha(&levels[1]) - expected).abs() < 0.003);
            }
        }
    }

    #[test]
    fn sparse_coverage_survives_the_last_level() {
        let mut base = vec![0; 32 * 32 * 4];
        base[3] = 204;
        let cut = Cut { threshold: 0.8, nearest: true, repeat: [true; 2] };
        assert!(sparse(&base, 32, 32, cut));
        let mips = levels_as(base, 32, 32, Texels::Srgb8, Some(cut), Texels::Half);
        assert!(Texels::Half.alpha(&mips[0]) >= cut.threshold);
        assert_eq!(Texels::Half.alpha(mips.last().unwrap()), 1. / 1024.);
    }

    #[test]
    fn a_line_one_texel_wide_survives_any_cutoff() {
        // Every fourth line is opaque. A bilinear read shows 2 * (1 - cutoff) of a texel around it, a nearest one all of it.
        for down in [false, true] {
            let base: Vec<u8> = (0..32 * 32).flat_map(|i| [200, 100, 50, if (if down { i / 32 } else { i }) % 4 == 1 { 255 } else { 0 }]).collect();
            for (cut, width) in [0.1f32, 0.5, 0.9, 0.97].map(|cutoff| (smooth(cutoff), 2. - 2. * cutoff)).into_iter()
                .chain([(Some(Cut { threshold: 0.9, nearest: true, repeat: [true; 2] }), 1.)]) {
                let levels = levels(base.clone(), 32, 32, Texels::Linear8, cut);
                for level in &levels[2..] {
                    for texel in level.chunks_exact(4) {
                        assert!((f32::from(texel[3]) / 255. - width / 4.).abs() < 0.003, "{cut:?} down {down}: {} instead of {}", texel[3], width * 255. / 4.);
                    }
                }
            }
        }
    }

    #[test]
    fn the_shown_share_is_the_bilinear_area() {
        // One opaque texel shows 4 (1 - t + t ln t) of a texel, a block of 2 x 2 also its middle and four sides.
        for threshold in [0.3f32, 0.5, 0.75, 0.94, 0.99] {
            let corner = 1. - threshold + threshold * threshold.ln();
            for (size, area) in [(1, 4. * corner), (2, 1. + 4. * (1. - threshold) + 4. * corner)] {
                let alpha = |x: usize, y: usize| if (2..2 + size).contains(&x) && (2..2 + size).contains(&y) { 1. } else { 0. };
                let sum: f32 = (1..6).flat_map(|y| (1..6).map(move |x| (x, y))).map(|(x, y)| shown(std::array::from_fn(|j| std::array::from_fn(|i| alpha(x + i - 1, y + j - 1))), threshold)).sum();
                assert!((sum - area).abs() < 0.002 * area + 0.00001, "{size} texels at {threshold}: {sum} instead of {area}");
            }
        }
    }

    #[test]
    fn sixteen_bits_stay_sixteen_bits() {
        // The nearest half-float of this alpha is one half, which a cutoff of one half shows.
        let base: Vec<u8> = [40000u16, 20001, 3, 32767].repeat(16).into_iter().flat_map(u16::to_ne_bytes).collect();
        let kept = levels(base.clone(), 4, 4, Texels::Linear16, None);
        assert_eq!(kept, [base.clone()]);
        let cut = levels(base.clone(), 4, 4, Texels::Linear16, smooth(0.5));
        assert_eq!(cut[0], base);
        assert_eq!(cut[1][6..8], [0, 0]);
        let shown = levels(base.clone(), 4, 4, Texels::Linear16, smooth(32767. / 65535.));
        assert_eq!(shown[1][..8], [40000u16, 20001, 3, 65535].map(u16::to_ne_bytes).concat());
    }

    #[test]
    fn a_cut_out_keeps_the_share_that_shows() {
        // Bars with soft edges, where the mean alpha is a quarter at every cutoff.
        let alpha = |x: usize| [0u8, 0, 51, 204, 204, 51, 0, 0][x % 8];
        let base: Vec<u8> = (0..32 * 32).flat_map(|i| {
            let alpha = alpha(i % 32);
            if alpha == 0 { [0; 4] } else { [200, 100, 50, alpha] }
        }).collect();
        // Where a bilinear read crosses the cutoff, counted from the middle of the bar.
        for (cutoff, half_width) in [(0.1f32, 2.), (0.5, 1.), (0.75, 0.583)] {
            let levels = levels(base.clone(), 32, 32, Texels::Linear8, smooth(cutoff));
            assert_eq!(levels[0].chunks_exact(4).map(|texel| texel[3]).collect::<Vec<_>>(), base.chunks_exact(4).map(|texel| texel[3]).collect::<Vec<_>>());
            for level in &levels[1..] {
                assert!(level.chunks_exact(4).all(|texel| texel[..3] == [200, 100, 50]), "cutoff {cutoff} changes the colour");
                let share = level.chunks_exact(4).map(|texel| f32::from(texel[3]) / 255.).sum::<f32>() / (level.len() / 4) as f32;
                assert!((share - half_width / 4.).abs() < 0.004, "cutoff {cutoff}: {share} instead of {}", half_width / 4.);
            }
        }
        // Evenly covered or evenly clear images are cut too.
        let mip = |alpha| levels([9, 8, 7, alpha].repeat(16), 4, 4, Texels::Srgb8, smooth(0.5))[1][3];
        assert_eq!([mip(200), mip(100)], [255, 0]);
    }

    #[test]
    fn even_opacity_keeps_the_plain_mean() {
        assert_eq!(levels([9, 8, 7, 255].repeat(16), 4, 4, Texels::Srgb8, None).len(), 1);
        assert_eq!(levels([9, 8, 7, 0].repeat(16), 4, 4, Texels::Srgb8, None).len(), 1);
    }
}
