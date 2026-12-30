//! Scene image files, read and decoded by several threads ahead of the
//! installer, which uploads them one after another.
use super::*;
use crate::constants::{TEXTURE_READ_AHEAD_BYTES, TEXTURE_READ_AHEAD_THREADS};
use std::sync::{Arc, Condvar, Mutex};

/// One authored use of an image file.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct Request {
    pub path: PathBuf,
    pub srgb: bool,
    pub normal: bool,
    pub color_space: Option<::vork_scene::v2::ColorSpace>,
}

/// The block texture an image becomes, from its header alone.
pub(super) struct BlockProbe {
    pub width: u32,
    pub height: u32,
    pub has_alpha: bool,
    pub plan: Option<compressed_textures::Plan>,
}

/// A file as read, with its pixels where they were decoded ahead.
pub(super) struct File {
    pub name: PathBuf,
    pub key: blake3::Hash,
    pub ies: bool,
    pub block: Option<BlockProbe>,
    color_space: Option<::vork_scene::v2::ColorSpace>,
    srgb: bool,
    bytes: Vec<u8>,
    decoded_bytes: usize,
    ahead: Option<(Result<Image>, crate::warnings::Notices)>,
}

/// Everything that reading needs, apart from the renderer.
#[derive(Clone)]
pub(super) struct Reader {
    pub files: crate::asset_revision::SourceFiles,
    pub cache: disk_cache::Store,
    pub codec: compressed_textures::Codec,
    pub max_side: u32,
    pub resident: Option<Arc<ResidentViews>>,
}

impl Reader {
    /// Read and identify a file. `None`: there is no such file.
    pub(super) fn open(&self, request: &Request) -> Result<Option<File>> {
        let Request {
            path,
            srgb,
            color_space,
            normal,
        } = request;
        let ies = path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("ies"));
        let file = self.files.source(path);
        let name = file.name.clone();
        let bytes = match file.read() {
            Ok(bytes) => bytes,
            Err(error) if !ies && error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => {
                return Err(error).with_context(|| {
                    format!(
                        "read image {}; restore the file or correct its path",
                        name.display()
                    )
                });
            }
        };
        let mut key = blake3::Hasher::new();
        if ies {
            key.update(b"ies-cycles-linear-v1");
        }
        key.update(&bytes);
        key.update(&serde_json::to_vec(&(srgb, color_space))?);
        key.update(name.extension().unwrap_or_default().as_encoded_bytes());
        let key = key.finalize();
        let mut decoded_bytes = 0;
        let mut block = None;
        if !ies
            && let Ok(format) = vork_std::hdr::file_format(&name, &bytes)
            && let Ok((width, height, color)) =
                crate::texture_source::header(format, &bytes, self.max_side)
        {
            // Four channels go to the GPU, whatever the file has.
            let texel = 4 * usize::from(color.bytes_per_pixel() / color.channel_count());
            decoded_bytes = width as usize * height as usize * texel;
            // Block compression would quantize 16-bit integer and float channels.
            if matches!(
                color,
                image::ColorType::L8
                    | image::ColorType::La8
                    | image::ColorType::Rgb8
                    | image::ColorType::Rgba8
            ) {
                // Authored images always preserve alpha.
                let usage = if *normal { ImageAlpha::Normal } else { ImageAlpha::Data };
                let plan = self.codec.plan(key, *srgb, usage, width, height);
                block = Some(BlockProbe {
                    width,
                    height,
                    has_alpha: matches!(color, image::ColorType::La8 | image::ColorType::Rgba8),
                    plan,
                });
            }
        }
        Ok(Some(File {
            name,
            key,
            ies,
            block,
            color_space: *color_space,
            srgb: *srgb,
            bytes,
            decoded_bytes,
            ahead: None,
        }))
    }

    fn decode(&self, file: &File) -> Result<Image> {
        use crate::texture_source::ColourPixels;
        let png16 = crate::texture_source::png16_header(&file.bytes);
        let path = self.cache.path(
            "native-decoded-texture",
            if png16 { 6 } else { 5 },
            file.key,
        );
        let (data, prepared_half) = if let Some(cached) = read_prepared_decoded(&path) {
            cached
        } else {
            let decoded = crate::texture_source::decode_material(
                &file.name,
                &file.bytes,
                self.max_side,
                file.color_space,
                crate::texture_source::upload(file.srgb),
            )
            .map_err(|error| {
                crate::texture_source::decode_context(error, "decode image", &file.name)
            })?;
            let decoded = match decoded {
                ColourPixels::Raster(raster) => (decoded_data(raster)?, false),
                ColourPixels::MaterialHalf {
                    width,
                    height,
                    pixels,
                } => {
                    let format = gltf::image::Format::R16G16B16A16;
                    (
                        gltf::image::Data {
                            width,
                            height,
                            format,
                            pixels,
                        },
                        true,
                    )
                }
            };
            // A compressed upload persists all its levels. Avoid writing a
            // second full-resolution copy that competes with those levels.
            if file.block.as_ref().is_none_or(|block| block.plan.is_none()) {
                let _ = write_prepared_decoded(&path, &decoded.0, decoded.1);
            }
            decoded
        };
        Ok(Image {
            prepared_half,
            ..Image::from(data)
        })
    }

    /// The file's pixels, decoded here unless they already were.
    pub(super) fn pixels(&self, file: &mut File) -> Result<Image> {
        match file.ahead.take() {
            Some((image, notices)) => {
                notices.replay();
                image
            }
            None => self.decode(file),
        }
    }
}

enum Slot {
    Queued,
    Running,
    /// The file, and the bytes of memory it holds.
    Done(Result<Option<File>>, usize),
}

#[derive(Default)]
struct State {
    queue: std::collections::VecDeque<Request>,
    slots: std::collections::HashMap<Request, Slot>,
    // Reserve in request order. A large image can otherwise wait indefinitely
    // while smaller images behind it consume each newly freed slice of memory.
    opening: std::collections::VecDeque<Request>,
    held: usize,
    /// What the installer waits for. It passes the memory bound, or the images
    /// that fill it, asked for later, would block both sides for good.
    wanted: Option<Request>,
    stopped: bool,
}

struct Shared {
    reader: Reader,
    bound: usize,
    state: Mutex<State>,
    changed: Condvar,
}

impl Shared {
    fn work(&self) {
        while let Some(request) = self.next() {
            let mut held = 0;
            let file = crate::failure::contain("the image reader", || {
                let Some(mut file) = self.reader.open(&request)? else {
                    return Ok(None);
                };
                let resident = self.reader.resident.as_ref().is_some_and(|views| {
                    views.contains_key(&(file.key, file.srgb, if request.normal { ImageAlpha::Normal } else { ImageAlpha::Data }))
                });
                let prepare = file.decoded_bytes != 0 && !resident;
                let plan = file.block.as_mut().and_then(|block| block.plan.as_mut());
                let cached = plan.and_then(|plan| plan.cached_size().map(|size| (plan, size)));
                // Charge the mapping before faulting in any pages. On a stale
                // or corrupt hit leave the normal installer fallback in charge.
                held = file.bytes.len() + if prepare {
                    cached.as_ref().map_or(file.decoded_bytes, |(_, size)| *size)
                } else { 0 };
                if !self.reserve(&request, held) {
                    held = 0;
                    return Ok(None);
                }
                if let Some((plan, _)) = cached.filter(|_| prepare) {
                    plan.read_ahead();
                } else if prepare {
                    let (image, notices) = crate::warnings::Notices::defer(|| {
                        self.reader.decode(&file).and_then(Image::into_rgba)
                    });
                    file.ahead = Some((image, notices));
                }
                Ok(Some(file))
            });
            let mut state = self.state.lock().unwrap();
            // A missing or failed file never reached reserve.
            state.opening.retain(|pending| pending != &request);
            state.slots.insert(request, Slot::Done(file, held));
            self.changed.notify_all();
        }
    }

    fn next(&self) -> Option<Request> {
        let mut state = self.state.lock().unwrap();
        while !state.stopped
            && let Some(request) = state.queue.pop_front()
        {
            // The installer takes a request that no thread has begun yet.
            if let Some(slot @ Slot::Queued) = state.slots.get_mut(&request) {
                *slot = Slot::Running;
                state.opening.push_back(request.clone());
                return Some(request);
            }
        }
        None
    }

    fn reserve(&self, request: &Request, bytes: usize) -> bool {
        let mut state = self
            .changed
            .wait_while(self.state.lock().unwrap(), |state| {
                !state.stopped
                    && state.wanted.as_ref() != Some(request)
                    && (state.opening.front() != Some(request)
                        || (state.held != 0 && state.held + bytes > self.bound))
            })
            .unwrap();
        if state.stopped {
            return false;
        }
        state.opening.retain(|pending| pending != request);
        state.held += bytes;
        self.changed.notify_all();
        true
    }
}

/// Threads that read a scene's images in the order the installer will ask.
pub(super) struct Ahead {
    shared: Arc<Shared>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl Ahead {
    pub(super) fn new(reader: Reader, requests: Vec<Request>) -> Self {
        Self::bounded(reader, requests, TEXTURE_READ_AHEAD_BYTES)
    }

    fn bounded(reader: Reader, requests: Vec<Request>, bound: usize) -> Self {
        let mut state = State::default();
        for request in requests {
            if state.slots.insert(request.clone(), Slot::Queued).is_none() {
                state.queue.push_back(request);
            }
        }
        let threads = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(TEXTURE_READ_AHEAD_THREADS)
            .min(state.queue.len());
        let state = Mutex::new(state);
        let shared = Arc::new(Shared {
            reader,
            bound,
            state,
            changed: Condvar::new(),
        });
        let threads = (0..threads)
            .map(|_| {
                let shared = shared.clone();
                let warnings = crate::warnings::Collector::current();
                std::thread::spawn(move || {
                    let _scope = warnings.as_ref().map(|collector| collector.enter());
                    shared.work();
                })
            })
            .collect();
        Self { shared, threads }
    }

    /// The file, once a thread has it. `None`: no thread has begun it, and
    /// none will.
    pub(super) fn take(&self, request: &Request) -> Option<Result<Option<File>>> {
        let mut state = self.shared.state.lock().unwrap();
        if let Slot::Queued = state.slots.get(request)? {
            state.slots.remove(request);
            return None;
        }
        state.wanted = Some(request.clone());
        self.shared.changed.notify_all();
        let mut state = self
            .shared
            .changed
            .wait_while(state, |state| {
                matches!(state.slots.get(request), Some(Slot::Running))
            })
            .unwrap();
        state.wanted = None;
        let Some(Slot::Done(file, held)) = state.slots.remove(request) else {
            return None;
        };
        state.held -= held;
        self.shared.changed.notify_all();
        Some(file)
    }
}

impl Drop for Ahead {
    fn drop(&mut self) {
        self.shared.state.lock().unwrap().stopped = true;
        self.shared.changed.notify_all();
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reader(cache: &Path) -> Reader {
        Reader {
            files: Default::default(),
            cache: disk_cache::Store::for_test(cache.to_path_buf()),
            codec: compressed_textures::Codec::none(disk_cache::Store::for_test(
                cache.to_path_buf(),
            )),
            max_side: 8192,
            resident: None,
        }
    }

    fn requests(dir: &Path) -> Vec<Request> {
        (0..24u8)
            .map(|index| {
                let path = dir.join(format!("{index}.png"));
                image::RgbImage::from_pixel(16 + u32::from(index), 8, image::Rgb([index, 1, 2]))
                    .save(&path)
                    .unwrap();
                Request {
                    path,
                    srgb: true,
                    normal: false,
                    color_space: None,
                }
            })
            .collect()
    }

    #[test]
    fn worker_prepares_pixels_before_installation() {
        let dir = tempfile::tempdir().unwrap();
        let requests = requests(dir.path());
        let ahead = Ahead::new(reader(dir.path()), requests.clone());
        let state = ahead.shared.state.lock().unwrap();
        let (state, _) = ahead
            .shared
            .changed
            .wait_timeout_while(state, std::time::Duration::from_secs(10), |state| {
                !matches!(state.slots.get(&requests[0]), Some(Slot::Done(..)))
            })
            .unwrap();
        drop(state);
        let mut file = ahead.take(&requests[0]).unwrap().unwrap().unwrap();
        let (image, _) = file.ahead.take().unwrap();
        assert_eq!(
            image.unwrap().rgba().unwrap().2,
            [0, 1, 2, 255].repeat(16 * 8)
        );
    }

    /// Whatever the order of asking and however little memory there is, every
    /// image arrives with its own pixels, and the installer never waits for good.
    #[test]
    fn every_order_and_bound_gives_the_same_images() {
        let dir = tempfile::tempdir().unwrap();
        let requests = requests(dir.path());
        for bound in [1, 1000, usize::MAX] {
            for reversed in [false, true] {
                let cache = tempfile::tempdir().unwrap();
                let reader = reader(cache.path());
                let ahead = Ahead::bounded(reader.clone(), requests.clone(), bound);
                let mut order: Vec<_> = (0..requests.len()).collect();
                if reversed {
                    order.reverse();
                }
                for index in order {
                    let request = &requests[index];
                    let opened = ahead.take(request).unwrap_or_else(|| reader.open(request));
                    let mut file = opened.unwrap().unwrap();
                    let image = reader.pixels(&mut file).unwrap();
                    let (width, height, rgba) = image.rgba().unwrap();
                    assert_eq!((width, height), (16 + index as u32, 8));
                    assert_eq!(rgba.len(), width as usize * 8 * 4);
                    assert!(rgba.chunks_exact(4).all(|p| p == [index as u8, 1, 2, 255]));
                }
                assert_eq!(ahead.shared.state.lock().unwrap().held, 0);
            }
        }
    }

    /// A broken or missing file is an error, or a warning, only for who asks.
    #[test]
    fn failures_wait_for_their_image() {
        let dir = tempfile::tempdir().unwrap();
        let mut requests = requests(dir.path());
        std::fs::write(&requests[1].path, b"not an image").unwrap();
        std::fs::remove_file(&requests[2].path).unwrap();
        let reader = reader(dir.path());
        let ahead = Ahead::new(reader.clone(), std::mem::take(&mut requests));
        let open = |name: &str| {
            let request = Request {
                path: dir.path().join(name),
                srgb: true,
                normal: false,
                color_space: None,
            };
            ahead
                .take(&request)
                .unwrap_or_else(|| reader.open(&request))
        };
        assert!(reader.pixels(&mut open("0.png").unwrap().unwrap()).is_ok());
        let error = reader
            .pixels(&mut open("1.png").unwrap().unwrap())
            .err()
            .unwrap();
        assert!(format!("{error:#}").contains("1.png"), "{error:#}");
        assert!(open("2.png").unwrap().is_none());
    }

    /// Dropping it early ends threads that wait for memory.
    #[test]
    fn stops_with_images_left() {
        let dir = tempfile::tempdir().unwrap();
        drop(Ahead::bounded(reader(dir.path()), requests(dir.path()), 1));
    }
}
