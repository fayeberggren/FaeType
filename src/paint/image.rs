//! The images a picture draws: pixels drawn for it beforehand, or parts of
//! encoded images, which decode once a fill draws them ([`Images`]).

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use super::{MEMORY, Op, Paint};
use crate::image::part::Part;
use crate::image::{Encoded, MAX_WORK, Size, Work};

/// The bytes of images a picture drawn at `size` may take beside
/// [`MEMORY`]: 16 s² for s its [`crate::raster::work_size`], at most 256 MiB,
/// what images that cover the picture once take, each at just over half its
/// size, below which they reduce ([`crate::image::part`]). O(1).
pub fn image_memory(size: f32) -> u64 {
    16 * crate::raster::work_size(size).pow(2)
}

/// The most bytes that one image may take in a picture drawn at `size`, or all
/// those drawn beforehand together: [`image_memory`], and all of [`MEMORY`]
/// but an eighth, which is left to the layers. O(1).
pub fn max_image(size: f32) -> u64 {
    image_memory(size) + MEMORY / 8 * 7
}

/// An image to draw: straight sRGB-encoded RGBA8, as the decoders'
/// [`Form::Straight`](crate::image::Form::Straight) writes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    size: Size,
    source: Source,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Source {
    Pixels(Vec<u8>),
    Encoded(Arc<Encoded>, Part),
}

impl Image {
    /// `None` unless `pixels` holds `width` × `height` RGBA8 pixels.
    pub fn new(width: u32, height: u32, pixels: Vec<u8>) -> Option<Image> {
        let size = Size { width, height };
        let fits = pixels.len() as u64 == u64::from(width) * u64::from(height) * 4;
        fits.then_some(Image {
            size,
            source: Source::Pixels(pixels),
        })
    }

    /// `part` of `encoded`, which draws nothing where that fails to decode.
    /// O(1).
    pub fn encoded(encoded: Arc<Encoded>, part: Part) -> Image {
        Image {
            size: part.size,
            source: Source::Encoded(encoded, part),
        }
    }

    pub fn size(&self) -> Size {
        self.size
    }

    fn bytes(&self) -> u64 {
        self.size.bytes() as u64
    }

    /// The bytes of each row from `top` down, from the pixel `left` on; none
    /// of an encoded one's. O(1), and for each row.
    pub(crate) fn rows_mut(&mut self, [left, top]: [usize; 2]) -> impl Iterator<Item = &mut [u8]> {
        let pixels = match &mut self.source {
            Source::Pixels(pixels) => &mut pixels[..],
            Source::Encoded(..) => &mut [],
        };
        let rows = pixels.chunks_exact_mut(4 * self.size.width.max(1) as usize);
        rows.skip(top).map(move |row| &mut row[4 * left..])
    }
}

/// The encoded images decoded for a picture, each once a fill draws it, and
/// held for the next that does until others need the room.
#[derive(Debug)]
pub struct Images {
    /// The reading and decoding work they may take.
    pub work: Work,
    /// Those tried, by address, which holding them reserves, with their
    /// pixels, none for one that failed.
    tried: BTreeMap<*const Image, (Arc<Image>, Option<Vec<u8>>)>,
    /// Those with pixels, the first decoded first, and their bytes.
    held: VecDeque<*const Image>,
    bytes: u64,
}

impl Default for Images {
    /// Images that may take [`MAX_WORK`].
    fn default() -> Images {
        Images::new(Work::new(MAX_WORK))
    }
}

impl Images {
    /// None yet, for a picture whose images may take `work`.
    pub fn new(work: Work) -> Images {
        Images {
            work,
            tried: BTreeMap::new(),
            held: VecDeque::new(),
            bytes: 0,
        }
    }

    /// Drops those decoded first until the rest take at most `bytes`. O(log n)
    /// for each it drops, for n tried.
    pub(super) fn keep(&mut self, bytes: u64) {
        while self.bytes > bytes
            && let Some(first) = self.held.pop_front()
        {
            let dropped = self.tried.remove(&first);
            self.bytes -= dropped.map_or(0, |(image, _)| image.bytes());
        }
    }

    /// The pixels of `image`, `None` when it passes `room` bytes or fails to
    /// decode, which it is tried once for. Before it decodes, others are
    /// dropped until all held fit in `room` with it. O(log n) for n tried, and
    /// as for [`Self::keep`] and [`Encoded::decode`] unless it is held.
    pub(super) fn pixels<'a>(&'a mut self, image: &'a Arc<Image>, room: u64) -> Option<&'a [u8]> {
        let (encoded, part) = match &image.source {
            Source::Pixels(pixels) => return Some(pixels),
            Source::Encoded(encoded, part) => (encoded, part),
        };
        if image.bytes() > room {
            return None;
        }
        let key = Arc::as_ptr(image);
        if !self.tried.contains_key(&key) {
            self.keep(room - image.bytes());
            let pixels = encoded.decode(part, &mut self.work);
            if pixels.is_some() {
                self.held.push_back(key);
                self.bytes += image.bytes();
            }
            self.tried.insert(key, (image.clone(), pixels));
        }
        self.tried[&key].1.as_deref()
    }
}

/// The bytes of the distinct images that ops draw.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Bytes {
    /// Of those with pixels at hand.
    pub drawn: u64,
    /// Of the encoded ones, together and of the largest.
    pub encoded: u64,
    pub largest: u64,
}

impl Bytes {
    /// Those of `ops`. O(n log n) for n image paints.
    pub fn of(ops: &[Op]) -> Bytes {
        let image = |op| match op {
            &Op::Fill {
                paint: Paint::Image(ref paint),
                ..
            } => Some(&paint.image),
            _ => None,
        };
        let mut images: Vec<&Arc<Image>> = ops.iter().filter_map(image).collect();
        images.sort_by_key(|image| Arc::as_ptr(image));
        images.dedup_by(|a, b| Arc::ptr_eq(a, b));
        let mut all = Bytes::default();
        for image in images {
            let bytes = image.bytes();
            match image.source {
                Source::Pixels(_) => all.drawn += bytes,
                Source::Encoded(..) => {
                    all.encoded += bytes;
                    all.largest = all.largest.max(bytes);
                }
            }
        }
        all
    }
}
