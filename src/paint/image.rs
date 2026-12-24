//! The images a picture draws: those that ops of their own draw before it, and
//! parts of encoded images, which decode once a fill draws them ([`Images`]).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use super::{MEMORY, Op, Paint};
use crate::image::part::Part;
use crate::image::{Encoded, MAX_WORK, Size, Work};
use crate::raster::Raster;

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
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    size: Size,
    source: Source,
}

#[derive(Clone, Debug, PartialEq)]
enum Source {
    Drawn(Vec<Drawing>),
    Encoded(Arc<Encoded>, Part),
}

/// Ops that draw into an image, compositing in sRGB-encoded values.
#[derive(Clone, Debug, PartialEq)]
pub struct Drawing {
    pub ops: Vec<Op>,
    /// The device pixels they draw, each of these apart, and the image's column
    /// and row that the first pixel of it goes to, so that all of it lies in the
    /// image.
    pub parts: Vec<(Raster, [u32; 2])>,
}

impl Image {
    /// An image that `drawings` draw, one after another, each of its parts in
    /// place of what was there; clear where none draws. At most
    /// [`WIDEST`](super::WIDEST) pixels a side. O(1).
    pub fn drawn(width: u32, height: u32, drawings: Vec<Drawing>) -> Image {
        Image {
            size: Size { width, height },
            source: Source::Drawn(drawings),
        }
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

    pub(super) fn bytes(&self) -> u64 {
        self.size.bytes() as u64
    }

    /// What draws it, none for an encoded one. O(1).
    pub(super) fn drawings(&self) -> &[Drawing] {
        match &self.source {
            Source::Drawn(drawings) => drawings,
            Source::Encoded(..) => &[],
        }
    }
}

/// The pixels of a picture's images: of those drawn beforehand until all that
/// draws them has, and of the encoded ones, each decoded once a fill draws it
/// and held for the next that does until others need the room.
#[derive(Debug)]
pub struct Images {
    /// Those of the drawn ones, by address.
    pub(super) drawn: BTreeMap<*const Image, Vec<u8>>,
    /// The reading and decoding work the encoded ones may take.
    pub work: Work,
    /// The encoded ones tried, by address, which holding them reserves, with
    /// their pixels, none for one that failed.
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
            drawn: BTreeMap::new(),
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

    /// The pixels of `image`, `None` for an encoded one that passes `room` bytes
    /// or fails to decode, which it is tried once for. Before it decodes, others
    /// are dropped until all held fit in `room` with it. O(log n) for n images,
    /// and as for [`Self::keep`] and [`Encoded::decode`] unless it is held.
    pub(super) fn pixels(&mut self, image: &Arc<Image>, room: u64) -> Option<&[u8]> {
        let key = Arc::as_ptr(image);
        let Source::Encoded(encoded, part) = &image.source else {
            return self.drawn.get(&key).map(Vec::as_slice);
        };
        if image.bytes() > room {
            return None;
        }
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

/// The distinct images that `ops` draw, in order. O(n log n) for n image
/// paints.
fn distinct(ops: &[Op]) -> impl Iterator<Item = &Arc<Image>> {
    let mut seen = BTreeSet::new();
    let image = |op| match op {
        &Op::Fill {
            paint: Paint::Image(ref paint),
            ..
        } => Some(&paint.image),
        _ => None,
    };
    let images = ops.iter().filter_map(image);
    images.filter(move |image| seen.insert(Arc::as_ptr(image)))
}

/// Those of them that are drawn beforehand. O(as for [`distinct`]).
pub(super) fn drawn(ops: &[Op]) -> impl Iterator<Item = &Arc<Image>> {
    distinct(ops).filter(|image| matches!(image.source, Source::Drawn(_)))
}

/// The bytes of the encoded images that ops draw, decoded: together, and of the
/// largest.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Bytes {
    pub all: u64,
    pub largest: u64,
}

impl Bytes {
    /// Those of `ops`. O(as for [`distinct`]).
    pub fn encoded(ops: &[Op]) -> Bytes {
        let mut bytes = Bytes::default();
        for image in distinct(ops) {
            if let Source::Encoded(..) = image.source {
                bytes.all += image.bytes();
                bytes.largest = bytes.largest.max(image.bytes());
            }
        }
        bytes
    }
}
