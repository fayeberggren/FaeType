//! Images the atlas keeps beside its pages (`docs/design.md`, Atlas):
//! pictures and `EBDT` bitmaps past an entry's size, or drawn while every
//! page of their kind was full and used, held by their keys so that a
//! later frame draws them without rendering them again, within
//! [`IMAGE_BUDGET`] bytes, each image charged its pixels and
//! [`IMAGE_OVERHEAD`]. Room for an image is made by dropping the least
//! recently used images that the frame being built has not used; an image
//! that does not fit beside the images this frame used, that passes the
//! budget alone, or that has no pixels, is drawn and not kept. A key whose
//! home in the lookup table is crowded by [`crate::lookup::PROBES`] others
//! makes the table forget one of them, whichever frame used it.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use super::{Key, Kind};
use crate::lookup::Table;
use crate::paint::{Affine, Color};
use crate::raster::Raster;
use crate::svg::{Error, SvgDocument};

/// The bytes the kept images may be charged: 64 MiB, the pixels of the
/// largest image the paint pipeline makes (4.096 × 4.096 RGBA8), so that
/// any one picture can be kept, and as much as the pipeline lets one
/// picture's layers and images take while it draws. It holds the pictures
/// of a whole 3.840 × 2.160 screen twice over, and is two thirds of the
/// atlas's 96 MiB of pages.
pub const IMAGE_BUDGET: u64 = 64 << 20;

/// What each kept image is charged beside its pixels: its key, its place
/// in the lookup table, whose buckets are at most half full, and in the
/// order of use, and the image's own allocation, a few hundred bytes,
/// rounded up, so the budget bounds the memory of many small images too.
pub const IMAGE_OVERHEAD: u64 = 512;

/// Pixels drawn as an image of their own: `width` × `height` texels of
/// `kind`, rows from the top, R8 coverage or RGBA8 colour in the atlas
/// encoding, from `origin` pixels right of and below the point they are
/// drawn at, for a glyph its pen's whole pixel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub kind: Kind,
    pub width: u32,
    pub height: u32,
    pub origin: [i32; 2],
    pub pixels: Vec<u8>,
}

impl Image {
    /// The bytes keeping it is charged. O(1).
    fn charge(&self) -> u64 {
        self.pixels.len() as u64 + IMAGE_OVERHEAD
    }
}

impl SvgDocument {
    /// [`SvgDocument::render`]'s picture in the form an atlas keeps in the
    /// fewest bytes. Where all it paints has one colour, as in most line
    /// icons, that is its coverage, and the colour, opaque, comes with it:
    /// the coverage drawn in it, as a letter is in the text's, gives the
    /// picture, and drawn in another colour the picture in that. Otherwise it
    /// is the picture, and no colour. What draws outside `area` counts too,
    /// but not what is too small to draw, so another size may give another
    /// answer. `currentColor` is black where the document gives no `color`.
    /// O(as for `render`).
    pub fn image(&self, transform: &Affine, area: Raster) -> Result<(Image, Option<Color>), Error> {
        let (pixels, color) = self.compact(transform, area)?;
        let image = Image {
            kind: match color {
                Some(_) => Kind::Coverage,
                None => Kind::Color,
            },
            width: area.width,
            height: area.height,
            origin: [area.x, area.y],
            pixels,
        };
        Ok((image, color))
    }
}

/// A kept image, its key, and when it was last used: the frame and a
/// sequence number, which orders it among the kept images.
struct Held {
    key: Key,
    image: Arc<Image>,
    used: (u64, u64),
}

/// The kept images and their order of use.
pub(super) struct Images {
    /// The images, by their keys' hashes.
    held: Table<Held>,
    /// Each kept image's hash by when it was last used, oldest first.
    order: BTreeMap<(u64, u64), u64>,
    /// The next use's sequence number.
    next: u64,
    /// The bytes the kept images are charged.
    bytes: u64,
    /// The latest frame that used an image, and the bytes of the images it
    /// used.
    latest: (u64, u64),
    /// The most bytes the kept images may be charged, [`IMAGE_BUDGET`] but
    /// in tests.
    pub(super) budget: u64,
}

impl Default for Images {
    fn default() -> Images {
        Images {
            held: Table::default(),
            order: BTreeMap::new(),
            next: 0,
            bytes: 0,
            latest: (0, 0),
            budget: IMAGE_BUDGET,
        }
    }
}

/// Its counts only, as the atlas's table leaves out its hashes, which
/// would tell which keys collide.
impl fmt::Debug for Images {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Images")
            .field("len", &self.order.len())
            .field("bytes", &self.bytes)
            .field("budget", &self.budget)
            .finish()
    }
}

impl Images {
    /// The bytes of the images `frame`, the latest frame, used. O(1).
    fn used_by(&mut self, frame: u64) -> &mut u64 {
        if self.latest.0 != frame {
            self.latest = (frame, 0);
        }
        &mut self.latest.1
    }

    /// Takes `held`, which the table holds no longer, out of the order and
    /// the counts. O(log n) for n images kept.
    fn uncount(&mut self, held: &Held) {
        let charge = held.image.charge();
        self.order.remove(&held.used);
        self.bytes -= charge;
        if held.used.0 == self.latest.0 {
            self.latest.1 -= charge;
        }
    }

    /// The image kept for `key`, of hash `hash`, marked used in `frame`.
    /// O(k + log n) for comparing the key with each of the boundedly many
    /// images of its hash, and n images kept.
    pub(super) fn find(&mut self, hash: u64, key: &Key, frame: u64) -> Option<Arc<Image>> {
        let held = self.held.find_mut(hash, |held| held.key == *key)?;
        let image = held.image.clone();
        if held.used.0 != frame {
            self.order.remove(&held.used);
            held.used = (frame, self.next);
            self.order.insert(held.used, hash);
            self.next += 1;
            *self.used_by(frame) += image.charge();
        }
        Some(image)
    }

    /// `image`, kept as `key`'s, of hash `hash`, used in `frame`, the
    /// latest frame, in place of any image kept for `key`: when it has
    /// pixels and the images used in `frame` leave it room within the
    /// budget, after dropping the least recently used of the others until
    /// it fits; else not kept. O(k + (d + 1) log n) amortised for comparing
    /// keys as for [`Images::find`], d images dropped, and n kept.
    pub(super) fn insert(&mut self, hash: u64, key: Key, image: Image, frame: u64) -> Arc<Image> {
        let image = Arc::new(image);
        self.remove(hash, &key);
        let charge = image.charge();
        if image.pixels.is_empty() || *self.used_by(frame) + charge > self.budget {
            return image;
        }
        // This frame's images and the new one fit together, so each image
        // dropped is an earlier frame's.
        while self.bytes + charge > self.budget
            && let Some((used, hash)) = self.order.pop_first()
        {
            if let Some(oldest) = self.held.remove(hash, |held| held.used == used) {
                self.uncount(&oldest);
            }
        }
        let held = Held {
            key,
            image: image.clone(),
            used: (frame, self.next),
        };
        self.next += 1;
        self.bytes += charge;
        *self.used_by(frame) += charge;
        self.order.insert(held.used, hash);
        // A home crowded past the table's window forgets an image.
        if let Some(dropped) = self.held.insert(hash, held) {
            self.uncount(&dropped);
        }
        image
    }

    /// Stops keeping the image of `key`, of hash `hash`, and returns it.
    /// O(k + log n) as for [`Images::find`].
    pub(super) fn remove(&mut self, hash: u64, key: &Key) -> Option<Arc<Image>> {
        let held = self.held.remove(hash, |held| held.key == *key)?;
        self.uncount(&held);
        Some(held.image)
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.order.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lookup::PROBES;

    fn image(side: u32) -> Image {
        Image {
            kind: Kind::Color,
            width: side,
            height: side,
            origin: [0, 0],
            pixels: vec![7; (side * side * 4) as usize],
        }
    }

    /// The charges of the images the order names, which `bytes` must equal.
    /// O(n).
    fn ordered(images: &Images) -> u64 {
        let named = |(&used, &hash)| images.held.find(hash, |held| held.used == used);
        let charge = |held: Option<&Held>| held.unwrap().image.charge();
        images.order.iter().map(named).map(charge).sum()
    }

    /// Images whose keys all share one hash, as an adversary's would: the
    /// table keeps a bounded number, and the charges and the order count
    /// exactly the ones it keeps.
    #[test]
    fn counts_what_a_crowded_table_keeps() {
        let mut images = Images::default();
        for id in 0..100 {
            images.insert(0, Key::Picture(id), image(4), 1);
            assert_eq!(images.bytes, ordered(&images));
            assert_eq!(images.latest, (1, images.bytes));
        }
        assert!(images.len() <= PROBES);
        assert_eq!(images.len(), images.held.len());
        assert_eq!(images.bytes, images.len() as u64 * image(4).charge());
        let kept = (0..100)
            .filter(|&id| images.find(0, &Key::Picture(id), 1).is_some())
            .count();
        assert_eq!(kept, images.len());
    }

    /// An image without pixels is not kept, and one found again in a later
    /// frame counts toward that frame.
    #[test]
    fn keeps_no_empty_image_and_counts_each_frame_s_use() {
        let mut images = Images::default();
        images.insert(1, Key::Picture(1), image(0), 1);
        assert_eq!((images.len(), images.bytes), (0, 0));
        images.insert(2, Key::Picture(2), image(8), 1);
        let charge = image(8).charge();
        assert_eq!(images.latest, (1, charge));
        assert!(images.find(2, &Key::Picture(2), 2).is_some());
        assert_eq!(images.latest, (2, charge));
        assert!(images.remove(2, &Key::Picture(2)).is_some());
        assert_eq!((images.bytes, images.latest), (0, (2, 0)));
    }
}
