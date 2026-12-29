//! Glyphs drawn through the atlas into pages this test keeps on the CPU:
//! every colour format, `EBDT` bitmaps, and outlines against their direct
//! renders, keys kept apart, fallbacks, pictures and outlines larger than
//! an entry, images kept beside the pages and their budget, and eviction
//! around the entries a frame draws.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::Arc;

use super::*;
use crate::atlas::{MAX_ENTRY, PAGE_HEIGHT, PAGE_WIDTH, Slot};
use crate::bitmap::tests::{cbdt_face, format17, sbix_face, small, solid, strikes, variable};
use crate::color::tests::{P, colr, cpal, face as color_face, face_of, svg_table};
use crate::outline::glyf::tests::simple_glyph;
use crate::tables::tests::Bytes;

thread_local! {
    /// The colour presentations [`GlyphCache::glyph`] has rendered on this
    /// thread.
    pub(super) static RENDERS: Cell<usize> = const { Cell::new(0) };
    /// The outlines [`GlyphCache::outline`] has tried on this thread.
    pub(super) static RASTERS: Cell<usize> = const { Cell::new(0) };
}

fn renders() -> usize {
    RENDERS.with(Cell::get)
}

/// What a glyph shows: texels of `kind`, `width` × `height`, rows from the
/// top, from `origin` pixels off the pen's whole pixel, and the entry they
/// lie in, if any.
#[derive(Debug, PartialEq, Eq)]
struct Shown {
    kind: Kind,
    origin: [i32; 2],
    width: u32,
    height: u32,
    texels: Vec<u8>,
    slot: Option<Slot>,
}

impl Shown {
    /// Itself without its entry, to compare with a direct render.
    fn pixels(mut self) -> Shown {
        self.slot = None;
        self
    }
}

fn bytes(kind: Kind) -> usize {
    match kind {
        Kind::Coverage => 1,
        Kind::Color => 4,
    }
}

/// The caller's side of an atlas: its pages' texels, of the rows that
/// entries take, filled as each draw asks, the pages it may add of each
/// kind, and what drawing takes.
struct Pages {
    atlas: GlyphCache,
    texels: Vec<Vec<u8>>,
    /// The pages of each kind the device makes before it refuses, and the
    /// rows it gives each.
    room: [usize; 2],
    rows: u32,
    /// The pages cleared since the frame began.
    cleared: Vec<usize>,
    scratch: Scratch,
}

impl Pages {
    fn new(room: [usize; 2]) -> Pages {
        Pages {
            atlas: GlyphCache::new(),
            texels: Vec::new(),
            room,
            rows: PAGE_HEIGHT,
            cleared: Vec::new(),
            scratch: Scratch::default(),
        }
    }

    fn begin_frame(&mut self) {
        self.atlas.begin_frame();
        self.cleared.clear();
    }

    /// `glyph` of `instance` drawn through the atlas in `style`, its
    /// outline drawn when it reports one, and what it shows. O(as for
    /// [`GlyphCache::glyph`] and [`GlyphCache::outline`], and the pixels
    /// it shows, plus a page's texels for each page added or cleared).
    fn draw(&mut self, instance: &FaceInstance, glyph: u16, style: &GlyphStyle) -> Option<Shown> {
        let (room, most) = (self.room, self.rows);
        let mut held = [0; 2];
        for page in 0..self.atlas.pages() {
            held[usize::from(self.atlas.kind(page) == Kind::Color)] += 1;
        }
        // Each page has the rows it was last asked for, and no more.
        let pages = &mut self.texels;
        let mut hold = |index: usize, kind: Kind, rows: u32| {
            if rows > most {
                return false;
            }
            if index == pages.len() {
                let of = usize::from(kind == Kind::Color);
                if held[of] == room[of] {
                    return false;
                }
                held[of] += 1;
                pages.push(Vec::new());
            }
            pages[index].resize((rows * PAGE_WIDTH) as usize * bytes(kind), 0);
            true
        };
        let atlas = &mut self.atlas;
        let drawn = match atlas.glyph(instance, glyph, style, &mut self.scratch, &mut hold) {
            Drawn::Outline(outline) => atlas.outline(&outline, &mut self.scratch, &mut hold),
            drawn => drawn,
        };
        for &page in self.atlas.cleared() {
            if !self.cleared.contains(&page) {
                self.texels[page].fill(0);
                self.cleared.push(page);
            }
        }
        match drawn {
            Drawn::Nothing => None,
            Drawn::Outline(_) => unreachable!("the outline was drawn"),
            Drawn::Entry(slot) => Some(self.read(slot)),
            Drawn::Upload { slot, pixels } => {
                self.write(slot, &pixels);
                Some(self.read(slot))
            }
            Drawn::Rasterise(slot) => {
                let shown = coverage(&mut self.scratch);
                assert_eq!(
                    [shown.width, shown.height],
                    [slot.width, slot.height].map(u32::from)
                );
                self.write(slot, &shown.texels);
                Some(self.read(slot))
            }
            Drawn::Strips(raster) => {
                assert_eq!(raster, self.scratch.figure().raster());
                Some(coverage(&mut self.scratch))
            }
            Drawn::Image(image) => Some(Shown {
                kind: image.kind,
                origin: image.origin,
                width: image.width,
                height: image.height,
                texels: image.pixels.clone(),
                slot: None,
            }),
        }
    }

    /// Copies `pixels` into `slot`. O(slot texels).
    fn write(&mut self, slot: Slot, pixels: &[u8]) {
        let size = bytes(self.atlas.kind(slot.page.into()));
        let row = slot.width as usize * size;
        assert_eq!(pixels.len(), row * slot.height as usize);
        for (y, line) in pixels.chunks(row).enumerate() {
            let at = ((slot.y as usize + y) * PAGE_WIDTH as usize + slot.x as usize) * size;
            self.texels[usize::from(slot.page)][at..at + row].copy_from_slice(line);
        }
    }

    /// The texels of `slot`, and the empty gutter around it. O(slot
    /// texels).
    fn read(&self, slot: Slot) -> Shown {
        let kind = self.atlas.kind(slot.page.into());
        let size = bytes(kind);
        let page = &self.texels[usize::from(slot.page)];
        let texel = |x: u16, y: u16| {
            let at = (y as usize * PAGE_WIDTH as usize + x as usize) * size;
            &page[at..at + size]
        };
        let mut texels = Vec::new();
        for y in slot.y..slot.y + slot.height {
            for x in slot.x..slot.x + slot.width {
                texels.extend_from_slice(texel(x, y));
            }
        }
        for x in slot.x - 1..=slot.x + slot.width {
            for y in [slot.y - 1, slot.y + slot.height] {
                assert!(texel(x, y).iter().all(|&v| v == 0), "a gutter texel");
            }
        }
        for y in slot.y..slot.y + slot.height {
            for x in [slot.x - 1, slot.x + slot.width] {
                assert!(texel(x, y).iter().all(|&v| v == 0), "a gutter texel");
            }
        }
        Shown {
            kind,
            origin: slot.origin,
            width: slot.width.into(),
            height: slot.height.into(),
            texels,
            slot: Some(slot),
        }
    }
}

/// A text colour the foreground paints take.
const FOREGROUND: Color = [0.2, 0.6, 0.9, 0.8];

/// `size` quarter pixels per em at `phase`, unfitted, palette 0, the test
/// foreground, embedded bitmaps on.
fn style(size: u32, phase: u8) -> GlyphStyle {
    GlyphStyle {
        size,
        phase,
        turned: false,
        fit: Mode::None,
        palette: 0,
        foreground: FOREGROUND,
        embedded_bitmap: EmbeddedBitmap::default(),
    }
}

/// The glyph's colour presentation drawn directly, as the atlas places it.
fn direct_color(instance: &FaceInstance, glyph: u16, style: &GlyphStyle) -> Option<Shown> {
    let offset = offset(style.phase);
    let color_style = color::Style {
        size: style.size as f32 / 4.0,
        phase: offset,
        palette: style.palette,
        foreground: style.foreground,
    };
    let shown = |origin, width, height, texels| Shown {
        kind: Kind::Color,
        origin,
        width,
        height,
        texels,
        slot: None,
    };
    match color::render(instance, glyph, &color_style, &mut Scratch::default()).unwrap() {
        Rendered::Picture(p) => Some(shown(
            [p.x, p.y],
            p.picture.width,
            p.picture.height,
            p.picture.pixels,
        )),
        Rendered::Bitmap(b) => Some(shown(
            [
                (offset[0] + b.left).round() as i32,
                (offset[1] - b.top).round() as i32,
            ],
            b.width,
            b.height,
            b.pixels,
        )),
        other => panic!("glyph {glyph} draws {other:?}"),
    }
}

/// The coverage of `scratch`'s figure. O(as for [`Scratch::fill`]).
fn coverage(scratch: &mut Scratch) -> Shown {
    let Raster {
        x,
        y,
        width,
        height,
    } = scratch.figure().raster();
    let mut texels = vec![0; (width * height) as usize];
    scratch.fill(&mut texels, width as usize);
    Shown {
        kind: Kind::Coverage,
        origin: [x, y],
        width,
        height,
        texels,
        slot: None,
    }
}

/// The glyph's outline coverage drawn directly.
fn direct_outline(instance: &FaceInstance, glyph: u16, style: &GlyphStyle) -> Option<Shown> {
    let size = style.size as f32 / 4.0;
    let offset = offset(style.phase);
    let scratch = &mut Scratch::default();
    instance.raster(glyph, size, offset, style.fit, scratch)?;
    Some(coverage(scratch))
}

/// Draws each glyph of `glyphs` at each size and phase twice, a frame
/// apart: the first draw fills a new entry, the second finds it, and both
/// show what `direct` draws; how many it drew. O(g × s) draws for g glyphs
/// and s sizes.
fn same_as_direct(
    instance: &FaceInstance,
    glyphs: &[u16],
    sizes: &[u32],
    direct: impl Fn(&FaceInstance, u16, &GlyphStyle) -> Option<Shown>,
) -> usize {
    let mut pages = Pages::new([8, 4]);
    let mut drawn = 0;
    for &glyph in glyphs {
        for &size in sizes {
            for phase in [0, 1, 6, 15] {
                let style = style(size, phase);
                let expected = direct(instance, glyph, &style)
                    .unwrap_or_else(|| panic!("glyph {glyph} draws at {size}"));
                pages.begin_frame();
                let first = pages.draw(instance, glyph, &style).unwrap();
                assert!(first.slot.is_some(), "glyph {glyph} at {size} in an entry");
                pages.begin_frame();
                let again = pages.draw(instance, glyph, &style).unwrap();
                assert_eq!(again.slot, first.slot);
                assert_eq!(first.pixels(), expected, "glyph {glyph} at {size}");
                assert_eq!(again.pixels(), expected);
                drawn += 1;
            }
        }
    }
    drawn
}

/// A face whose glyph 1 is a blue square of COLRv1, glyph 2 a half-em
/// square in the text colour at half alpha, and glyph 3 COLRv0's red
/// square under a half-transparent green one.
fn colr_face() -> FaceInstance {
    let table = colr(
        &[
            (1, P::Glyph(1, Box::new(P::Solid(2, 0x4000)))),
            (2, P::Glyph(2, Box::new(P::Solid(0xFFFF, 0x2000)))),
        ],
        &[],
        &[],
        &[(3, 0, 2)],
        &[(1, 0), (2, 1)],
    );
    color_face(&[(b"COLR", table), (b"CPAL", cpal())])
}

const SVG_GLYPHS: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg">
  <rect id="glyph1" x="0" y="-1000" width="1000" height="1000"
        fill="var(--color0, yellow)"/>
  <g id="glyph3">
    <rect x="0" y="-1000" width="500" height="1000" fill="currentColor"/>
    <circle cx="750" cy="-500" r="200" fill="var(--color1)"/>
  </g>
</svg>"##;

/// A face whose glyphs 1 and 3 are SVG documents' elements, glyph 3 in the
/// text colour, and whose glyph 2 has only its outline.
fn svg_face() -> FaceInstance {
    let svg = svg_table(&[(1, 1, SVG_GLYPHS), (3, 3, SVG_GLYPHS)]);
    color_face(&[(b"SVG ", svg), (b"CPAL", cpal())])
}

fn instance(face: crate::face::Face) -> FaceInstance {
    FaceInstance::new(Arc::new(face), &[])
}

/// A face whose glyph 1 is a CBDT strike's 4 × 4 red square at 20 px per
/// em, 1 px right of the pen and 3 px above the baseline.
fn cbdt() -> FaceInstance {
    let red = solid(4, 4, [255, 0, 0]);
    let strike = vec![variable(1, 17, vec![(1, format17(4, 4, 1, 3, 5, &red))])];
    instance(cbdt_face(vec![(20, 32, strike)]))
}

/// A face whose glyph 1 is an sbix strike's 4 × 4 green square at 20 px
/// per em, offset from its outline's lower left.
fn sbix() -> FaceInstance {
    let mut records = vec![None; 8];
    records[1] = Some(([3, -1], *b"png ", solid(4, 4, [0, 255, 0])));
    instance(sbix_face(1, &[(20, records)]))
}

/// A face whose glyph 2, a half-em square, is a 3 × 2 monochrome `EBDT`
/// bitmap at 12 px per em, and whose glyph 1, a square, has no bitmap.
fn ebdt() -> FaceInstance {
    let mut two = Bytes::default();
    small(&mut two, 3, 2, 1, 2, 4);
    two.u8(0b1010_0000).u8(0b0100_0000);
    let strike = vec![variable(1, 1, vec![(2, two.0)])];
    let (eblc, ebdt) = strikes(2, vec![(12, 1, strike)]);
    color_face(&[(b"EBDT", ebdt), (b"EBLC", eblc)])
}

#[test]
fn every_colour_format_draws_through_the_atlas_as_rendered_directly() {
    // COLRv1, with and without the text colour, and COLRv0.
    let drawn = same_as_direct(&colr_face(), &[1, 2, 3], &[40, 81], direct_color);
    assert_eq!(drawn, 24);
    // SVG-in-OpenType, with the palette and the text colour.
    same_as_direct(&svg_face(), &[1, 3], &[40, 97], direct_color);
    // CBDT and sbix at their strike's size and scaled, placed at the whole
    // pixel nearest their position: at 20 px, the CBDT square 1 px right
    // and 3 px up from the pen, the sbix one 5 px right of it, its bottom
    // edge 5 px below, from its outline's lower left at (2, −4) px and its
    // offsets of (3, −1) px; a quarter pixel right and down, the same, and
    // three quarters, a pixel further right and down.
    same_as_direct(&cbdt(), &[1], &[80, 120], direct_color);
    same_as_direct(&sbix(), &[1], &[80, 122], direct_color);
    let mut pages = Pages::new([8, 4]);
    pages.begin_frame();
    for (face, at) in [(cbdt(), [1, -3]), (sbix(), [5, 1])] {
        for (phase, shift) in [(0, 0), (1 | 1 << 2, 0), (3 | 3 << 2, 1)] {
            let shown = pages.draw(&face, 1, &style(80, phase)).unwrap();
            assert_eq!(shown.origin, [at[0] + shift, at[1] + shift]);
        }
    }
    // A glyph of a colour face without a colour presentation draws its
    // outline's coverage.
    same_as_direct(&svg_face(), &[2], &[40], direct_outline);
}

#[test]
fn ebdt_bitmaps_draw_as_coverage_entries_at_their_strike_size() {
    let face = ebdt();
    let direct = |instance: &FaceInstance, glyph, style: &GlyphStyle| {
        let offset = offset(style.phase);
        let ppem = style.size as f32 / 4.0;
        let b = bitmap::coverage_glyph(instance.face(), glyph, ppem, style.embedded_bitmap)?;
        Some(Shown {
            kind: Kind::Coverage,
            origin: [
                (offset[0] + b.left as f32).round() as i32,
                (offset[1] - b.top as f32).round() as i32,
            ],
            width: b.width,
            height: b.height,
            texels: b.coverage,
            slot: None,
        })
    };
    same_as_direct(&face, &[2], &[48], direct);
    // A glyph without a bitmap, and other sizes, draw outlines.
    same_as_direct(&face, &[1], &[48], direct_outline);
    same_as_direct(&face, &[2], &[52, 50], direct_outline);
    // With the setting off, glyph 2 draws its outline, and glyph 1 its
    // outline under a key apart from the one where bitmaps replace
    // outlines.
    let mut pages = Pages::new([8, 4]);
    pages.begin_frame();
    let off = GlyphStyle {
        embedded_bitmap: EmbeddedBitmap(false),
        ..style(48, 0)
    };
    let bitmap = pages.draw(&face, 2, &style(48, 0)).unwrap();
    let outline = pages.draw(&face, 2, &off).unwrap();
    assert_ne!(bitmap.slot, outline.slot);
    assert_eq!(outline.pixels(), direct_outline(&face, 2, &off).unwrap());
    let on = pages.draw(&face, 1, &style(48, 0)).unwrap();
    let outline = pages.draw(&face, 1, &off).unwrap();
    assert_ne!(on.slot, outline.slot);
    assert_eq!(on.texels, outline.texels);
    assert_eq!(pages.draw(&face, 1, &style(48, 0)).unwrap().slot, on.slot);
}

/// A glyph that the text colour leaves clear, as in a text that fades in,
/// draws once the colour shows.
#[test]
fn a_picture_that_the_text_colour_leaves_clear_draws_in_another() {
    // Its fill, or a flood within a filter's region past the picture.
    let documents = [
        r##"<rect id="glyph1" y="-1000" width="1000" height="1000" fill="currentColor"/>"##,
        r##"<filter id="f" x="-4" y="-4" width="9" height="9"><feFlood flood-color="currentColor"/>
            <feComposite operator="in" in2="SourceGraphic"/></filter>
            <rect id="glyph1" y="-1000" width="1000" height="1000" filter="url(#f)"/>"##,
    ];
    for body in documents {
        let document = format!(r##"<svg xmlns="http://www.w3.org/2000/svg">{body}</svg>"##);
        let svg = svg_table(&[(1, 1, document.as_bytes())]);
        let face = color_face(&[(b"SVG ", svg), (b"CPAL", cpal())]);
        let mut pages = Pages::new([8, 4]);
        pages.begin_frame();
        let paints = |alpha: f32| {
            let style = GlyphStyle {
                foreground: [0.0, 0.0, 0.0, alpha],
                ..style(40, 0)
            };
            let shown = pages.draw(&face, 1, &style);
            shown.is_some_and(|shown| shown.texels.iter().any(|&texel| texel != 0))
        };
        assert_eq!(
            [0.0, 0.001, 1.0].map(paints),
            [false, false, true],
            "{body}"
        );
    }
}

/// The texels of `shown` that show anything, by their pixel from the pen's.
fn texels(shown: &Shown) -> BTreeMap<[i32; 2], Vec<u8>> {
    let size = shown.texels.len() / (shown.width * shown.height) as usize;
    let texels = shown.texels.chunks(size).enumerate();
    let placed = texels.map(|(at, texel)| {
        let (x, y) = (at as u32 % shown.width, at as u32 / shown.width);
        let [left, top] = shown.origin;
        ([left + x as i32, top + y as i32], texel.to_vec())
    });
    placed
        .filter(|(_, texel)| texel.iter().any(|&value| value > 0))
        .collect()
}

/// A turned glyph's pixels are those it has upright, a quarter turn
/// clockwise about the pen: a pixel `y` above the pen's row lies as far right
/// of its column, in every format. An outline's flattening, rounded in the
/// other direction, may differ by a step of its grid.
#[test]
fn turned_glyphs_are_upright_ones_turned() {
    let latin = FaceInstance::new(crate::test_fonts::bundled()[2].clone(), &[]);
    let g = latin.glyph('g').unwrap();
    let faces: [(FaceInstance, u16, u32, u8); 8] = [
        (colr_face(), 1, 81, 0),
        (colr_face(), 3, 40, 0),
        (svg_face(), 1, 97, 0),
        (cbdt(), 1, 80, 0),
        (cbdt(), 1, 120, 0),
        (sbix(), 1, 122, 0),
        (ebdt(), 2, 48, 0),
        (latin, g, 74, 2),
    ];
    let mut pages = Pages::new([8, 4]);
    for (face, glyph, size, tolerance) in faces {
        for phase in 0..16u8 {
            let (x, y) = (phase & 3, phase >> 2);
            pages.begin_frame();
            let turned = GlyphStyle {
                turned: true,
                ..style(size, phase)
            };
            let turned = pages.draw(&face, glyph, &turned).unwrap();
            // The upright pen lies y right of its pixel, and x above the next.
            let upright = style(size, y | ((4 - x) % 4) << 2);
            let upright = pages.draw(&face, glyph, &upright).unwrap();
            assert_ne!(turned.slot, upright.slot);
            assert_eq!(turned.kind, upright.kind);
            let next = i32::from(x > 0);
            let expected: BTreeMap<[i32; 2], Vec<u8>> = texels(&upright)
                .into_iter()
                .map(|([right, down], texel)| ([next - 1 - down, right], texel))
                .collect();
            let shown = texels(&turned);
            if tolerance == 0 {
                assert_eq!(shown, expected, "glyph {glyph} at {size}, {phase}");
                continue;
            }
            for at in shown.keys().chain(expected.keys()) {
                let value = |of: &BTreeMap<_, Vec<u8>>| of.get(at).map_or(0, |texel| texel[0]);
                let (shown, expected) = (value(&shown), value(&expected));
                assert!(
                    shown.abs_diff(expected) <= tolerance,
                    "{at:?} at {phase}: {shown}, {expected}"
                );
            }
        }
    }
}

/// Keys part what draws differently: a glyph that reads the text colour
/// per colour, one that does not across colours, and every glyph per
/// size, phase, and fitting mode.
#[test]
fn keys_part_text_colours_sizes_phases_and_fitting_modes() {
    let face = colr_face();
    let mut pages = Pages::new([8, 4]);
    pages.begin_frame();
    let red = GlyphStyle {
        foreground: [1.0, 0.0, 0.0, 1.0],
        ..style(40, 0)
    };
    let blue = GlyphStyle {
        foreground: [0.0, 0.0, 1.0, 1.0],
        ..style(40, 0)
    };
    // Glyph 1 ignores the text colour: one entry for both.
    let plain = pages.draw(&face, 1, &red).unwrap();
    assert_eq!(pages.draw(&face, 1, &blue).unwrap(), plain);
    // Glyph 2 reads it: an entry each, each found again.
    let reds = pages.draw(&face, 2, &red).unwrap();
    let blues = pages.draw(&face, 2, &blue).unwrap();
    assert_ne!(reds.slot, blues.slot);
    assert_ne!(reds.texels, blues.texels);
    assert_eq!(pages.draw(&face, 2, &red).unwrap(), reds);
    assert_eq!(pages.draw(&face, 2, &blue).unwrap(), blues);
    // Sizes and phases.
    let mut slots = vec![plain.slot];
    for (size, phase) in [(44, 0), (40, 1), (40, 4)] {
        let shown = pages.draw(&face, 1, &style(size, phase)).unwrap();
        assert!(!slots.contains(&shown.slot));
        slots.push(shown.slot);
    }
    // A coverage glyph per fitting mode.
    let latin = FaceInstance::new(crate::test_fonts::bundled()[2].clone(), &[]);
    let a = latin.glyph('a').unwrap();
    let unfitted = pages.draw(&latin, a, &style(64, 0)).unwrap();
    let light = GlyphStyle {
        fit: Mode::Light(crate::fit::Reference::LATIN),
        ..style(64, 0)
    };
    let fitted = pages.draw(&latin, a, &light).unwrap();
    assert_ne!(unfitted.slot, fitted.slot);
    assert_eq!(
        fitted.clone_pixels(),
        direct_outline(&latin, a, &light).unwrap()
    );
    assert_eq!(pages.draw(&latin, a, &style(64, 0)).unwrap(), unfitted);
    // The palette, even one past the face's, which draws as palette 0.
    let other = GlyphStyle {
        palette: 1,
        ..style(40, 0)
    };
    let shown = pages.draw(&face, 1, &other).unwrap();
    assert_ne!(shown.slot, plain.slot);
    assert_eq!(shown.texels, plain.texels);
}

impl Shown {
    fn clone_pixels(&self) -> Shown {
        Shown {
            slot: None,
            texels: self.texels.clone(),
            ..*self
        }
    }
}

/// A colour glyph past a limit draws its outline under its own key, found
/// in the next frame, and, where its outline is larger than an entry, its
/// strips without another attempt at its picture; one that paints nothing
/// draws nothing, remembered too; one whose bitmaps all fail without an
/// outline draws `.notdef`'s, under `.notdef`'s key.
#[test]
fn colour_glyphs_fall_back_as_the_design_says() {
    let mut deep = P::Glyph(1, Box::new(P::Solid(0, 0x4000)));
    for _ in 0..63 {
        deep = P::Translate(0, 0, Box::new(deep));
    }
    let table = colr(&[(1, deep), (2, P::Solid(0, 0x4000))], &[], &[], &[], &[]);
    let face = color_face(&[(b"COLR", table), (b"CPAL", cpal())]);
    let mut pages = Pages::new([8, 4]);
    pages.begin_frame();
    let outline = pages.draw(&face, 1, &style(40, 0)).unwrap();
    assert_eq!(outline.kind, Kind::Coverage);
    assert_eq!(
        outline.clone_pixels(),
        direct_outline(&face, 1, &style(40, 0)).unwrap()
    );
    assert_eq!(pages.atlas.fallbacks.len(), 1);
    pages.begin_frame();
    let mut scratch = Scratch::default();
    let found = pages
        .atlas
        .glyph(&face, 1, &style(40, 0), &mut scratch, &mut |_, _, _| true);
    assert!(matches!(found, Drawn::Entry(slot) if Some(slot) == outline.slot));
    // At 300 px its outline draws as strips, each time from what the cache
    // remembers: an attempt at the picture would remember it twice.
    let large = style(1200, 0);
    for _ in 0..2 {
        let strips = pages.draw(&face, 1, &large).unwrap();
        assert_eq!(strips, direct_outline(&face, 1, &large).unwrap());
        assert_eq!(pages.atlas.fallbacks.len(), 2);
    }
    // An unbounded graph without a clip box.
    for _ in 0..2 {
        assert_eq!(pages.draw(&face, 2, &style(40, 0)), None);
        assert_eq!(pages.atlas.fallbacks.len(), 3);
    }
    // A corrupt CBDT image for a glyph without an outline: `.notdef`'s
    // outline, under its own key.
    let mut corrupt = solid(4, 4, [255, 0, 0]);
    let last = corrupt.len() - 20;
    corrupt[last] ^= 0xff;
    let strike = vec![variable(
        1,
        17,
        vec![(2, format17(4, 4, 0, 4, 4, &corrupt))],
    )];
    let face = instance(cbdt_face(vec![(20, 32, strike)]));
    for _ in 0..2 {
        let drawn = pages
            .atlas
            .glyph(&face, 2, &style(80, 0), &mut scratch, &mut |_, _, _| true);
        let Drawn::Outline(outline) = drawn else {
            panic!("{drawn:?}");
        };
        assert!(matches!(outline.key(), Key::Glyph { glyph: 0, .. }));
        assert_eq!(pages.atlas.fallbacks.len(), 4);
    }
    // The same for one with an outline: larger than an entry, its strips
    // each time, its image tried once.
    let strike = vec![variable(
        1,
        17,
        vec![(1, format17(4, 4, 0, 4, 4, &corrupt))],
    )];
    let (cblc, cbdt) = strikes(3, vec![(20, 32, strike)]);
    let face = color_face(&[(b"CBLC", cblc), (b"CBDT", cbdt)]);
    let before = renders();
    for _ in 0..2 {
        let strips = pages.draw(&face, 1, &large).unwrap();
        assert_eq!(strips, direct_outline(&face, 1, &large).unwrap());
        assert_eq!(renders(), before + 1);
    }
}

/// A picture larger than an entry draws as an image of its own size, and
/// an outline larger than one as strips, never inserted into a page.
#[test]
fn pictures_and_outlines_past_an_entry_draw_without_an_entry() {
    let face = colr_face();
    let mut pages = Pages::new([8, 4]);
    pages.begin_frame();
    let large = style(1200, 2);
    for _ in 0..2 {
        let shown = pages.draw(&face, 1, &large).unwrap();
        assert_eq!(shown.slot, None);
        assert_eq!(shown.width, 301);
        assert_eq!(shown, direct_color(&face, 1, &large).unwrap());
    }
    let latin = FaceInstance::new(crate::test_fonts::bundled()[1].clone(), &[]);
    let large = style(1600, 2);
    for c in ['W', 'g', '&'] {
        let glyph = latin.glyph(c).unwrap();
        let shown = pages.draw(&latin, glyph, &large).unwrap();
        assert_eq!(shown.slot, None);
        assert!(shown.width > MAX_ENTRY || shown.height > MAX_ENTRY);
        assert_eq!(shown, direct_outline(&latin, glyph, &large).unwrap());
    }
    assert_eq!(pages.atlas.pages(), 0);
}

/// With one page of each kind that the frame has filled, a glyph that
/// finds no room draws without an entry, a colour glyph as an image kept
/// beside the pages and an outline as strips, and every entry the frame
/// drew stays; the next frame clears the page for a new entry, and the
/// kept image moves into one.
#[test]
fn eviction_keeps_the_entries_the_frame_drew() {
    let face = colr_face();
    let latin = FaceInstance::new(crate::test_fonts::bundled()[3].clone(), &[]);
    let glyphs: Vec<u16> = ('A'..='Z')
        .chain('a'..='z')
        .filter_map(|c| latin.glyph(c))
        .collect();
    let mut pages = Pages::new([1, 1]);
    pages.begin_frame();
    // Squares of 250 to 256 px fill the colour page.
    let mut colour = Vec::new();
    let left_out = (0u8..96).find_map(|n| {
        let style = style(1000, n % 16);
        let style = GlyphStyle {
            size: 1000 + u32::from(n / 16) * 4,
            ..style
        };
        let shown = pages.draw(&face, 1, &style).unwrap();
        if shown.slot.is_none() {
            return Some((style, shown));
        }
        colour.push((style, shown));
        None
    });
    let (full, shown) = left_out.expect("a full page");
    assert!(colour.len() >= 45 && shown.width <= MAX_ENTRY && shown.height <= MAX_ENTRY);
    assert_eq!(shown, direct_color(&face, 1, &full).unwrap());
    // Glyphs at 220 px fill the coverage page, then draw as strips.
    let mut coverage = Vec::new();
    let keys = (0..16).flat_map(|phase| glyphs.iter().map(move |&glyph| (glyph, phase)));
    let strips = keys.into_iter().find_map(|(glyph, phase)| {
        let style = style(880, phase);
        let shown = pages.draw(&latin, glyph, &style)?;
        if shown.slot.is_none() {
            return Some((glyph, style, shown));
        }
        coverage.push((glyph, style, shown));
        None
    });
    let (glyph, strip_style, shown) = strips.expect("a full page");
    assert!(shown.width <= MAX_ENTRY && shown.height <= MAX_ENTRY);
    assert_eq!(shown, direct_outline(&latin, glyph, &strip_style).unwrap());
    // Every entry drawn this frame is still there, in its slot.
    for (style, shown) in &colour {
        assert_eq!(pages.draw(&face, 1, style).as_ref(), Some(shown));
    }
    for (glyph, style, shown) in &coverage {
        assert_eq!(pages.draw(&latin, *glyph, style).as_ref(), Some(shown));
    }
    assert_eq!(pages.atlas.cleared(), [0, 1]);
    // The next frame clears both pages, as neither kind had room, and the
    // old entries are drawn anew.
    pages.begin_frame();
    let fresh = style(900, 0);
    let entry = pages.draw(&face, 1, &fresh).unwrap();
    let page = colour[0].1.slot.unwrap().page;
    assert_eq!(entry.slot.unwrap().page, page);
    assert_eq!(pages.atlas.cleared(), [1 - page, page].map(usize::from));
    assert_eq!(entry.pixels(), direct_color(&face, 1, &fresh).unwrap());
    // The picture the full page left out was kept beside it, and moves
    // into an entry now that the page has room, without another render.
    let before = renders();
    let moved = pages.draw(&face, 1, &full).unwrap();
    assert_eq!(moved.slot.unwrap().page, page);
    assert_eq!(moved.pixels(), direct_color(&face, 1, &full).unwrap());
    assert_eq!(renders(), before);
    assert_eq!(pages.atlas.images.len(), 0);
    let refuse = &mut |page, _, _| page < 2;
    let drawn = pages
        .atlas
        .glyph(&face, 1, &colour[0].0, &mut Scratch::default(), refuse);
    assert!(matches!(drawn, Drawn::Upload { slot, .. } if slot.page == page));
}

/// An outline whose page can't have the rows for it draws as strips, while one
/// that needs none goes on into the page. The next frame clears the page, and
/// the outline lies in it.
#[test]
fn an_outline_without_rows_draws_as_strips_until_the_page_has_room() {
    let latin = FaceInstance::new(crate::test_fonts::bundled()[3].clone(), &[]);
    let [h, e] = ['H', 'E'].map(|c| latin.glyph(c).unwrap());
    let [small, large] = [style(160, 0), style(200, 0)];
    let direct = direct_outline(&latin, h, &large).unwrap();
    let mut pages = Pages::new([1, 0]);
    pages.rows = 64;
    pages.begin_frame();
    assert!(pages.draw(&latin, h, &small).unwrap().slot.is_some());
    assert_eq!(pages.draw(&latin, h, &large).unwrap(), direct);
    assert!(pages.draw(&latin, e, &small).unwrap().slot.is_some());
    pages.begin_frame();
    assert_eq!(pages.atlas.cleared(), [0]);
    let entry = pages.draw(&latin, h, &large).unwrap();
    assert!(entry.slot.is_some());
    assert_eq!(entry.pixels(), direct);
}

/// The image `glyph` of `instance` draws as in `style` through `atlas`, and
/// whether drawing it rendered its colour presentation. O(as for
/// [`GlyphCache::glyph`]).
fn image(
    atlas: &mut GlyphCache,
    instance: &FaceInstance,
    glyph: u16,
    style: &GlyphStyle,
) -> (Arc<Image>, bool) {
    let before = renders();
    let drawn = atlas.glyph(
        instance,
        glyph,
        style,
        &mut Scratch::default(),
        &mut |_, _, _| true,
    );
    let Drawn::Image(image) = drawn else {
        panic!("glyph {glyph} draws no image");
    };
    (image, renders() > before)
}

/// A 300 px picture renders once: later frames draw the image kept beside
/// the pages, the very same one, without rendering again, whether or not
/// it reads the text colour (glyph 2, a half-em square, at 600 px).
#[test]
fn a_large_picture_renders_once_and_is_kept() {
    let face = colr_face();
    let mut atlas = GlyphCache::new();
    for (glyph, size) in [(1, 1200), (2, 2400)] {
        let large = style(size, 2);
        atlas.begin_frame();
        let (first, rendered) = image(&mut atlas, &face, glyph, &large);
        assert!(rendered);
        let direct = direct_color(&face, glyph, &large).unwrap();
        assert_eq!(
            (first.origin, &first.pixels),
            (direct.origin, &direct.texels)
        );
        for _ in 0..2 {
            atlas.begin_frame();
            let (again, rendered) = image(&mut atlas, &face, glyph, &large);
            assert!(!rendered && Arc::ptr_eq(&again, &first));
        }
    }
    assert_eq!(atlas.images.len(), 2);
}

/// With a budget for any three of four 300 to 303 px pictures, a fourth
/// drops the least recently used, not the first kept; a picture that does
/// not fit beside the images this frame used draws without being kept,
/// each time anew, and the next frame makes room for it by dropping the
/// least recently used of the others.
#[test]
fn the_image_budget_drops_the_least_recently_used_but_this_frames() {
    let face = colr_face();
    let mut atlas = GlyphCache::new();
    // Glyph 1 is a full em square: s × s pixels at s px per em.
    let [a, b, c, d] = [300u32, 301, 302, 303].map(|px| style(px * 4, 0));
    atlas.images.budget = 1_100_000;
    let rendered = |atlas: &mut GlyphCache, style: &GlyphStyle| image(atlas, &face, 1, style).1;
    for style in [&a, &b, &c] {
        atlas.begin_frame();
        assert!(rendered(&mut atlas, style));
    }
    atlas.begin_frame();
    assert!(!rendered(&mut atlas, &a));
    // A fourth drops b, used least recently, though a was kept first.
    atlas.begin_frame();
    assert!(rendered(&mut atlas, &d));
    assert_eq!(atlas.images.len(), 3);
    // b, which does not fit beside a, c, and d once this frame uses them,
    // is drawn and not kept.
    atlas.begin_frame();
    for style in [&a, &c, &d] {
        assert!(!rendered(&mut atlas, style));
    }
    assert!(rendered(&mut atlas, &b) && rendered(&mut atlas, &b));
    // The next frame keeps b in place of a, the least recently used.
    atlas.begin_frame();
    assert!(rendered(&mut atlas, &b));
    for style in [&c, &d, &b] {
        assert!(!rendered(&mut atlas, style));
    }
    assert!(rendered(&mut atlas, &a));
    assert_eq!(atlas.images.len(), 3);
}

/// With no coverage page to be had, an EBDT bitmap draws as an image kept
/// beside the pages and found the next frame; once a page can be made, it
/// moves into an entry, its pixels copied since the caller still holds the
/// image, and is found there.
#[test]
fn ebdt_bitmaps_without_a_page_are_kept_as_images() {
    let face = ebdt();
    let mut atlas = GlyphCache::new();
    let style = style(48, 0);
    let draw = |atlas: &mut GlyphCache, room: bool| {
        atlas.glyph(&face, 2, &style, &mut Scratch::default(), &mut |_, _, _| {
            room
        })
    };
    atlas.begin_frame();
    let Drawn::Image(first) = draw(&mut atlas, false) else {
        panic!("no image");
    };
    let setting = EmbeddedBitmap::default();
    let bitmap = bitmap::coverage_glyph(face.face(), 2, 12.0, setting).unwrap();
    assert_eq!(first.kind, Kind::Coverage);
    assert_eq!(
        (first.width, first.height, &first.pixels),
        (bitmap.width, bitmap.height, &bitmap.coverage)
    );
    atlas.begin_frame();
    let Drawn::Image(again) = draw(&mut atlas, false) else {
        panic!("no image");
    };
    assert!(Arc::ptr_eq(&again, &first));
    atlas.begin_frame();
    let Drawn::Upload { slot, pixels } = draw(&mut atlas, true) else {
        panic!("no new entry");
    };
    assert_eq!(
        ([slot.width, slot.height].map(u32::from), slot.origin),
        ([first.width, first.height], first.origin)
    );
    assert_eq!(pixels, first.pixels);
    assert_eq!(atlas.images.len(), 0);
    atlas.begin_frame();
    assert!(matches!(draw(&mut atlas, false), Drawn::Entry(found) if found == slot));
}

/// An outline whose touches pass the GPU's scratch is drawn here for the caller to
/// upload, and larger than an entry kept as an image, found the next frame.
#[test]
fn an_outline_whose_union_takes_too_long_is_uploaded_or_kept_as_an_image() {
    // 1.000 flat curved slivers (2.000 curves) across 1,2 em: at 200 px (style 800,
    // 240 px wide <= MAX_ENTRY) and 300 px (style 1.200, 360 px > MAX_ENTRY) their
    // touches pass the 16 MiB GPU scratch while staying within max_fill.
    let slivers: Vec<Vec<(i16, i16, bool)>> = (0..1000i16)
        .map(|i| {
            let y = (i % 100) * 5;
            vec![
                (0, y, true),
                (600, y + 60, false),
                (1200, y + 10, true),
                (600, y + 40, false),
            ]
        })
        .collect();
    let face = face_of(&[Vec::new(), simple_glyph(&slivers, true)], &[]);
    let mut pages = Pages::new([1, 0]);
    let [small, large] = [style(800, 0), style(1200, 0)];
    let direct = [&small, &large].map(|style| direct_outline(&face, 1, style).unwrap());
    for frame in 0..2 {
        pages.begin_frame();
        let entry = pages.draw(&face, 1, &small).unwrap();
        assert!(entry.slot.is_some());
        assert_eq!(entry.pixels(), direct[0]);
        assert!(frame > 0 || !pages.scratch.figure().suits_gpu());
        let image = pages.draw(&face, 1, &large).unwrap();
        assert!(image.width > MAX_ENTRY);
        assert_eq!(image, direct[1]);
        assert!(frame > 0 || !pages.scratch.figure().suits_gpu());
        assert_eq!(pages.atlas.images.len(), 1);
    }
    let refuse = &mut |_, _, _| false;
    let scratch = &mut Scratch::default();
    let drawn = pages.atlas.glyph(&face, 1, &large, scratch, refuse);
    assert!(matches!(drawn, Drawn::Image(_)));
    assert_eq!(scratch.figure().raster(), Raster::default());
}

/// An image past the budget alone still draws, each frame anew, and is
/// not kept.
#[test]
fn an_image_past_the_budget_draws_without_being_kept() {
    let face = colr_face();
    let mut atlas = GlyphCache::new();
    atlas.images.budget = 300 * 300 * 4 - 1;
    let large = style(1200, 0);
    for _ in 0..2 {
        atlas.begin_frame();
        let (shown, rendered) = image(&mut atlas, &face, 1, &large);
        assert!(rendered);
        assert_eq!(shown.pixels, direct_color(&face, 1, &large).unwrap().texels);
    }
    assert_eq!(atlas.images.len(), 0);
}

/// A glyph whose outline is refused draws `.notdef`'s coverage under
/// `.notdef`'s key, in an entry or as strips, or nothing when that is
/// refused too, and one that covers nothing draws nothing: none is tried
/// again, in any later frame.
#[test]
fn a_refused_outline_is_tried_once() {
    let square = |side: i16| {
        simple_glyph(
            &[vec![
                (0, 0, true),
                (0, side, true),
                (side, side, true),
                (side, 0, true),
            ]],
            false,
        )
    };
    // Glyphs 1 and 2 lack their contours' ends, and glyph 3 is empty.
    let cut = square(1000)[..10].to_vec();
    let glyphs = |notdef: Vec<u8>| [notdef, cut.clone(), cut.clone(), vec![]];
    let tried = |pages: &mut Pages, face: &FaceInstance, glyph, style: &GlyphStyle| {
        pages.begin_frame();
        let before = RASTERS.with(Cell::get);
        let shown = pages.draw(face, glyph, style);
        (shown, RASTERS.with(Cell::get) - before)
    };
    let mut pages = Pages::new([8, 4]);
    let face = face_of(&glyphs(square(300)), &[]);
    let small = style(40, 0);
    let (notdef, tries) = tried(&mut pages, &face, 1, &small);
    assert_eq!(tries, 2);
    let notdef = notdef.unwrap();
    assert_eq!(
        notdef.clone_pixels(),
        direct_outline(&face, 0, &small).unwrap()
    );
    // From then on glyphs 1 and 2 and `.notdef` share one entry.
    for (glyph, tries) in [(1, 0), (2, 1), (2, 0), (0, 0)] {
        let (shown, again) = tried(&mut pages, &face, glyph, &small);
        assert_eq!((shown.as_ref(), again), (Some(&notdef), tries));
    }
    // Larger than an entry, `.notdef`'s strips alone are drawn anew.
    let large = style(4000, 0);
    for tries in [2, 1] {
        let strips = direct_outline(&face, 0, &large);
        assert_eq!(tried(&mut pages, &face, 1, &large), (strips, tries));
    }
    for tries in [1, 0] {
        assert_eq!(tried(&mut pages, &face, 3, &small), (None, tries));
    }
    let face = face_of(&glyphs(cut.clone()), &[]);
    for (glyph, tries) in [(1, 2), (1, 0), (2, 1), (2, 0), (0, 0)] {
        assert_eq!(tried(&mut pages, &face, glyph, &small), (None, tries));
    }
}

/// Lines of large letters in one page show the pixels that they were drawn
/// with for as long as their leases are renewed. A change of the density takes
/// their page from them once no frame shows them, and back at the first
/// density they are drawn anew as they were. A line with a letter that has no
/// room, or that is larger than an entry, has no lease.
#[test]
fn leased_letters_keep_their_pixels_until_their_page_is_cleared() {
    type Drawn = (Vec<Shown>, Option<crate::atlas::Lease>);
    let latin = FaceInstance::new(crate::test_fonts::bundled()[3].clone(), &[]);
    let texts = ["Hamburg", "fonstiv", "QUICKLY", "brown.!"];
    let draw = |pages: &mut Pages, size: u32, phase: u8| -> Vec<Drawn> {
        let line = |text: &str| {
            let mark = pages.atlas.mark();
            let letters = text.chars().filter_map(|c| latin.glyph(c));
            let shown = letters.filter_map(|glyph| pages.draw(&latin, glyph, &style(size, phase)));
            (shown.collect(), pages.atlas.lease(mark))
        };
        texts.map(line).into()
    };
    let assert_kept = |pages: &mut Pages, lines: &[Drawn]| {
        for (line, lease) in lines {
            assert!(pages.atlas.renew(lease.unwrap()));
            for shown in line {
                assert_eq!(&pages.read(shown.slot.unwrap()), shown);
            }
        }
    };
    let mut pages = Pages::new([1, 0]);
    pages.begin_frame();
    let small = draw(&mut pages, 640, 0);
    for _ in 0..3 {
        pages.begin_frame();
        assert_kept(&mut pages, &small);
    }
    // Beside those lines, letters of another density fill the page, until some
    // have no room and are strips.
    let full = (0..16).any(|phase| {
        let large = draw(&mut pages, 900, phase);
        for (line, lease) in &large {
            assert_eq!(
                lease.is_some(),
                line.iter().all(|shown| shown.slot.is_some())
            );
        }
        large.iter().any(|(_, lease)| lease.is_none())
    });
    assert!(full);
    assert_kept(&mut pages, &small);
    // Then a frame shows a new density alone.
    pages.begin_frame();
    let large = draw(&mut pages, 880, 0);
    assert_eq!(pages.atlas.cleared(), [0]);
    assert!(
        small
            .iter()
            .all(|(_, lease)| !pages.atlas.renew(lease.unwrap()))
    );
    pages.begin_frame();
    assert_kept(&mut pages, &large);
    let again = draw(&mut pages, 640, 0);
    assert_kept(&mut pages, &again);
    for ((again, _), (line, _)) in again.iter().zip(&small) {
        for (again, shown) in again.iter().zip(line) {
            assert_eq!(again.clone_pixels(), shown.clone_pixels());
        }
    }
    // Letters larger than an entry have no lease, though the page has room.
    let mut pages = Pages::new([1, 0]);
    pages.begin_frame();
    let huge = draw(&mut pages, 4000, 0);
    assert!(huge.iter().all(|(_, lease)| lease.is_none()));
}
