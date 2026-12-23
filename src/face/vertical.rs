//! How far a vertical line goes on at a glyph, and where its pen stands there
//! (`docs/shaping/vertical.md`, Advances and origins).

use std::mem;

use super::{Advances, FaceInstance, Outlines, Scratch, Vorg, round, var};

impl FaceInstance {
    /// How far a vertical line goes on below `glyph`, in font units: `vmtx`'s
    /// advance, plus `VVAR`'s delta, or else, in a face with `gvar`, that of the
    /// phantom points at the instance, 1 em where they cannot be read, rounded
    /// and clamped as [`FaceInstance::advance`]; without `vmtx` the height from
    /// the descender to the ascender of [`FaceInstance::metrics`]; 0 for a glyph
    /// past `maxp`'s count. O(1) at the default location, else O(r) for the r
    /// regions of `VVAR`, else as [`FaceInstance::advance`].
    pub fn vertical_advance(&self, glyph: u16, scratch: &mut Scratch) -> f32 {
        scratch.work = 0;
        let face = &self.0.face;
        if glyph >= face.glyph_count {
            return 0.0;
        }
        let Some(vmtx) = face.vmtx() else {
            return self.line()[0];
        };
        let base = f32::from(vmtx.advance(glyph));
        if !self.varied() {
            return base;
        }
        let advance = if let Some(vvar) = face.vvar() {
            base + round(vvar.advance(glyph, self.vvar_scalars()))
        } else if face.tables.gvar.is_none() {
            base
        } else {
            match self.phantoms(glyph, scratch) {
                Some(Ok([_, _, top, bottom])) => round(top[1] - bottom[1]),
                Some(Err(_)) => f32::from(face.head.units_per_em),
                None => base,
            }
        };
        advance.clamp(0.0, self.limit())
    }

    /// What reading the instance's vertical advances needs, as
    /// [`FaceInstance::advances`]. O(1).
    #[cold]
    pub(crate) fn vertical_advances(&self) -> Advances<'_> {
        let face = &self.0.face;
        let across = self.advances();
        let vmtx = face.vmtx();
        let by_font = vmtx.is_none() || face.vvar().is_some() || face.tables.gvar.is_none();
        Advances {
            table: vmtx.unwrap_or(across.table),
            plain: across.plain && vmtx.is_some(),
            vertical: true,
            by_outlines: !across.plain && !by_font,
            ..across
        }
    }

    /// Where the pen of a vertical line stands at `glyph`, from the glyph's own
    /// origin in font units, x to the right and y up. x is half of the
    /// horizontal advance, rounded down. y is `VORG`'s, plus `VVAR`'s delta;
    /// else with `vmtx` the top phantom point of a `glyf` glyph, 1 em where it
    /// cannot be read, and the bearing above the box of another; else what puts
    /// the box in the middle of [`FaceInstance::vertical_advance`]; and for a
    /// glyph without a box the ascender. O(log g + r) for the g records of
    /// `VORG` and the r regions of `VVAR`, else what the glyph's phantom points
    /// or its outline take to read.
    pub fn vertical_origin(&self, glyph: u16, scratch: &mut Scratch) -> [f32; 2] {
        scratch.work = 0;
        let middle = (self.advance(glyph, scratch) / 2.0).floor();
        let work = mem::take(&mut scratch.work);
        let top = self.top(glyph, true, scratch);
        scratch.work += work;
        [middle, top]
    }

    /// The y of [`FaceInstance::vertical_origin`]. Without leave to `load` an
    /// outline, a glyph that needs its own has the ascender.
    pub(crate) fn top(&self, glyph: u16, load: bool, scratch: &mut Scratch) -> f32 {
        let limit = self.limit();
        self.unclamped_top(glyph, load, scratch)
            .clamp(-limit, limit)
    }

    fn unclamped_top(&self, glyph: u16, load: bool, scratch: &mut Scratch) -> f32 {
        scratch.work = 0;
        let face = &self.0.face;
        let vorg = face.bytes(&face.tables.vorg);
        if let Some(vorg) = vorg.and_then(|table| Vorg::new(table).ok()) {
            let vvar = face.bytes(&face.tables.vvar).filter(|_| self.varied());
            let delta = vvar.map(|vvar| var::origin_delta(vvar, glyph, self.vvar_scalars()));
            return f32::from(vorg.origin(glyph)) + round(delta.unwrap_or(0.0));
        }
        if !load {
            return self.line()[1];
        }
        let vmtx = face.vmtx();
        if vmtx.is_some() && matches!(face.outlines, Outlines::Glyf { .. }) {
            return match self.phantoms(glyph, scratch) {
                Some(Ok([_, _, top, _])) => round(top[1]),
                _ => f32::from(face.head.units_per_em),
            };
        }
        let Some(ink) = self.extents(glyph, scratch) else {
            return self.line()[1];
        };
        let above = match vmtx {
            Some(vmtx) => f32::from(vmtx.bearing(glyph)),
            None => ((self.line()[0] + ink.height as f32) / 2.0).floor(),
        };
        ink.y_bearing as f32 + above
    }

    /// The height from the descender to the ascender, and the ascender. O(r) once
    /// for the r regions of `MVAR`.
    fn line(&self) -> [f32; 2] {
        *self.0.line.get_or_init(|| {
            let metrics = self.metrics();
            let height = metrics.ascender - metrics.descender;
            [height.clamp(0.0, self.limit()), metrics.ascender]
        })
    }

    /// The region scalars of `VVAR`'s store at the instance, none without one.
    /// O(r × a) once.
    fn vvar_scalars(&self) -> &[f32] {
        let scalars = |vvar: var::Metrics| vvar.store.scalars(&self.0.coords);
        let vvar = self.0.face.vvar();
        self.0
            .vvar
            .get_or_init(|| vvar.map(scalars).unwrap_or_default())
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;
    use std::sync::Arc;

    use super::super::tests::{cff_font_with, font_with, gvar, moving, square, wght_fvar};
    use super::super::{Face, FaceInstance, Scratch};
    use crate::outline::glyf::tests::simple_glyph;
    use crate::tables::Tag;
    use crate::tables::tests::Bytes;
    use crate::tables::var::tests::store;

    type Tables = Vec<(&'static [u8; 4], Vec<u8>)>;

    fn face(glyphs: &[Vec<u8>], extra: Tables) -> Arc<Face> {
        let mut tables = vec![(b"fvar", wght_fvar())];
        tables.extend(extra);
        Arc::new(Face::parse(Cow::Owned(font_with(glyphs, tables)), 0).unwrap())
    }

    /// The advance and the origin of `face`'s glyphs 0 to N at `weight`.
    fn lines<const N: usize>(face: &Arc<Face>, weight: f32) -> [[f32; 3]; N] {
        let instance = FaceInstance::new(face.clone(), &[(Tag::new(b"wght"), weight)]);
        let scratch = &mut Scratch::default();
        std::array::from_fn(|glyph| {
            let [x, y] = instance.vertical_origin(glyph as u16, scratch);
            [instance.vertical_advance(glyph as u16, scratch), x, y]
        })
    }

    /// An empty glyph, and one whose box reaches from −100 to 701.
    fn glyphs() -> [Vec<u8>; 2] {
        let glyph = vec![(0, -100, true), (300, -100, true), (300, 701, true)];
        [vec![], simple_glyph(&[glyph], false)]
    }

    /// `vhea` and `vmtx`, with one long metric of 900 and 0, and bearings of 33.
    fn vmtx() -> Tables {
        let mut vhea = Bytes::default();
        vhea.u32(0x0001_1000).bytes(&[0; 30]).u16(1);
        let mut vmtx = Bytes::default();
        vmtx.u16(900).i16(0).i16(33).i16(33).i16(33);
        vec![(b"vhea", vhea.0), (b"vmtx", vmtx.0)]
    }

    /// An origin at 777 for glyph 1 and at 880 for the rest.
    fn vorg() -> (&'static [u8; 4], Vec<u8>) {
        let mut vorg = Bytes::default();
        vorg.u32(0x0001_0000).i16(880).u16(1).u16(1).i16(777);
        (b"VORG", vorg.0)
    }

    #[test]
    fn a_font_without_vertical_metrics_centres_the_ink_in_its_line_height() {
        // From −200 to 800, and (1.000 − 801) / 2 above the glyph.
        let expected = [[1000.0, 250.0, 500.0], [1000.0, 250.0, 800.0]];
        assert_eq!(lines(&face(&glyphs(), vec![]), 400.0), expected);
    }

    #[test]
    fn the_origin_is_the_bearing_above_the_ink_or_that_of_vorg() {
        let mut tables = vmtx();
        let expected = [[900.0, 250.0, 0.0], [900.0, 250.0, 734.0]];
        assert_eq!(lines(&face(&glyphs(), tables.clone()), 400.0), expected);
        tables.push(vorg());
        let expected = [[900.0, 250.0, 880.0], [900.0, 250.0, 777.0]];
        assert_eq!(lines(&face(&glyphs(), tables), 400.0), expected);
    }

    #[test]
    fn a_cff_font_without_vorg_has_the_bearing_above_the_ink_too() {
        // A triangle from 0 to 100, moved to by `rmoveto` and drawn by `rlineto`.
        let [zero, most] = [139, 239];
        let glyph = vec![zero, zero, 21, most, zero, zero, most, 5, 14];
        let font = cff_font_with(&[vec![14], glyph], vmtx());
        let face = Arc::new(Face::parse(Cow::Owned(font), 0).unwrap());
        let expected = [[900.0, 250.0, 0.0], [900.0, 250.0, 133.0]];
        assert_eq!(lines(&face, 400.0), expected);
    }

    #[test]
    fn vvar_moves_the_advances_and_the_origins_of_vorg() {
        // At 900 the advances move by the deltas of the glyphs' numbers, and the
        // origins by those that the map names, the last and the second.
        let with = |rows: &[Vec<i32>], mapped: bool| {
            let regions = vec![vec![(0, 0x4000, 0x4000)]; rows[0].len()];
            let map = if mapped { 24 } else { 0 };
            let mut vvar = Bytes::default();
            vvar.u32(0x0001_0000).u32(30).u32(0).u32(0).u32(0).u32(map);
            vvar.u8(0).u8(1).u16(2).u8(2).u8(1);
            vvar.bytes(&store(1, &regions, rows, true));
            let mut tables = vmtx();
            tables.extend([vorg(), (b"VVAR", vvar.0)]);
            face(&glyphs(), tables)
        };
        let rows = [vec![40], vec![50], vec![-31]];
        let moved = with(&rows, true);
        let expected = [[900.0, 250.0, 880.0], [900.0, 250.0, 777.0]];
        assert_eq!(lines(&moved, 400.0), expected);
        let expected = [[920.0, 250.0, 865.0], [925.0, 250.0, 802.0]];
        assert_eq!(lines(&moved, 650.0), expected);
        let expected = [[940.0, 250.0, 849.0], [950.0, 250.0, 827.0]];
        assert_eq!(lines(&moved, 900.0), expected);
        // Without a map for them, the origins stay.
        let expected = [[940.0, 250.0, 880.0], [950.0, 250.0, 777.0]];
        assert_eq!(lines(&with(&rows, false), 900.0), expected);
        // They stop at 65.535, where HarfBuzz lets them go on.
        let far = with(&[vec![0; 3], vec![32_767; 3], vec![-32_768; 3]], true);
        let expected = [[900.0, 250.0, -65_535.0], [65_535.0, 250.0, 65_535.0]];
        assert_eq!(lines(&far, 900.0), expected);
        // An instance may come to hold a scalar for each region of the store.
        #[cfg(target_os = "linux")]
        {
            let most = |face: &Arc<Face>| {
                FaceInstance::new(face.clone(), &[(Tag::new(b"wght"), 900.0)]).most_bytes()
            };
            assert_eq!(most(&far), most(&moved) + 2 * size_of::<f32>());
        }
    }

    #[test]
    fn phantom_points_stand_in_for_vvar_and_vorg() {
        // The square's top at 1.000 and the bearing of 33 move by 41 at 900, and
        // the end of its advance by −20. Glyph 2 is the same, but its deltas are
        // cut short, and glyph 3 is not there. HarfBuzz 15.2.0 gives the same.
        let mut cut = moving([0, 0, 0, 0, 0, 0, 41, -20], true);
        cut.truncate(12);
        let deltas = [vec![], moving([0, 0, 0, 0, 0, 0, 41, -20], true), cut];
        let mut tables = vmtx();
        tables.push((b"gvar", gvar(&deltas)));
        let glyphs = [vec![], square(), square()];
        let face = face(&glyphs, tables);
        let square = [900.0, 250.0, 1033.0];
        let expected = [[900.0, 250.0, 0.0], square, square, [0.0; 3]];
        assert_eq!(lines(&face, 400.0), expected);
        let cut = [1000.0, 250.0, 1000.0];
        let expected = [expected[0], [931.0, 250.0, 1054.0], cut, [0.0; 3]];
        assert_eq!(lines(&face, 650.0), expected);
        let expected = [expected[0], [961.0, 250.0, 1074.0], cut, [0.0; 3]];
        assert_eq!(lines(&face, 900.0), expected);
        // Each read counts, that of the advance at the first origin too.
        let bold = FaceInstance::new(face, &[(Tag::new(b"wght"), 900.0)]);
        let scratch = &mut Scratch::default();
        bold.vertical_advance(1, scratch);
        let read = scratch.work();
        assert!(read > 0);
        for reads in [2, 1] {
            bold.vertical_origin(1, scratch);
            assert_eq!(scratch.work(), reads * read);
        }
    }
}
