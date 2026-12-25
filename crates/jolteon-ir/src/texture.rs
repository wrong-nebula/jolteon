use crate::{srgb_to_linear, Vec4};
use std::sync::{Arc, OnceLock};

#[inline(always)]
fn srgb_u8_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut a = [0.0f32; 256];
        for i in 0..256 {
            a[i] = srgb_to_linear(i as f32 * (1.0 / 255.0));
        }
        a
    })
}

#[inline(always)]
pub fn srgb_u8_to_linear(v: u8) -> f32 {
    srgb_u8_lut()[v as usize]
}

/// 2D Texture stored in linear f32 RGBA or compact sRGB/linear u8 RGBA (O(1) CoW via `Arc`).
#[derive(Clone, Debug)]
pub struct Texture2D {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub is_srgb: bool,
    /// Interleaved RGBA8 (`width * height * 4`), shared via `Arc` for O(1) scene snapshots & dedup.
    pub rgba8: Arc<Vec<u8>>,
    /// Optional HDR linear f32 RGBA (`width * height * 4`). When non-empty, overrides `rgba8`.
    pub rgba32f: Arc<Vec<f32>>,
}

impl Texture2D {
    pub fn from_rgba8(name: impl Into<String>, width: u32, height: u32, rgba8: Vec<u8>, is_srgb: bool) -> Self {
        Self {
            name: name.into(),
            width,
            height,
            is_srgb,
            rgba8: Arc::new(rgba8),
            rgba32f: Arc::new(Vec::new()),
        }
    }

    pub fn from_shared_rgba8(
        name: impl Into<String>,
        width: u32,
        height: u32,
        rgba8: Arc<Vec<u8>>,
        is_srgb: bool,
    ) -> Self {
        Self {
            name: name.into(),
            width,
            height,
            is_srgb,
            rgba8,
            rgba32f: Arc::new(Vec::new()),
        }
    }

    pub fn from_rgba32f(name: impl Into<String>, width: u32, height: u32, rgba32f: Vec<f32>) -> Self {
        Self {
            name: name.into(),
            width,
            height,
            is_srgb: false,
            rgba8: Arc::new(Vec::new()),
            rgba32f: Arc::new(rgba32f),
        }
    }

    /// Fast single-texel nearest repeat sample (1 cache line, used by Real-Time auxiliary maps).
    #[inline]
    pub fn sample_nearest(&self, u: f32, v: f32) -> Vec4 {
        if self.width == 0 || self.height == 0 {
            return Vec4::new(1.0, 1.0, 1.0, 1.0);
        }
        let u = u - u.floor();
        let v = v - v.floor();
        let x = ((u * self.width as f32) as u32).min(self.width - 1);
        let y = ((v * self.height as f32) as u32).min(self.height - 1);
        let i = ((y * self.width + x) * 4) as usize;
        if !self.rgba32f.is_empty() {
            let d = &self.rgba32f;
            Vec4::new(d[i], d[i + 1], d[i + 2], d[i + 3])
        } else if self.is_srgb {
            let tbl = srgb_u8_lut();
            let d = &self.rgba8;
            Vec4::new(tbl[d[i] as usize], tbl[d[i + 1] as usize], tbl[d[i + 2] as usize], d[i + 3] as f32 * (1.0 / 255.0))
        } else {
            const INV255: f32 = 1.0 / 255.0;
            let d = &self.rgba8;
            Vec4::new(d[i] as f32 * INV255, d[i + 1] as f32 * INV255, d[i + 2] as f32 * INV255, d[i + 3] as f32 * INV255)
        }
    }

    /// Ultra-fast single-byte alpha lookup for `alphaMode: MASK` cutout rays.
    #[inline(always)]
    pub fn sample_alpha_nearest(&self, u: f32, v: f32) -> f32 {
        if self.width == 0 || self.height == 0 { return 1.0; }
        let u = u - u.floor();
        let v = v - v.floor();
        let x = ((u * self.width as f32) as u32).min(self.width - 1);
        let y = ((v * self.height as f32) as u32).min(self.height - 1);
        let i = ((y * self.width + x) * 4 + 3) as usize;
        if !self.rgba32f.is_empty() {
            self.rgba32f[i]
        } else {
            self.rgba8[i] as f32 * (1.0 / 255.0)
        }
    }

    /// Bilinear repeat sample in `[0, 1] × [0, 1]`.
    #[inline]
    pub fn sample_bilinear(&self, u: f32, v: f32) -> Vec4 {
        if self.width == 0 || self.height == 0 {
            return Vec4::new(1.0, 1.0, 1.0, 1.0);
        }
        let u = u - u.floor();
        let v = v - v.floor();
        let w = self.width;
        let h = self.height;
        let fx = u * w as f32 - 0.5;
        let fy = v * h as f32 - 0.5;
        let flx = fx.floor();
        let fly = fy.floor();
        let ix0 = flx as i32;
        let iy0 = fly as i32;
        let x0 = if ix0 < 0 { w - 1 } else if (ix0 as u32) >= w { 0 } else { ix0 as u32 };
        let y0 = if iy0 < 0 { h - 1 } else if (iy0 as u32) >= h { 0 } else { iy0 as u32 };
        let x1 = if x0 + 1 < w { x0 + 1 } else { 0 };
        let y1 = if y0 + 1 < h { y0 + 1 } else { 0 };
        let tx = fx - flx;
        let ty = fy - fly;

        let i00 = ((y0 * w + x0) * 4) as usize;
        let i10 = ((y0 * w + x1) * 4) as usize;
        let i01 = ((y1 * w + x0) * 4) as usize;
        let i11 = ((y1 * w + x1) * 4) as usize;

        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;

        if !self.rgba32f.is_empty() {
            let d = &self.rgba32f;
            Vec4::new(
                d[i00] * w00 + d[i10] * w10 + d[i01] * w01 + d[i11] * w11,
                d[i00 + 1] * w00 + d[i10 + 1] * w10 + d[i01 + 1] * w01 + d[i11 + 1] * w11,
                d[i00 + 2] * w00 + d[i10 + 2] * w10 + d[i01 + 2] * w01 + d[i11 + 2] * w11,
                d[i00 + 3] * w00 + d[i10 + 3] * w10 + d[i01 + 3] * w01 + d[i11 + 3] * w11,
            )
        } else if self.is_srgb {
            const INV255: f32 = 1.0 / 255.0;
            let tbl = srgb_u8_lut();
            let d = &self.rgba8;
            Vec4::new(
                tbl[d[i00] as usize] * w00 + tbl[d[i10] as usize] * w10 + tbl[d[i01] as usize] * w01 + tbl[d[i11] as usize] * w11,
                tbl[d[i00 + 1] as usize] * w00 + tbl[d[i10 + 1] as usize] * w10 + tbl[d[i01 + 1] as usize] * w01 + tbl[d[i11 + 1] as usize] * w11,
                tbl[d[i00 + 2] as usize] * w00 + tbl[d[i10 + 2] as usize] * w10 + tbl[d[i01 + 2] as usize] * w01 + tbl[d[i11 + 2] as usize] * w11,
                (d[i00 + 3] as f32 * w00 + d[i10 + 3] as f32 * w10 + d[i01 + 3] as f32 * w01 + d[i11 + 3] as f32 * w11) * INV255,
            )
        } else {
            const INV255: f32 = 1.0 / 255.0;
            let d = &self.rgba8;
            Vec4::new(
                (d[i00] as f32 * w00 + d[i10] as f32 * w10 + d[i01] as f32 * w01 + d[i11] as f32 * w11) * INV255,
                (d[i00 + 1] as f32 * w00 + d[i10 + 1] as f32 * w10 + d[i01 + 1] as f32 * w01 + d[i11 + 1] as f32 * w11) * INV255,
                (d[i00 + 2] as f32 * w00 + d[i10 + 2] as f32 * w10 + d[i01 + 2] as f32 * w01 + d[i11 + 2] as f32 * w11) * INV255,
                (d[i00 + 3] as f32 * w00 + d[i10 + 3] as f32 * w10 + d[i01 + 3] as f32 * w01 + d[i11 + 3] as f32 * w11) * INV255,
            )
        }
    }

    /// Clamped bilinear alpha sample in `[0, 1] × [0, 1]` (zero border wrap for decal silhouettes).
    #[inline]
    pub fn sample_alpha_clamped(&self, u: f32, v: f32) -> f32 {
        if self.width == 0
            || self.height == 0
            || !(0.0..=1.0).contains(&u)
            || !(0.0..=1.0).contains(&v)
        {
            return 0.0;
        }
        let w = self.width;
        let h = self.height;
        let fx = (u * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
        let fy = (v * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
        let x0 = (fx.floor() as u32).min(w - 1);
        let y0 = (fy.floor() as u32).min(h - 1);
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let i00 = ((y0 * w + x0) * 4 + 3) as usize;
        let i10 = ((y0 * w + x1) * 4 + 3) as usize;
        let i01 = ((y1 * w + x0) * 4 + 3) as usize;
        let i11 = ((y1 * w + x1) * 4 + 3) as usize;

        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;

        if !self.rgba32f.is_empty() {
            let d = &self.rgba32f;
            d[i00] * w00 + d[i10] * w10 + d[i01] * w01 + d[i11] * w11
        } else {
            let d = &self.rgba8;
            (d[i00] as f32 * w00
                + d[i10] as f32 * w10
                + d[i01] as f32 * w01
                + d[i11] as f32 * w11)
                * (1.0 / 255.0)
        }
    }

    /// Halo-free clamped bilinear RGBA decal sample in `[0, 1] × [0, 1]`.
    /// Interpolates alpha-premultiplied linear RGB and un-premultiplies so straight-alpha PNG decals
    /// never exhibit dark fringe halos along anti-aliased glyph or sticker borders.
    #[inline]
    pub fn sample_bilinear_clamped_alpha(&self, u: f32, v: f32) -> Vec4 {
        if self.width == 0
            || self.height == 0
            || !(0.0..=1.0).contains(&u)
            || !(0.0..=1.0).contains(&v)
        {
            return Vec4::new(0.0, 0.0, 0.0, 0.0);
        }
        let w = self.width;
        let h = self.height;
        let fx = (u * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
        let fy = (v * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
        let x0 = (fx.floor() as u32).min(w - 1);
        let y0 = (fy.floor() as u32).min(h - 1);
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let idxs = [
            ((y0 * w + x0) * 4) as usize,
            ((y0 * w + x1) * 4) as usize,
            ((y1 * w + x0) * 4) as usize,
            ((y1 * w + x1) * 4) as usize,
        ];
        let ws = [
            (1.0 - tx) * (1.0 - ty),
            tx * (1.0 - ty),
            (1.0 - tx) * ty,
            tx * ty,
        ];

        let (mut pr, mut pg, mut pb, mut a_sum) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        if !self.rgba32f.is_empty() {
            let d = &self.rgba32f;
            for k in 0..4 {
                let i = idxs[k];
                let a = d[i + 3];
                let wa = ws[k] * a;
                pr += d[i] * wa;
                pg += d[i + 1] * wa;
                pb += d[i + 2] * wa;
                a_sum += wa;
            }
        } else if self.is_srgb {
            const INV255: f32 = 1.0 / 255.0;
            let tbl = srgb_u8_lut();
            let d = &self.rgba8;
            for k in 0..4 {
                let i = idxs[k];
                let a = d[i + 3] as f32 * INV255;
                let wa = ws[k] * a;
                pr += tbl[d[i] as usize] * wa;
                pg += tbl[d[i + 1] as usize] * wa;
                pb += tbl[d[i + 2] as usize] * wa;
                a_sum += wa;
            }
        } else {
            const INV255: f32 = 1.0 / 255.0;
            let d = &self.rgba8;
            for k in 0..4 {
                let i = idxs[k];
                let a = d[i + 3] as f32 * INV255;
                let wa = ws[k] * a;
                pr += (d[i] as f32 * INV255) * wa;
                pg += (d[i + 1] as f32 * INV255) * wa;
                pb += (d[i + 2] as f32 * INV255) * wa;
                a_sum += wa;
            }
        }

        if a_sum > 1e-5 {
            let inv_a = 1.0 / a_sum;
            Vec4::new(pr * inv_a, pg * inv_a, pb * inv_a, a_sum.clamp(0.0, 1.0))
        } else {
            Vec4::new(0.0, 0.0, 0.0, 0.0)
        }
    }
}
