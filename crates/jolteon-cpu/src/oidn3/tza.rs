//! Intel Open Image Denoise 3 Tensor Archive (`.tza`) v3 parser and model weight representation.

use std::collections::HashMap;
use std::fmt;

const TZA_MAGIC: u16 = 0x41D7;
const TZA_MAJOR_VERSION: u8 = 3;
const MAX_TENSOR_DIM: u32 = 1 << 30;

/// Error returned when parsing or validating an OIDN 3 `.tza` weights file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TzaError {
    message: String,
}

impl TzaError {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for TzaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for TzaError {}

/// Which OIDN 3 viewport model a `.tza` file encodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Oidn3ModelKind {
    /// `RTViewportSpatialDenoise`: 9-channel input (`color + albedo + normal`), 5×5 kernel prediction.
    Spatial,
    /// `RTViewportTemporalDenoiseUpscale`: 26-channel recurrent input, 3×3 kernel prediction + 3×3 learned resample.
    Temporal,
}

impl Oidn3ModelKind {
    /// Kernel-prediction filter side length `K` (`5` for spatial, `3` for temporal).
    #[must_use]
    pub const fn filter_k(self) -> usize {
        match self {
            Self::Spatial => 5,
            Self::Temporal => 3,
        }
    }

    /// Number of feature-extractor input channels (`9` for spatial, `26` for temporal).
    #[must_use]
    pub const fn in_channels(self) -> usize {
        match self {
            Self::Spatial => 9,
            Self::Temporal => 26,
        }
    }

    /// Default upstream `.tza` filename for this model kind.
    #[must_use]
    pub const fn default_filename(self) -> &'static str {
        match self {
            Self::Spatial => "rtvsd_col_alb_nrm_i8.tza",
            Self::Temporal => "rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza",
        }
    }
}

/// Unquantized 1×1 FP16-weight / FP32-bias convolution used by the input embedding MLP.
#[derive(Clone, Debug)]
pub struct EmbedConvWeights {
    pub out_c: usize,
    pub in_c: usize,
    /// Raw IEEE-754 half-precision bits in `[out_c, in_c]` (`oihw` with `h=w=1`) order.
    pub weight_f16: Vec<u16>,
    /// Per-output-channel FP32 bias.
    pub bias: Vec<f32>,
}

/// INT8-weight convolution with per-output-channel FP32 scale and bias.
#[derive(Clone, Debug)]
pub struct QConvWeights {
    pub out_c: usize,
    pub in_c: usize,
    pub kh: usize,
    pub kw: usize,
    /// Signed 8-bit weights in `[out_c, in_c, kh, kw]` (`oihw`) order.
    pub weight_i8: Vec<i8>,
    /// Per-output-channel FP32 scale (already folds input/weight/norm/output scales).
    pub scale: Vec<f32>,
    /// Per-output-channel FP32 bias (already folds norm and output scale).
    pub bias: Vec<f32>,
}

/// Encoder block weights: `spat_conv` (3×3), `expd_conv` (1×1), `proj_conv` (1×1 + residual).
#[derive(Clone, Debug)]
pub struct EncoderBlockWeights {
    pub spat: QConvWeights,
    pub expd: QConvWeights,
    pub proj: QConvWeights,
    pub residual_scale: f32,
}

/// Bottleneck second block weights: `spat_conv` (3×3) + `fe_conv` (1×1 -> 2×2 pixel shuffle).
#[derive(Clone, Debug)]
pub struct BottleneckOutWeights {
    pub spat: QConvWeights,
    pub fe: QConvWeights,
}

/// Decoder middle block weights (`dec3`, `dec2`, `dec1`): skip add + `spat` + `expd` + `proj` + `fe`.
#[derive(Clone, Debug)]
pub struct DecoderBlockWeights {
    pub up_scale: f32,
    pub skip_scale: f32,
    pub spat: QConvWeights,
    pub expd: QConvWeights,
    pub proj: QConvWeights,
    pub residual_scale: f32,
    pub fe: QConvWeights,
}

/// Finest decoder block weights (`dec0`): skip add + `spat` + `expd` + `fe` (no `proj`).
#[derive(Clone, Debug)]
pub struct DecoderFinestWeights {
    pub up_scale: f32,
    pub skip_scale: f32,
    pub spat: QConvWeights,
    pub expd: QConvWeights,
    pub fe: QConvWeights,
}

/// Complete validated OIDN 3 `KPUNet` model weights parsed from a `.tza` archive.
#[derive(Clone, Debug)]
pub struct Oidn3Weights {
    pub kind: Oidn3ModelKind,
    /// Temporal history retention cap (`1.0` for spatial, `1 - 1/N` e.g. `0.96875` for temporal).
    pub accum_scale: f32,
    /// Relative depth separation threshold for temporal disocclusion (`0.0125`).
    pub disocclusion_threshold: f32,
    pub embed_a: EmbedConvWeights,
    pub embed_b: EmbedConvWeights,
    pub enc: [EncoderBlockWeights; 4],
    pub enc4a: QConvWeights,
    pub enc4b: BottleneckOutWeights,
    /// Ordered coarse-to-fine: `[dec3, dec2, dec1]`.
    pub dec: [DecoderBlockWeights; 3],
    pub dec0: DecoderFinestWeights,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RawDtype {
    F32,
    F16,
    I8,
    U8,
}

impl RawDtype {
    const fn elem_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::I8 | Self::U8 => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RawLayout {
    X,
    Oihw,
}

struct RawTensor<'a> {
    dims: Vec<usize>,
    layout: RawLayout,
    dtype: RawDtype,
    data: &'a [u8],
}

fn read_slice<'a>(blob: &'a [u8], cursor: &mut usize, len: usize) -> Result<&'a [u8], TzaError> {
    let end = cursor
        .checked_add(len)
        .ok_or_else(|| TzaError::new("tza cursor overflow"))?;
    if end > blob.len() {
        return Err(TzaError::new("truncated or corrupted tza weights blob"));
    }
    let out = &blob[*cursor..end];
    *cursor = end;
    Ok(out)
}

fn read_u8(blob: &[u8], cursor: &mut usize) -> Result<u8, TzaError> {
    Ok(read_slice(blob, cursor, 1)?[0])
}

fn read_u16(blob: &[u8], cursor: &mut usize) -> Result<u16, TzaError> {
    let b = read_slice(blob, cursor, 2)?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

fn read_u32(blob: &[u8], cursor: &mut usize) -> Result<u32, TzaError> {
    let b = read_slice(blob, cursor, 4)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_u64(blob: &[u8], cursor: &mut usize) -> Result<u64, TzaError> {
    let b = read_slice(blob, cursor, 8)?;
    Ok(u64::from_le_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
    ]))
}

fn parse_raw_tza(blob: &[u8]) -> Result<HashMap<String, RawTensor<'_>>, TzaError> {
    let mut cursor = 0usize;
    let magic = read_u16(blob, &mut cursor)?;
    if magic != TZA_MAGIC {
        return Err(TzaError::new(format!(
            "invalid tza magic 0x{magic:04x}, expected 0x{TZA_MAGIC:04x}"
        )));
    }
    let major = read_u8(blob, &mut cursor)?;
    let _minor = read_u8(blob, &mut cursor)?;
    if major != TZA_MAJOR_VERSION {
        return Err(TzaError::new(format!(
            "unsupported tza major version {major}, expected {TZA_MAJOR_VERSION}"
        )));
    }
    let table_offset = read_u64(blob, &mut cursor)?;
    let table_off = usize::try_from(table_offset)
        .map_err(|_| TzaError::new("tza table offset exceeds addressable range"))?;
    if table_off > blob.len() || blob.len() - table_off < 4 {
        return Err(TzaError::new("tza table offset out of bounds"));
    }
    cursor = table_off;

    let num_tensors = read_u32(blob, &mut cursor)? as usize;
    let mut map = HashMap::with_capacity(num_tensors);

    for _ in 0..num_tensors {
        let name_len = read_u16(blob, &mut cursor)? as usize;
        let name_bytes = read_slice(blob, &mut cursor, name_len)?;
        let name = std::str::from_utf8(name_bytes)
            .map_err(|_| TzaError::new("invalid utf-8 tensor name in tza"))?
            .to_owned();

        let ndims = read_u8(blob, &mut cursor)? as usize;
        let mut dims = Vec::with_capacity(ndims);
        let mut numel: u64 = 1;
        for _ in 0..ndims {
            let d = read_u32(blob, &mut cursor)?;
            if d == 0 || d > MAX_TENSOR_DIM {
                return Err(TzaError::new(format!(
                    "invalid tensor dimension {d} for '{name}'"
                )));
            }
            numel = numel
                .checked_mul(u64::from(d))
                .ok_or_else(|| TzaError::new(format!("tensor size overflow for '{name}'")))?;
            dims.push(d as usize);
        }

        let layout_bytes = read_slice(blob, &mut cursor, ndims)?;
        let layout = match layout_bytes {
            b"x" => RawLayout::X,
            b"oihw" => RawLayout::Oihw,
            _ => {
                return Err(TzaError::new(format!(
                    "unsupported tensor layout for '{name}'"
                )))
            }
        };

        let dtype = match read_u8(blob, &mut cursor)? {
            b'f' => RawDtype::F32,
            b'h' => RawDtype::F16,
            b'b' => RawDtype::I8,
            b'B' => RawDtype::U8,
            other => {
                return Err(TzaError::new(format!(
                    "unsupported tensor dtype byte {other} for '{name}'"
                )))
            }
        };

        let compression = read_u8(blob, &mut cursor)?;
        if compression != 0 {
            return Err(TzaError::new(format!(
                "unsupported tensor compression {compression} for '{name}'"
            )));
        }

        let tensor_offset = read_u64(blob, &mut cursor)?;
        let tensor_size = read_u64(blob, &mut cursor)?;
        let expected_size = numel
            .checked_mul(dtype.elem_bytes() as u64)
            .ok_or_else(|| TzaError::new(format!("byte size overflow for '{name}'")))?;
        if tensor_size != expected_size {
            return Err(TzaError::new(format!(
                "unexpected tensor byte size for '{name}': got {tensor_size}, expected {expected_size}"
            )));
        }
        let off = usize::try_from(tensor_offset)
            .map_err(|_| TzaError::new(format!("tensor offset overflow for '{name}'")))?;
        let sz = usize::try_from(tensor_size)
            .map_err(|_| TzaError::new(format!("tensor size overflow for '{name}'")))?;
        let end = off
            .checked_add(sz)
            .ok_or_else(|| TzaError::new(format!("tensor range overflow for '{name}'")))?;
        if end > blob.len() {
            return Err(TzaError::new(format!(
                "tensor data out of bounds for '{name}'"
            )));
        }

        map.insert(
            name,
            RawTensor {
                dims,
                layout,
                dtype,
                data: &blob[off..end],
            },
        );
    }

    Ok(map)
}

fn get_tensor<'a>(
    map: &'a HashMap<String, RawTensor<'a>>,
    name: &str,
) -> Result<&'a RawTensor<'a>, TzaError> {
    map.get(name)
        .ok_or_else(|| TzaError::new(format!("missing required tensor '{name}' in oidn3 tza")))
}

fn decode_f32_vec(t: &RawTensor<'_>, name: &str, expected_len: usize) -> Result<Vec<f32>, TzaError> {
    if t.layout != RawLayout::X || t.dtype != RawDtype::F32 || t.dims.as_slice() != [expected_len] {
        return Err(TzaError::new(format!(
            "tensor '{name}' has unexpected shape/type {:?}/{:?}, expected [{expected_len}]/f32",
            t.dims, t.dtype
        )));
    }
    let mut out = Vec::with_capacity(expected_len);
    for &chunk in t.data.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(chunk));
    }
    Ok(out)
}

fn decode_scalar_f32(map: &HashMap<String, RawTensor<'_>>, name: &str) -> Result<f32, TzaError> {
    let t = get_tensor(map, name)?;
    let v = decode_f32_vec(t, name, 1)?;
    Ok(v[0])
}

fn decode_embed_conv(
    map: &HashMap<String, RawTensor<'_>>,
    prefix: &str,
    expected_out_c: usize,
    expected_in_c: usize,
) -> Result<EmbedConvWeights, TzaError> {
    let w_name = format!("{prefix}.weight");
    let b_name = format!("{prefix}.bias");
    let wt = get_tensor(map, &w_name)?;
    if wt.layout != RawLayout::Oihw
        || wt.dtype != RawDtype::F16
        || wt.dims.as_slice() != [expected_out_c, expected_in_c, 1, 1]
    {
        return Err(TzaError::new(format!(
            "tensor '{w_name}' has unexpected shape/type {:?}/{:?}, expected [{expected_out_c}, {expected_in_c}, 1, 1]/f16",
            wt.dims, wt.dtype
        )));
    }
    let mut weight_f16 = Vec::with_capacity(expected_out_c * expected_in_c);
    for &chunk in wt.data.as_chunks::<2>().0 {
        weight_f16.push(u16::from_le_bytes(chunk));
    }
    let bias = decode_f32_vec(get_tensor(map, &b_name)?, &b_name, expected_out_c)?;
    Ok(EmbedConvWeights {
        out_c: expected_out_c,
        in_c: expected_in_c,
        weight_f16,
        bias,
    })
}

fn decode_qconv(
    map: &HashMap<String, RawTensor<'_>>,
    prefix: &str,
    expected_out_c: usize,
    expected_in_c: usize,
    expected_k: usize,
) -> Result<QConvWeights, TzaError> {
    let w_name = format!("{prefix}.weight");
    let s_name = format!("{prefix}.scale");
    let b_name = format!("{prefix}.bias");
    let wt = get_tensor(map, &w_name)?;
    if wt.layout != RawLayout::Oihw
        || wt.dtype != RawDtype::I8
        || wt.dims.as_slice() != [expected_out_c, expected_in_c, expected_k, expected_k]
    {
        return Err(TzaError::new(format!(
            "tensor '{w_name}' has unexpected shape/type {:?}/{:?}, expected [{expected_out_c}, {expected_in_c}, {expected_k}, {expected_k}]/i8",
            wt.dims, wt.dtype
        )));
    }
    let weight_i8: Vec<i8> = wt.data.iter().map(|&b| b as i8).collect();
    let scale = decode_f32_vec(get_tensor(map, &s_name)?, &s_name, expected_out_c)?;
    let bias = decode_f32_vec(get_tensor(map, &b_name)?, &b_name, expected_out_c)?;
    Ok(QConvWeights {
        out_c: expected_out_c,
        in_c: expected_in_c,
        kh: expected_k,
        kw: expected_k,
        weight_i8,
        scale,
        bias,
    })
}

fn decode_enc_block(
    map: &HashMap<String, RawTensor<'_>>,
    name: &str,
    in_c: usize,
    out_c: usize,
) -> Result<EncoderBlockWeights, TzaError> {
    let hidden_c = out_c * 2;
    let spat = decode_qconv(map, &format!("{name}.spat_conv"), out_c, in_c, 3)?;
    let expd = decode_qconv(map, &format!("{name}.expd_conv"), hidden_c, out_c, 1)?;
    let proj = decode_qconv(map, &format!("{name}.proj_conv"), out_c, hidden_c, 1)?;
    let residual_scale = decode_scalar_f32(map, &format!("{name}.proj_conv.residual_scale"))?;
    Ok(EncoderBlockWeights {
        spat,
        expd,
        proj,
        residual_scale,
    })
}

fn decode_dec_block(
    map: &HashMap<String, RawTensor<'_>>,
    name: &str,
    add_name: &str,
    in_c: usize,
    out_c: usize,
    fe_raw_c: usize,
) -> Result<DecoderBlockWeights, TzaError> {
    let hidden_c = out_c * 2;
    let up_scale = decode_scalar_f32(map, &format!("{add_name}.up_scale"))?;
    let skip_scale = decode_scalar_f32(map, &format!("{add_name}.skip_scale"))?;
    let spat = decode_qconv(map, &format!("{name}.spat_conv"), out_c, in_c, 3)?;
    let expd = decode_qconv(map, &format!("{name}.expd_conv"), hidden_c, out_c, 1)?;
    let proj = decode_qconv(map, &format!("{name}.proj_conv"), out_c, hidden_c, 1)?;
    let residual_scale = decode_scalar_f32(map, &format!("{name}.proj_conv.residual_scale"))?;
    let fe = decode_qconv(map, &format!("{name}.fe_conv"), fe_raw_c, out_c, 1)?;
    Ok(DecoderBlockWeights {
        up_scale,
        skip_scale,
        spat,
        expd,
        proj,
        residual_scale,
        fe,
    })
}

impl Oidn3Weights {
    /// Parse and validate OIDN 3 `KPUNet` weights from raw `.tza` bytes.
    ///
    /// Automatically detects whether the archive is `RTViewportSpatialDenoise` (9-ch, K=5)
    /// or `RTViewportTemporalDenoiseUpscale` (26-ch, K=3).
    ///
    /// # Errors
    /// Returns [`TzaError`] if the header, bounds, tensor shapes, or model constants are invalid.
    pub fn from_bytes(blob: &[u8]) -> Result<Self, TzaError> {
        let map = parse_raw_tza(blob)?;

        let embed_w = get_tensor(&map, "embed.conv_a.weight")?;
        if embed_w.dims.len() != 4 {
            return Err(TzaError::new("embed.conv_a.weight must be 4D oihw"));
        }
        let kind = match embed_w.dims[1] {
            9 => Oidn3ModelKind::Spatial,
            26 => Oidn3ModelKind::Temporal,
            other => {
                return Err(TzaError::new(format!(
                    "unsupported oidn3 input channel count {other} (expected 9 for spatial or 26 for temporal)"
                )))
            }
        };

        let (accum_scale, disocclusion_threshold) = match kind {
            Oidn3ModelKind::Spatial => (1.0f32, 0.0125f32),
            Oidn3ModelKind::Temporal => {
                let accum = decode_scalar_f32(&map, "accum_scale")?;
                let disocc = decode_scalar_f32(&map, "disocclusion_threshold")?;
                if !(0.0..=1.0).contains(&accum) {
                    return Err(TzaError::new(format!("invalid accum_scale {accum}")));
                }
                if !(disocc > 0.0 && disocc.is_finite()) {
                    return Err(TzaError::new(format!(
                        "invalid disocclusion_threshold {disocc}"
                    )));
                }
                (accum, disocc)
            }
        };

        let k = kind.filter_k();
        let coarsest_raw_fe = k * k * 4;
        let middle_raw_fe = (k * k + 5) * 4;
        let finest_raw_fe = match kind {
            Oidn3ModelKind::Spatial => (k * k + 5) * 4, // 30 * 4 = 120
            Oidn3ModelKind::Temporal => (k * k + 5 + 16) * 4, // 30 * 4 = 120
        };

        let embed_a = decode_embed_conv(&map, "embed.conv_a", 64, kind.in_channels())?;
        let embed_b = decode_embed_conv(&map, "embed.conv_b", 32, 64)?;

        let enc0 = decode_enc_block(&map, "enc0", 128, 96)?;
        let enc1 = decode_enc_block(&map, "enc1", 96, 96)?;
        let enc2 = decode_enc_block(&map, "enc2", 96, 128)?;
        let enc3 = decode_enc_block(&map, "enc3", 128, 128)?;

        let enc4a = decode_qconv(&map, "enc4a.spat_conv", 192, 128, 3)?;
        let enc4b = BottleneckOutWeights {
            spat: decode_qconv(&map, "enc4b.spat_conv", 128, 192, 3)?,
            fe: decode_qconv(&map, "enc4b.fe_conv", coarsest_raw_fe, 128, 1)?,
        };

        let dec3 = decode_dec_block(&map, "dec3", "dec_add3", 128, 96, middle_raw_fe)?;
        let dec2 = decode_dec_block(&map, "dec2", "dec_add2", 96, 96, middle_raw_fe)?;
        let dec1 = decode_dec_block(&map, "dec1", "dec_add1", 96, 128, middle_raw_fe)?;

        let dec0 = DecoderFinestWeights {
            up_scale: decode_scalar_f32(&map, "dec_add0.up_scale")?,
            skip_scale: decode_scalar_f32(&map, "dec_add0.skip_scale")?,
            spat: decode_qconv(&map, "dec0.spat_conv", 128, 128, 3)?,
            expd: decode_qconv(&map, "dec0.expd_conv", 256, 128, 1)?,
            fe: decode_qconv(&map, "dec0.fe_conv", finest_raw_fe, 256, 1)?,
        };

        Ok(Self {
            kind,
            accum_scale,
            disocclusion_threshold,
            embed_a,
            embed_b,
            enc: [enc0, enc1, enc2, enc3],
            enc4a,
            enc4b,
            dec: [dec3, dec2, dec1],
            dec0,
        })
    }

    /// Load and parse OIDN 3 weights from a `.tza` file on disk.
    ///
    /// # Errors
    /// Returns [`TzaError`] if reading the file or parsing the TZA archive fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self, TzaError> {
        let p = path.as_ref();
        let bytes = std::fs::read(p)
            .map_err(|e| TzaError::new(format!("read oidn3 weights '{}': {e}", p.display())))?;
        Self::from_bytes(&bytes)
    }
}
