//! Native pure-Rust Intel Open Image Denoise 3 (`KPUNet`) integration.
//!
//! Implements both OIDN 3 viewport filters (`RTViewportSpatialDenoise` and
//! `RTViewportTemporalDenoiseUpscale`) with zero external crate or C++ dependencies,
//! loading official `.tza` weights at runtime to keep Jolteon's core binary ~1 MB.

pub mod cpu;
pub mod math;
pub mod tza;

pub use cpu::{CpuKpuNet, CpuTemporalState, SpatialInputs, TemporalInputs};
pub use tza::{Oidn3ModelKind, Oidn3Weights, TzaError};

use crate::postfx::RenderBuffers;
use jolteon_ir::Vec3;
use std::sync::{Arc, Mutex, OnceLock};

#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

/// Upstream OIDN 3 weights commit pinned in `RenderKit/oidn` (`oidn3` branch).
pub const OIDN3_WEIGHTS_COMMIT: &str = "8dbb37d77409ddc85afe581898600b2d6e175358";

/// Environment variable overriding the spatial `.tza` weights file or directory.
pub const ENV_OIDN3_WEIGHTS: &str = "JOLTEON_OIDN3_WEIGHTS";

/// Environment variable overriding the temporal `.tza` weights file or directory.
pub const ENV_OIDN3_TEMPORAL_WEIGHTS: &str = "JOLTEON_OIDN3_TEMPORAL_WEIGHTS";

/// Environment variable specifying a directory containing OIDN 3 `.tza` weight files.
pub const ENV_OIDN3_WEIGHTS_DIR: &str = "JOLTEON_OIDN3_WEIGHTS_DIR";

/// Return the official upstream download URL for a given OIDN 3 model kind.
#[must_use]
pub fn upstream_weights_url(kind: Oidn3ModelKind) -> String {
    format!(
        "https://media.githubusercontent.com/media/RenderKit/oidn-weights/{OIDN3_WEIGHTS_COMMIT}/{}",
        kind.default_filename()
    )
}

/// Locate a runtime `.tza` weights file for `kind` via env vars and standard local cache paths.
///
/// Search order:
/// 1. `JOLTEON_OIDN3_WEIGHTS` (for `Spatial`) or `JOLTEON_OIDN3_TEMPORAL_WEIGHTS` (for `Temporal`).
///    If the value points to a directory, `<dir>/<default_filename>` is checked.
/// 2. `JOLTEON_OIDN3_WEIGHTS_DIR/<default_filename>` (and `JOLTEON_OIDN3_WEIGHTS/<default_filename>` if a dir).
/// 3. `$JOLTEON_CACHE_DIR/oidn3/<default_filename>`.
/// 4. Platform cache directory (`~/Library/Caches/jolteon/oidn3/` on macOS, `$XDG_CACHE_HOME` or `~/.cache/jolteon/oidn3/` on Unix).
/// 5. Local `./weights/<default_filename>`.
///
/// # Errors
/// Returns an actionable error message naming the expected file, env var, and download URL.
#[cfg(not(target_arch = "wasm32"))]
pub fn resolve_weights_path(kind: Oidn3ModelKind) -> Result<PathBuf, String> {
    let filename = kind.default_filename();
    let specific_env = match kind {
        Oidn3ModelKind::Spatial => ENV_OIDN3_WEIGHTS,
        Oidn3ModelKind::Temporal => ENV_OIDN3_TEMPORAL_WEIGHTS,
    };

    let check_candidate = |p: PathBuf| -> Option<PathBuf> {
        if p.is_file() {
            Some(p)
        } else if p.is_dir() {
            let nested = p.join(filename);
            nested.is_file().then_some(nested)
        } else {
            None
        }
    };

    if let Some(val) = std::env::var_os(specific_env).filter(|s| !s.is_empty()) {
        let p = PathBuf::from(&val);
        if let Some(found) = check_candidate(p.clone()) {
            return Ok(found);
        }
        return Err(format!(
            "{specific_env}='{}' does not contain a valid '{filename}' file",
            p.display()
        ));
    }

    let mut search_dirs: Vec<PathBuf> = Vec::new();
    if let Some(dir) = std::env::var_os(ENV_OIDN3_WEIGHTS_DIR).filter(|s| !s.is_empty()) {
        search_dirs.push(PathBuf::from(dir));
    }
    if kind == Oidn3ModelKind::Temporal {
        if let Some(val) = std::env::var_os(ENV_OIDN3_WEIGHTS).filter(|s| !s.is_empty()) {
            let p = PathBuf::from(val);
            if p.is_dir() {
                search_dirs.push(p);
            } else if let Some(parent) = p.parent() {
                search_dirs.push(parent.to_path_buf());
            }
        }
    }
    if let Some(dir) = std::env::var_os("JOLTEON_CACHE_DIR").filter(|s| !s.is_empty()) {
        search_dirs.push(PathBuf::from(dir).join("oidn3"));
    }
    if cfg!(target_os = "macos") {
        if let Some(home) = std::env::var_os("HOME").filter(|s| !s.is_empty()) {
            search_dirs.push(PathBuf::from(home).join("Library/Caches/jolteon/oidn3"));
        }
    } else {
        if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME").filter(|s| !s.is_empty()) {
            search_dirs.push(PathBuf::from(xdg).join("jolteon/oidn3"));
        }
        if let Some(home) = std::env::var_os("HOME").filter(|s| !s.is_empty()) {
            search_dirs.push(PathBuf::from(home).join(".cache/jolteon/oidn3"));
        }
    }
    search_dirs.push(PathBuf::from("weights"));

    for dir in &search_dirs {
        let candidate = dir.join(filename);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }

    let cache_hint = default_cache_dir()
        .map(|d| d.join(filename).display().to_string())
        .unwrap_or_else(|| format!("weights/{filename}"));
    let url = upstream_weights_url(kind);
    let flag = match kind {
        Oidn3ModelKind::Spatial => "--oidn3-weights",
        Oidn3ModelKind::Temporal => "--oidn3-temporal-weights",
    };
    Err(format!(
        "OIDN 3 weights '{filename}' not found. Pass {flag} <path>, set {specific_env}, \
         or download from {url} to {cache_hint}"
    ))
}

/// Default local cache directory for OIDN 3 `.tza` weights.
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub fn default_cache_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("JOLTEON_CACHE_DIR").filter(|s| !s.is_empty()) {
        return Some(PathBuf::from(dir).join("oidn3"));
    }
    if cfg!(target_os = "macos") {
        return std::env::var_os("HOME")
            .filter(|s| !s.is_empty())
            .map(|h| PathBuf::from(h).join("Library/Caches/jolteon/oidn3"));
    }
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME").filter(|s| !s.is_empty()) {
        return Some(PathBuf::from(xdg).join("jolteon/oidn3"));
    }
    std::env::var_os("HOME")
        .filter(|s| !s.is_empty())
        .map(|h| PathBuf::from(h).join(".cache/jolteon/oidn3"))
}

#[cfg(not(target_arch = "wasm32"))]
type CachedEntry = (PathBuf, Arc<CpuKpuNet>);

#[cfg(not(target_arch = "wasm32"))]
fn cached_cpu_net(kind: Oidn3ModelKind) -> Result<Arc<CpuKpuNet>, String> {
    static SPATIAL_CACHE: OnceLock<Mutex<Option<CachedEntry>>> = OnceLock::new();
    static TEMPORAL_CACHE: OnceLock<Mutex<Option<CachedEntry>>> = OnceLock::new();

    let path = resolve_weights_path(kind)?;
    let cell = match kind {
        Oidn3ModelKind::Spatial => SPATIAL_CACHE.get_or_init(|| Mutex::new(None)),
        Oidn3ModelKind::Temporal => TEMPORAL_CACHE.get_or_init(|| Mutex::new(None)),
    };
    let mut guard = cell.lock().expect("oidn3 cpu cache lock poisoned");
    if let Some((ref cached_path, ref net)) = *guard {
        if cached_path == &path {
            return Ok(Arc::clone(net));
        }
    }
    let weights = Oidn3Weights::from_file(&path).map_err(|e| e.to_string())?;
    if weights.kind != kind {
        return Err(format!(
            "oidn3 weights '{}' are {:?}, expected {:?}",
            path.display(),
            weights.kind,
            kind
        ));
    }
    let net = Arc::new(CpuKpuNet::from_weights(&weights));
    *guard = Some((path, Arc::clone(&net)));
    Ok(net)
}

/// Load OIDN 3 raw weights from the resolved path for `kind` (useful for GPU backends).
///
/// # Errors
/// Returns an error if the weights file cannot be found or parsed.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_weights_for_kind(kind: Oidn3ModelKind) -> Result<(PathBuf, Oidn3Weights), String> {
    let path = resolve_weights_path(kind)?;
    let weights = Oidn3Weights::from_file(&path).map_err(|e| e.to_string())?;
    if weights.kind != kind {
        return Err(format!(
            "oidn3 weights '{}' are {:?}, expected {:?}",
            path.display(),
            weights.kind,
            kind
        ));
    }
    Ok((path, weights))
}

/// Load OIDN 3 weights from an explicit path.
///
/// # Errors
/// Returns an error if reading or parsing fails.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_weights_file(path: &Path) -> Result<Oidn3Weights, String> {
    Oidn3Weights::from_file(path).map_err(|e| e.to_string())
}

/// Denoise a [`RenderBuffers`] in-place using OIDN 3 `RTViewportSpatialDenoise` on CPU.
///
/// # Errors
/// Returns an error if spatial weights are missing/invalid or execution fails.
#[cfg(not(target_arch = "wasm32"))]
pub fn denoise_buffers_spatial_cpu(buf: &mut RenderBuffers) -> Result<(), String> {
    let net = cached_cpu_net(Oidn3ModelKind::Spatial)?;
    denoise_buffers_spatial_with_net(buf, &net)
}

/// Denoise a [`RenderBuffers`] in-place using an already-loaded [`CpuKpuNet`].
///
/// # Errors
/// Returns an error if the model is not spatial or execution fails.
pub fn denoise_buffers_spatial_with_net(
    buf: &mut RenderBuffers,
    net: &CpuKpuNet,
) -> Result<(), String> {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let n = w * h;
    if n == 0 {
        return Ok(());
    }
    let color: Vec<[f32; 3]> = buf.beauty.iter().map(|v| [v.x, v.y, v.z]).collect();
    let albedo: Vec<[f32; 3]> = buf.albedo.iter().map(|v| [v.x, v.y, v.z]).collect();
    let normal: Vec<[f32; 3]> = buf.normal.iter().map(|v| [v.x, v.y, v.z]).collect();
    let out = net.execute_spatial(&SpatialInputs {
        width: w,
        height: h,
        color: &color,
        albedo: &albedo,
        normal: &normal,
        exposure: None,
    })?;
    for (dst, src) in buf.beauty.iter_mut().zip(out.into_iter()) {
        *dst = Vec3::new(src[0], src[1], src[2]);
    }
    Ok(())
}

/// Denoise and optionally upscale a temporal frame on CPU using the cached OIDN 3 temporal model.
///
/// # Errors
/// Returns an error if temporal weights are missing/invalid or execution fails.
#[cfg(not(target_arch = "wasm32"))]
pub fn denoise_temporal_frame_cpu(
    input: &TemporalInputs<'_>,
    state: &mut CpuTemporalState,
) -> Result<Vec<[f32; 3]>, String> {
    let net = cached_cpu_net(Oidn3ModelKind::Temporal)?;
    net.execute_temporal(input, state)
}
