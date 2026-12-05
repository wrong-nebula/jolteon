//! Render synchronized A/B frames. Both panels share the union of the sampled bounds.
use crate::files::{Dir, ResourceDir};
use crate::{
    animation, measure,
    model::*,
    playback::{self, FrameRenderer, Preview},
};
use font8x8::{UnicodeFonts, BASIC_FONTS};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, Write},
    path::Path,
    process::{Command, Stdio},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    fps: u16,
    view: String,
    size: u32,
    #[serde(default)]
    half_speed: bool,
    #[serde(default = "once")]
    passes: u16,
    labels: Option<[String; 2]>,
    measure: Option<measure::Request>,
}
fn once() -> u16 {
    1
}

fn header(size: usize, labels: [&str; 2]) -> Vec<u8> {
    let scale = if size >= 384 { 2 } else { 1 };
    let width = 2 * size;
    let mut pixels = [40, 44, 48, 255].repeat(width * 16 * scale);
    for (panel, text) in labels.iter().enumerate() {
        for (n, ch) in text.chars().take((size - 4) / (8 * scale)).enumerate() {
            let glyph = BASIC_FONTS
                .get(ch)
                .unwrap_or([126, 66, 90, 90, 90, 66, 126, 0]);
            for (y, row) in glyph.iter().enumerate() {
                for x in 0..8 {
                    if row & (1 << x) == 0 {
                        continue;
                    }
                    for dy in 0..scale {
                        let i = 4
                            * (width * ((4 + y) * scale + dy)
                                + panel * size
                                + 2
                                + (8 * n + x) * scale);
                        for pixel in pixels[i..i + 4 * scale].as_chunks_mut::<4>().0 {
                            pixel.copy_from_slice(&[240, 240, 240, 255]);
                        }
                    }
                }
            }
        }
    }
    pixels
}

struct Panels<'a> {
    renderer: FrameRenderer<'a>,
    names: [&'a str; 2],
    end: [f32; 2],
    count: u32,
    passes: u16,
    header: Vec<u8>,
}
impl Panels<'_> {
    fn height(&self) -> u32 {
        let size = self.renderer.preview.size;
        size + self.header.len() as u32 / (8 * size)
    }
    fn frames(
        &self,
        warnings: &mut Vec<Value>,
        mut emit: impl FnMut(&[u8], u32) -> Result<()>,
    ) -> Result<()> {
        let preview = self.renderer.preview;
        let stride = preview.size as usize * 4;
        let mut pair = self.header.clone();
        pair.reserve(2 * preview.size as usize * stride);
        for _ in 0..self.passes {
            for i in 0..self.count {
                let t = i as f32 / f32::from(preview.fps);
                let a = self
                    .renderer
                    .frame(self.names[0], t.min(self.end[0]), false, warnings)?;
                let b = self
                    .renderer
                    .frame(self.names[1], t.min(self.end[1]), false, warnings)?;
                pair.truncate(self.header.len());
                for (left, right) in a.chunks_exact(stride).zip(b.chunks_exact(stride)) {
                    pair.extend_from_slice(left);
                    pair.extend_from_slice(right);
                }
                emit(&pair, i)?;
            }
        }
        Ok(())
    }
    fn png(&self, file: &mut File, rate_divisor: u16, warnings: &mut Vec<Value>) -> Result<()> {
        let preview = self.renderer.preview;
        let mut enc = png::Encoder::new(file, preview.size * 2, self.height());
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        enc.set_animated(self.count * u32::from(self.passes), 1)
            .map_err(|e| e.to_string())?;
        let mut writer = enc.write_header().map_err(|e| e.to_string())?;
        self.frames(warnings, |pixels, i| {
            let end = self.end[0].max(self.end[1]);
            let t = i as f32 / f32::from(preview.fps);
            let remaining = (end - t) * f32::from(preview.fps);
            let delay = if remaining > 0. && remaining < 1. - 1e-5 {
                let seconds = f32::from(rate_divisor) * (end - t);
                let denom = (65535. / seconds.max(1.)).floor() as u16;
                ((seconds * f32::from(denom)).round().max(1.) as u16, denom)
            } else {
                (rate_divisor, preview.fps)
            };
            writer
                .set_frame_delay(delay.0, delay.1)
                .map_err(|e| e.to_string())?;
            writer.write_image_data(pixels).map_err(|e| e.to_string())
        })?;
        writer.finish().map_err(|e| e.to_string())
    }
    fn mp4(&self, file: &File, rate_divisor: u16, warnings: &mut Vec<Value>) -> Result<()> {
        let preview = self.renderer.preview;
        // Resolve only host tool directories. A relative or empty PATH entry can point
        // inside the asset workspace, which is not a source of executables.
        let path = std::env::var_os("PATH").unwrap_or_default();
        let exe = format!("ffmpeg{}", std::env::consts::EXE_SUFFIX);
        let encoder = std::env::split_paths(&path)
            .filter(|dir| dir.is_absolute())
            .map(|dir| dir.join(&exe))
            .find(|p| p.is_file())
            .ok_or("FFmpeg is required for MP4; install it on the host PATH or choose .png")?;
        let mut child = Command::new(encoder)
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgba",
                "-video_size",
                &format!("{}x{}", preview.size * 2, self.height()),
                "-framerate",
                &format!("{}/{}", preview.fps, rate_divisor),
                "-i",
                "pipe:0",
                "-an",
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v",
                "libx264",
                "-bf",
                "0",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "frag_keyframe+empty_moov+default_base_moof",
                "-f",
                "mp4",
                "pipe:1",
            ])
            .stdin(Stdio::piped())
            .stdout(file.try_clone().map_err(|e| e.to_string())?)
            .spawn()
            .map_err(|e| format!("could not start FFmpeg for MP4: {e}"))?;
        let mut stdin = child.stdin.take().expect("piped stdin");
        let result = self.frames(warnings, |pixels, _| {
            stdin
                .write_all(pixels)
                .map_err(|e| format!("FFmpeg input: {e}"))
        });
        drop(stdin);
        if result.is_err() {
            let _ = child.kill();
        }
        let status = child.wait().map_err(|e| e.to_string())?;
        result?;
        if !status.success() {
            return Err(format!("FFmpeg exited with {status}"));
        }
        Ok(())
    }
}

pub fn compare(
    a: &Asset,
    mesh: &str,
    names: [&str; 2],
    options: Options,
    dir: &ResourceDir,
    output: (&Dir, &Path, bool),
    warnings: &mut Vec<Value>,
) -> Result<Value> {
    let (root, path, overwrite) = output;
    let ext = path.extension().and_then(|x| x.to_str()).unwrap_or("");
    if !matches!(ext, "png" | "mp4") {
        return Err("comparison output must end in .png or .mp4".into());
    }
    let preview = Preview::new(options.fps, &options.view, options.size)?;
    let get_end = |name: &str| {
        a.clips
            .get(name)
            .map(|t| animation::duration(t))
            .ok_or_else(|| format!("unknown clip '{name}'"))
    };
    let end = [get_end(names[0])?, get_end(names[1])?];
    let duration = end[0].max(end[1]);
    let intervals = playback::frame_count(duration, options.fps)?;
    let include_end = (0..2).any(|i| end[i] == duration && !a.looping.contains(names[i]));
    let count = intervals + u32::from(duration > 0. && include_end);
    let total = count
        .checked_mul(u32::from(options.passes))
        .filter(|n| (1..=1_000_000).contains(n))
        .ok_or("invalid total comparison frame count")?;
    let request = options.measure.unwrap_or_else(|| measure::Request {
        fps: options.fps,
        joints: a.bones.iter().map(|b| b.name.clone()).collect(),
        relative_to: None,
        transforms: false,
        crossings: vec![],
    });
    let before = measure::sample(a, names[0], &request, false)?;
    let after = measure::sample(a, names[1], &request, false)?;
    let delta: BTreeMap<_, _> = before
        .positions
        .iter()
        .map(|(name, r)| (name, after.positions[name].range - r.range))
        .collect();
    let peak = measure::peak_differences(a, names, end, &request)?;
    let mut bounds = jolteon_ir::Aabb::EMPTY;
    for i in 0..count {
        let t = i as f32 / f32::from(options.fps);
        for (name, &end) in names.iter().zip(&end) {
            playback::grow_bounds(a, mesh, name, t.min(end), false, &mut bounds)?;
        }
    }
    let labels = options
        .labels
        .as_ref()
        .map_or(names, |[l, r]| [l.as_str(), r.as_str()]);
    let panels = Panels {
        renderer: FrameRenderer {
            asset: a,
            mesh,
            preview,
            bounds,
            dir,
        },
        names,
        end,
        count,
        passes: options.passes,
        header: header(options.size as usize, labels),
    };
    let rate_divisor = if options.half_speed { 2 } else { 1 };
    crate::files::publish_with(root, path, overwrite, |file| {
        match ext {
            "mp4" => panels.mp4(file, rate_divisor, warnings),
            _ => panels.png(file, rate_divisor, warnings),
        }
        .map_err(io::Error::other)
    })
    .map_err(|e| e.to_string())?;
    Ok(
        json!({"frames":total,"source_fps":options.fps,"half_speed":options.half_speed,"passes":options.passes,"labels":labels,"view":options.view,
        "before":before,"after":after,"position_range_delta":delta,"peak_position_difference":peak}),
    )
}
