//! Evaluate a saved Blender scene in a separate background process and import its GLB.
use crate::film::Film;
use crate::loaders::load_glb_file;
use jolteon_ir::{fnv1a_64, Scene};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

const EXPORTER: &str = concat!(
    include_str!("blender_shader.py"),
    "\n",
    include_str!("blender_export.py")
);
const RECORDER: &str = include_str!("blender_film.py");
static JOB_ID: AtomicU64 = AtomicU64::new(0);

fn binary() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("BLENDER_BIN") {
        return Some(path.into());
    }
    let mac = Path::new("/Applications/Blender.app/Contents/MacOS/Blender");
    if mac.is_file() {
        return Some(mac.into());
    }
    let name = if cfg!(windows) {
        "blender.exe"
    } else {
        "blender"
    };
    std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|dir| dir.join(name))
        .find(|path| path.is_file())
}

/// Whether file imports can use Blender's evaluated scene rather than native static geometry.
pub fn available() -> bool {
    binary().is_some()
}

pub(crate) struct Job(PathBuf);
impl Drop for Job {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

impl Job {
    fn create(cache: &Path) -> Result<Self, String> {
        let temp = cache.join(format!(
            ".job-{}-{}",
            std::process::id(),
            JOB_ID.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&temp).map_err(|e| format!("create Blender export job: {e}"))?;
        temp.canonicalize().map(Self).map_err(|e| e.to_string())
    }
}

fn run_blender(command: &mut Command, output: &Path) -> Result<(), String> {
    let run = command
        .output()
        .map_err(|e| format!("start Blender ({:?}): {e}", command.get_program()))?;
    if run.status.success() && output.is_file() {
        return Ok(());
    }
    let log = format!(
        "{}\n{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    if let Some(reason) = log.lines().rev().find(|line| {
        line.split_once(": ")
            .is_some_and(|(kind, _)| kind != "Error" && kind.ends_with("Error"))
    }) {
        return Err(format!("Blender scene export failed: {reason}"));
    }
    let lines: Vec<_> = log.lines().rev().take(18).collect();
    Err(format!(
        "Blender scene export failed:\n{}",
        lines.into_iter().rev().collect::<Vec<_>>().join("\n")
    ))
}

/// What to play while recording an animation.
pub enum Timeline<'a> {
    /// A Python script that builds a scene and renders it, with the arguments after `--`.
    /// Its render calls are recorded instead of executed.
    Script(&'a [String]),
    /// First frame, last frame and step of a saved scene.
    Frames(i32, i32, i32),
}

/// Record every frame of an animation and load its geometry. Scripts can depend on anything,
/// so unlike `load` nothing is cached between runs.
pub fn load_film(scene: &mut Scene, path: &Path, alias: &str, timeline: Timeline) -> Result<(Vec<usize>, Film), String> {
    let executable = binary().ok_or("install Blender or set BLENDER_BIN to its executable")?;
    let path = std::path::absolute(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !path.is_file() {
        return Err(format!("{}: no such file", path.display()));
    }
    let cache = PathBuf::from(".jolteon_cache");
    std::fs::create_dir_all(&cache).map_err(|e| format!("create Blender cache: {e}"))?;
    let job = Job::create(&cache)?;
    let recorder = job.0.join("record.py");
    std::fs::write(&recorder, [EXPORTER, RECORDER].join("\n")).map_err(|e| format!("write Blender recorder: {e}"))?;
    let mut command = Command::new(&executable);
    command.args(["--background", "--factory-startup"]).env("JOLTEON_FILM_JOB", &job.0);
    if let Timeline::Frames(first, last, step) = timeline {
        command.arg("--disable-autoexec").arg(&path).env("JOLTEON_FILM_FRAMES", format!("{first},{last},{step}"));
    }
    command.args(["--python-exit-code", "1", "--python"]).arg(&recorder);
    if let Timeline::Script(args) = timeline {
        command.env("JOLTEON_FILM_SCRIPT", &path).arg("--").args(args);
    }
    let frames = job.0.join("frames.json");
    run_blender(&mut command, &frames)?;
    let objects = load_glb_file(scene, &job.0.join("scene.glb"), alias)?;
    let mut film = Film::load(&frames, scene, &objects)?;
    film._files = Some(job);
    film.begin(scene, 0);
    film.pose(scene, 0, 0.0);
    Ok((objects, film))
}

use std::time::UNIX_EPOCH;

fn fingerprint_dep(path: &Path) -> String {
    match std::fs::metadata(path) {
        Ok(meta) => {
            if meta.is_dir() {
                format!("D\t{}", path.display())
            } else {
                let (secs, nanos) = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| (d.as_secs(), d.subsec_nanos()))
                    .unwrap_or((0, 0));
                format!("F\t{}\t{secs}\t{nanos}\t{}", meta.len(), path.display())
            }
        }
        Err(_) => format!("M\t{}", path.display()),
    }
}

fn cache_deps_valid(deps_manifest: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(deps_manifest) else {
        return true;
    };
    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        let path_str = match line.split_once('\t') {
            Some(("M" | "D", p)) => p,
            Some(("F", rest)) => {
                let mut parts = rest.splitn(4, '\t');
                let _len = parts.next();
                let _secs = parts.next();
                let _nanos = parts.next();
                match parts.next() {
                    Some(p) => p,
                    None => return false,
                }
            }
            _ => return false,
        };
        if fingerprint_dep(Path::new(path_str)) != line {
            return false;
        }
    }
    true
}

/// Import material slots, evaluated surfaces and the active camera without modifying the blend file.
pub fn load(scene: &mut Scene, path: &Path, alias: &str) -> Result<Vec<usize>, String> {
    let executable = binary().ok_or("install Blender or set BLENDER_BIN to its executable")?;
    // Blender resolves // resources against the spelling of the blend path, including symlinks.
    let path = std::path::absolute(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let raw = std::fs::read(&path).map_err(|e| e.to_string())?;
    let cache = PathBuf::from(".jolteon_cache");
    std::fs::create_dir_all(&cache).map_err(|e| format!("create Blender cache: {e}"))?;
    let version = std::fs::metadata(&executable)
        .and_then(|m| m.modified())
        .ok();
    let key = format!(
        "{:016x}-{:016x}",
        fnv1a_64(&raw),
        fnv1a_64(
            format!(
                "{}:{:?}:{:?}:{EXPORTER}",
                path.display(),
                executable,
                version
            )
            .as_bytes()
        )
    );
    let cached = cache.join(format!("{key}.glb"));
    let cached_deps = cache.join(format!("{key}.deps"));
    if cached.is_file() && cache_deps_valid(&cached_deps) {
        return load_glb_file(scene, &cached, alias);
    }

    let job = Job::create(&cache)?;
    let output = job.0.join("scene.glb");
    let script = job.0.join("export.py");
    std::fs::write(&script, EXPORTER.to_owned() + "\nexport(Path(sys.argv[sys.argv.index(\"--\") + 1]))\n")
        .map_err(|e| format!("write Blender exporter: {e}"))?;
    run_blender(
        Command::new(&executable)
            .args(["--background", "--factory-startup", "--disable-autoexec"])
            .arg(path)
            .args(["--python-exit-code", "1", "--python"])
            .arg(&script)
            .arg("--")
            .arg(&output),
        &output,
    )?;
    let objects = load_glb_file(scene, &output, alias)?;
    // Publish any packed/transcoded world HDRI sidecar next to the cached GLB and include it
    // in the dependency manifest so missing or modified sidecars invalidate the cache cleanly.
    let mut sidecar_deps: Vec<PathBuf> = Vec::new();
    for ext in ["exr", "hdr", "pic", "png", "jpg", "jpeg"] {
        let src = output.with_extension(format!("world.{ext}"));
        if src.is_file() {
            let dst = cached.with_extension(format!("world.{ext}"));
            if std::fs::rename(&src, &dst).is_ok() || dst.is_file() {
                sidecar_deps.push(std::path::absolute(&dst).unwrap_or(dst));
            }
        }
    }
    // Record external dependency fingerprints (existence, size, mtime) so scenes with
    // external textures or stale authoring paths can still reuse the evaluated GLB safely
    // and invalidate automatically whenever any referenced asset changes.
    let deps_raw = std::fs::read_to_string(job.0.join("deps.txt")).unwrap_or_default();
    let mut manifest: String = deps_raw
        .lines()
        .filter(|l| !l.is_empty())
        .map(|p| {
            let mut fp = fingerprint_dep(Path::new(p));
            fp.push('\n');
            fp
        })
        .collect();
    for sidecar in &sidecar_deps {
        manifest.push_str(&fingerprint_dep(sidecar));
        manifest.push('\n');
    }
    let temp_deps = job.0.join("deps.manifest");
    if std::fs::write(&temp_deps, manifest).is_ok() {
        let _ = std::fs::rename(&temp_deps, &cached_deps);
        if let Err(e) = std::fs::rename(&output, &cached) {
            if !cached.is_file() {
                return Err(format!("publish Blender cache: {e}"));
            }
        }
    }
    Ok(objects)
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolteon_ir::shader::{ShaderHit, ShaderSurface};
    use jolteon_ir::{Vec2, Vec3};

    #[test]
    #[ignore = "needs Blender"]
    fn material_keeps_its_state_after_the_object_is_hidden() {
        let dir = std::env::temp_dir().join(format!("jolteon-hidden-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("shot.py");
        // The lamp glows at 1 in its only visible frame. The script then changes it while it is hidden.
        std::fs::write(&script, r#"
import bpy
lamp, mat = bpy.data.objects["Cube"], bpy.data.materials.new("lamp")
mat.use_nodes = True
pins = mat.node_tree.nodes["Principled BSDF"].inputs
pins["Emission Color"].default_value = (1, 1, 1, 1)
lamp.data.materials.clear()
lamp.data.materials.append(mat)
for strength, hidden in ((1, False), (5, True)):
    pins["Emission Strength"].default_value, lamp.hide_render = strength, hidden
    bpy.ops.render.render()
"#).unwrap();
        let mut scene = Scene::default();
        let film = load_film(&mut scene, &script, "shot", Timeline::Script(&[]));
        std::fs::remove_dir_all(&dir).unwrap();
        film.unwrap();
        let lamp = scene.materials.iter().find(|m| m.name.ends_with("lamp")).unwrap();
        let (one, glow) = (Vec3::splat(1.0), lamp.pbr.emission_luminance);
        let mut surface = ShaderSurface {
            base: one, rough: 0.5, metallic: 0.0, emission: Vec3::from_array(lamp.pbr.emission_color) * glow,
            trans_color: one, ior: 1.5, dispersion: 0.0, coat: 0.0, normal: one, weight: 1.0,
        };
        surface.shade(&lamp.svm, &ShaderHit::new(Vec3::splat(0.0), Vec2::new(0.0, 0.0)));
        assert_eq!(surface.emission, Vec3::splat(1.0));
    }
}
