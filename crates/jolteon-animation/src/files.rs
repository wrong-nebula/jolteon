//! Host-selected directories for file-backed jobs. Keep directory handles open across operations.
pub use cap_std::fs::Dir;
use std::io::{self, Write};
use std::path::Path;

pub fn open_root(path: &Path) -> io::Result<Dir> {
    Dir::open_ambient_dir(path, cap_std::ambient_authority())
}

pub fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

/// References are relative to the declaring asset. The host root confines every lookup,
/// including symlinks and references to sibling texture directories.
pub struct ResourceDir {
    root: Dir,
    base: std::path::PathBuf,
}

impl ResourceDir {
    pub fn for_asset(root: &Dir, asset: &Path) -> io::Result<Self> {
        Ok(Self {
            root: root.try_clone()?,
            base: parent(asset).to_owned(),
        })
    }
    pub fn read(&self, reference: impl AsRef<Path>) -> io::Result<Vec<u8>> {
        self.root.read(self.base.join(reference))
    }
    pub fn metadata(&self, reference: impl AsRef<Path>) -> io::Result<cap_std::fs::Metadata> {
        self.root.metadata(self.base.join(reference))
    }
}

pub fn publish(root: &Dir, path: &Path, data: &[u8], overwrite: bool) -> io::Result<()> {
    publish_with(root, path, overwrite, |file| file.write_all(data))
}

pub fn publish_with<T>(
    root: &Dir,
    path: &Path,
    overwrite: bool,
    write: impl FnOnce(&mut std::fs::File) -> io::Result<T>,
) -> io::Result<T> {
    let name = path
        .file_name()
        .ok_or_else(|| io::Error::other("expected a filename"))?;
    let dest = root.open_dir(parent(path))?;
    if dest.symlink_metadata(name).is_ok_and(|m| m.is_symlink()) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "output is a symlink",
        ));
    }
    let staging = cap_tempfile::tempdir_in(&dest)?;
    let mut file = staging.create("output")?.into_std();
    let result = write(&mut file)?;
    file.sync_all()?;
    drop(file);
    if overwrite {
        staging.rename("output", &dest, name)?;
    } else {
        staging.hard_link("output", &dest, name)?;
    }
    Ok(result)
}
