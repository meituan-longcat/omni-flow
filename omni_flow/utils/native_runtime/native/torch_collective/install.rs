//! Build-time installation; keep already loaded library inodes intact.
use std::{fs, io, path::{Path, PathBuf}, time::{SystemTime, UNIX_EPOCH}};

pub fn install(built: &Path, directory: &Path) -> io::Result<PathBuf> {
    if !directory.is_absolute() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "collective install directory must be absolute"));
    }
    fs::create_dir_all(directory)?;
    let target = directory.join("libomni_torch_collective.so");
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let temporary = directory.join(format!(".libomni_torch_collective.{}.{nonce}.tmp", std::process::id()));
    // Copy into this directory so rename is atomic on the destination filesystem.
    // Existing processes keep the original inode; new loads see a complete file.
    let result = fs::copy(built, &temporary).and_then(|_| fs::rename(&temporary, &target));
    if let Err(error) = result {
        let _ = fs::remove_file(&temporary);
        return Err(error);
    }
    Ok(target)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Self {
            let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
            let path = std::env::temp_dir().join(format!("omni-collective-install-{}-{nonce}", std::process::id()));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
    }

    #[test]
    fn replacement_preserves_open_library_and_installs_complete_file() {
        let f = Fixture::new();
        let built = f.0.join("built.so");
        let directory = f.0.join("installed");
        fs::write(&built, b"original-library").unwrap();
        let target = install(&built, &directory).unwrap();
        let mut original = fs::File::open(&target).unwrap();
        fs::write(&built, b"new-library").unwrap();
        assert_eq!(install(&built, &directory).unwrap(), target);
        assert_eq!(fs::read(&target).unwrap(), b"new-library");
        let mut contents = Vec::new();
        original.read_to_end(&mut contents).unwrap();
        assert_eq!(contents, b"original-library");
        assert_eq!(fs::read_dir(&directory).unwrap().count(), 1);
    }

    #[test]
    fn failed_copy_preserves_installed_library() {
        let f = Fixture::new();
        let target = f.0.join("libomni_torch_collective.so");
        fs::write(&target, b"original-library").unwrap();
        assert!(install(&f.0.join("missing.so"), &f.0).is_err());
        assert_eq!(fs::read(target).unwrap(), b"original-library");
        assert_eq!(fs::read_dir(&f.0).unwrap().count(), 1);
    }

    #[test]
    fn relative_install_prefix_is_rejected() {
        assert_eq!(install(Path::new("unused"), Path::new("relative")).unwrap_err().kind(), io::ErrorKind::InvalidInput);
    }
}
