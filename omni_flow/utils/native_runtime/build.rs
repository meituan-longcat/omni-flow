#[path = "native/torch_collective/install.rs"]
mod collective_install;

fn main() {
    build_torch_collective_if_enabled();
    // tcmalloc also exports C++ new/delete. Keep libstdc++ first in the
    // dependency scope so a late-loaded extension cannot bind only one side
    // of a foreign C++ allocation to tcmalloc. Rust uses the explicit tc_* API.
    println!("cargo:rustc-link-lib=dylib=stdc++");
    // Respect Cargo's target-specific pkg-config/sysroot configuration instead
    // of assuming the compiler searches the host's /usr/lib{,64} directories.
    pkg_config::Config::new()
        .statik(false)
        .probe("libtcmalloc_minimal")
        .expect("gperftools libtcmalloc_minimal is required for the Rust CPU allocator; install gperftools-devel (or libgoogle-perftools-dev) and configure pkg-config for the target");
}

// Build in the shared runtime, never an example-specific install hook. This
// optional ABI library uses precisely the selected installed libtorch headers.
fn build_torch_collective_if_enabled() {
    if std::env::var_os("CARGO_FEATURE_TORCH_COLLECTIVE").is_none() {
        return;
    }
    assert_eq!(
        std::env::var("CARGO_CFG_TARGET_OS").as_deref(),
        Ok("linux"),
        "torch-collective requires Linux"
    );
    println!("cargo:rerun-if-env-changed=OMNI_FLOW_TORCH_PREFIX");
    println!("cargo:rerun-if-env-changed=OMNI_FLOW_TORCH_COLLECTIVE_INSTALL_DIR");
    println!("cargo:rerun-if-env-changed=OMNI_FLOW_TORCH_COLLECTIVE_LIBRARY");
    println!("cargo:rerun-if-env-changed=PYO3_PYTHON");
    println!("cargo:rerun-if-env-changed=OMNI_FLOW_PYBIND11_INCLUDE_DIR");
    println!("cargo:rerun-if-env-changed=CMAKE_PREFIX_PATH");
    println!("cargo:rerun-if-env-changed=CUDAToolkit_ROOT");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-changed=native/torch_collective");
    if let Some(prebuilt) = std::env::var_os("OMNI_FLOW_TORCH_COLLECTIVE_LIBRARY") {
        let path = std::path::PathBuf::from(prebuilt);
        assert!(
            path.is_absolute() && path.is_file(),
            "OMNI_FLOW_TORCH_COLLECTIVE_LIBRARY must be an absolute path to an existing shared library"
        );
        println!("cargo:rustc-env=OMNI_FLOW_TORCH_COLLECTIVE_LIBRARY={}", path.display());
        return;
    }
    let prefix=std::path::PathBuf::from(std::env::var_os("OMNI_FLOW_TORCH_PREFIX")
        .expect("torch-collective requires explicit OMNI_FLOW_TORCH_PREFIX matching the startup torch installation"));
    assert!(
        prefix.is_absolute()
            && prefix
                .join("include/torch/csrc/distributed/c10d/ProcessGroup.hpp")
                .is_file(),
        "invalid libtorch prefix"
    );
    let out =
        std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("torch-collective");
    let source = std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap())
        .join("native/torch_collective");
    // Keep the caller's matched dependency prefixes (notably protobuf).
    // A Torch-only prefix must not fall through to a system protobuf ABI.
    let mut cmake_prefix = prefix.display().to_string();
    if let Ok(extra) = std::env::var("CMAKE_PREFIX_PATH") {
        if !extra.is_empty() { cmake_prefix.push(';'); cmake_prefix.push_str(&extra.replace(':', ";")); }
    }
    // Cargo reruns this script when ABI inputs change. Do not let CMake retain
    // previously discovered Torch/protobuf paths from another installation.
    let cache = out.join("CMakeCache.txt");
    if cache.exists() { std::fs::remove_file(cache).expect("reset collective dependency cache"); }
    let mut configure = std::process::Command::new("cmake");
    configure
        .arg("-S")
        .arg(source)
        .arg("-B")
        .arg(&out)
        .arg("-DCMAKE_BUILD_TYPE=Release")
        .arg(format!("-DCMAKE_PREFIX_PATH={cmake_prefix}"));
    if let Some(cuda) = std::env::var_os("CUDAToolkit_ROOT").or_else(||std::env::var_os("CUDA_HOME")) {
        let cuda = std::path::PathBuf::from(cuda);
        configure.arg(format!("-DCUDAToolkit_ROOT={}", cuda.display()));
        configure.arg(format!("-DCMAKE_CUDA_COMPILER={}", cuda.join("bin/nvcc").display()));
    }
    if let Some(python) = std::env::var_os("PYO3_PYTHON") {
        configure.arg(format!(
            "-DPython3_EXECUTABLE={}",
            std::path::PathBuf::from(python).display()
        ));
    }
    if let Some(include) = std::env::var_os("OMNI_FLOW_PYBIND11_INCLUDE_DIR") {
        configure.arg(format!(
            "-DOMNI_FLOW_PYBIND11_INCLUDE_DIR={}",
            std::path::PathBuf::from(include).display()
        ));
    } else {
        // Clear a prior explicit selection when reusing a Cargo build tree.
        configure.arg("-DOMNI_FLOW_PYBIND11_INCLUDE_DIR=");
    }
    assert!(
        configure.status().expect("cmake configure").success(),
        "native torch collective configure failed"
    );
    // Do not create an independent job fanout beside the shared build budget.
    assert!(
        std::process::Command::new("cmake")
            .arg("--build")
            .arg(&out)
            .arg("--parallel")
            .arg("1")
            .status()
            .expect("cmake build")
            .success(),
        "native torch collective build failed"
    );
    let built = out.join("libomni_torch_collective.so");
    let library = if let Some(directory) = std::env::var_os("OMNI_FLOW_TORCH_COLLECTIVE_INSTALL_DIR") {
        let directory = std::path::PathBuf::from(directory);
        assert!(directory.is_absolute(), "collective install directory must be absolute");
        collective_install::install(&built, &directory)
            .expect("install matched torch collective library")
    } else { built };
    println!("cargo:rustc-env=OMNI_FLOW_TORCH_COLLECTIVE_LIBRARY={}", library.display());
}
