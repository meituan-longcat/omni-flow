fn main() {
    let config = pyo3_build_config::get();
    assert!(
        config.implementation == pyo3_build_config::PythonImplementation::CPython
            && !config.abi3
            && !config.is_free_threaded(),
        "native RPC static binding requires GIL-enabled CPython with the full non-abi3 C API"
    );
}
