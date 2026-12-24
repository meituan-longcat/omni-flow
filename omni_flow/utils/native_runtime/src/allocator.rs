//! One CPU heap policy for every native component, including cdylibs.
//!
//! Call the prefixed C API explicitly: loading an extension after libc has been
//! bound must not silently leave Rust on the system allocator. Dynamic linking
//! also gives independently built extensions the same tcmalloc instance.
use std::alloc::{GlobalAlloc, Layout};
use std::ffi::c_void;

// A pure Rust cdylib may otherwise lose libstdc++ to --as-needed, even when
// build.rs puts it first. Retain its dependency without work on the allocation
// path. The ELF constructor only observes a C++ ABI symbol's address; it does
// not allocate, call C++, or alter the foreign allocator.
#[cfg(target_os = "linux")]
mod cpp_dependency {
    use super::c_void;

    extern "C" {
        fn __cxa_get_globals() -> *mut c_void;
    }

    extern "C" fn retain() {
        std::hint::black_box(__cxa_get_globals as unsafe extern "C" fn() -> *mut c_void);
    }

    #[used]
    #[link_section = ".init_array"]
    static RETAIN_CPP_RUNTIME: extern "C" fn() = retain;
}

// Native library dependencies and their C++ symbol scope are ordered by
// build.rs. An additional #[link] here can move tcmalloc ahead of libstdc++.
extern "C" {
    fn tc_malloc(size: usize) -> *mut c_void;
    fn tc_calloc(count: usize, size: usize) -> *mut c_void;
    fn tc_memalign(alignment: usize, size: usize) -> *mut c_void;
    fn tc_realloc(ptr: *mut c_void, size: usize) -> *mut c_void;
    fn tc_free(ptr: *mut c_void);
}

struct Tcmalloc;

// SAFETY: malloc/calloc return at least word-aligned storage; stronger Layout
// alignment uses memalign. All pointers are released by the same dynamic C API.
// No Rust allocation, unwinding, callback, or lock is introduced in this wrapper.
unsafe impl GlobalAlloc for Tcmalloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.align() <= std::mem::align_of::<usize>() {
            tc_malloc(layout.size()).cast()
        } else {
            tc_memalign(layout.align(), layout.size()).cast()
        }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if layout.align() <= std::mem::align_of::<usize>() {
            tc_calloc(1, layout.size()).cast()
        } else {
            let ptr = self.alloc(layout);
            if !ptr.is_null() {
                ptr.write_bytes(0, layout.size());
            }
            ptr
        }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, _layout: Layout) {
        tc_free(ptr.cast());
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if layout.align() <= std::mem::align_of::<usize>() {
            tc_realloc(ptr.cast(), new_size).cast()
        } else {
            // realloc is not required to preserve over-alignment. Keep the
            // original allocation live if allocating the replacement fails.
            let replacement =
                self.alloc(Layout::from_size_align_unchecked(new_size, layout.align()));
            if !replacement.is_null() {
                std::ptr::copy_nonoverlapping(ptr, replacement, layout.size().min(new_size));
                self.dealloc(ptr, layout);
            }
            replacement
        }
    }
}

#[global_allocator]
static CPU_ALLOCATOR: Tcmalloc = Tcmalloc;

#[cfg(test)]
mod tests {
    use super::*;

    extern "C" {
        fn MallocExtension_GetOwnership(ptr: *const c_void) -> std::ffi::c_int;
    }

    #[test]
    fn rust_global_allocations_belong_to_tcmalloc_and_free_on_another_thread() {
        let bytes = vec![0xa5u8; 12345];
        assert_eq!(
            unsafe { MallocExtension_GetOwnership(bytes.as_ptr().cast()) },
            1
        );
        std::thread::spawn(move || {
            assert!(bytes.iter().all(|&v| v == 0xa5));
            drop(bytes);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn aligned_zeroed_and_reallocated_storage_preserves_layout_and_bytes() {
        for align in [1, 2, 8, 16, 64, 4096, 65536] {
            for zeroed in [false, true] {
                unsafe {
                    let mut layout = Layout::from_size_align(137, align).unwrap();
                    let mut ptr = if zeroed {
                        CPU_ALLOCATOR.alloc_zeroed(layout)
                    } else {
                        CPU_ALLOCATOR.alloc(layout)
                    };
                    assert!(!ptr.is_null());
                    assert_eq!(ptr as usize % align, 0);
                    if zeroed {
                        assert!(std::slice::from_raw_parts(ptr, layout.size())
                            .iter()
                            .all(|&v| v == 0));
                    }
                    ptr.write_bytes(0x5a, layout.size());
                    for size in [8001, 31] {
                        let next = CPU_ALLOCATOR.realloc(ptr, layout, size);
                        assert!(!next.is_null());
                        assert_eq!(next as usize % align, 0);
                        assert!(std::slice::from_raw_parts(next, layout.size().min(size))
                            .iter()
                            .all(|&v| v == 0x5a));
                        next.write_bytes(0x5a, size);
                        ptr = next;
                        layout = Layout::from_size_align(size, align).unwrap();
                    }
                    CPU_ALLOCATOR.dealloc(ptr, layout);
                }
            }
        }
    }
}
