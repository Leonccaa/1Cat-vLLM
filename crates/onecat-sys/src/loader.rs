// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Runtime dlopen Backend Plugin Loader (`lib1cat_<arch>.so`).
//
// Single-source FFI plugin loader confined strictly to `onecat-sys`:
//   - Auto-detects the host GPU compute capability via `libcuda.so.1`
//     (respecting `CUDA_VISIBLE_DEVICES`), or honors `ONECAT_BACKEND_LIB` /
//     `ONECAT_BACKEND_LIB_DIR` / `ONECAT_SM{70,75,80,86}_LIB_DIR`.
//   - Resolves each C ABI symbol once into a per-symbol `OnceLock`.
//   - Any optional Tier-2 symbol absent from the loaded backend library
//     records a clear thread-local error and returns `ONECAT_ERR_UNSUPPORTED`
//     with zero fake stubs in backend `.so` builds.

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::ffi::OnecatStatus;

thread_local! {
    static MISSING_SYM_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

struct BackendHandle {
    handle: *mut c_void,
    lib_label: String,
}

// SAFETY: dlopen handles are immutable process-global library references.
unsafe impl Send for BackendHandle {}
unsafe impl Sync for BackendHandle {}

static BACKEND: OnceLock<std::result::Result<BackendHandle, String>> = OnceLock::new();

/// CUDA ordinal of the card whose compute capability selects the backend library. Fixed by the
/// first of `select_backend_card` and the load itself (which takes the first visible card).
static BACKEND_CARD: OnceLock<c_int> = OnceLock::new();

/// Fixes `slot` to `ordinal`. A slot that already holds another card is an error: the library
/// is chosen once per process.
fn fix_backend_card(slot: &OnceLock<c_int>, ordinal: c_int) -> crate::Result<()> {
    let fixed = *slot.get_or_init(|| ordinal);
    if fixed == ordinal {
        Ok(())
    } else {
        Err(crate::OnecatError::InvalidArg(format!(
            "the backend library of this process is chosen by card {fixed} (named earlier, or the first visible card of a library already loaded); card {ordinal} cannot choose it any more"
        )))
    }
}

/// Names the card whose compute capability selects the backend library: the first card of the
/// process's own pipeline stage. A host with cards of several architectures runs every stage as
/// its own process, each with the library of its own cards. Call it before the first backend
/// call; without it the first visible card selects the library.
pub fn select_backend_card(ordinal: i32) -> crate::Result<()> {
    fix_backend_card(&BACKEND_CARD, ordinal)
}

/// The backend library that serves a card of compute capability `major.minor`, or `None` when no
/// library exists for it. The single table of the loader.
pub fn library_for_capability(major: c_int, minor: c_int) -> Option<&'static str> {
    match (major, minor) {
        (7, 0) => Some("lib1cat_sm70.so"),
        (7, 5) => Some("lib1cat_sm75.so"),
        (8, 0) => Some("lib1cat_sm80.so"),
        (8, 6) => Some("lib1cat_sm86.so"),
        (8, 9) => Some("lib1cat_sm89.so"),
        (9, 0) => Some("lib1cat_sm90.so"),
        _ => None,
    }
}

fn detect_cuda_sm_lib(ordinal: c_int) -> Option<&'static str> {
    #[cfg(target_os = "linux")]
    unsafe {
        type CuInitFn = unsafe extern "C" fn(u32) -> c_int;
        type CuDeviceGetFn = unsafe extern "C" fn(*mut c_int, c_int) -> c_int;
        type CuDeviceGetAttrFn = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;

        let h = libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL);
        if h.is_null() {
            return None;
        }
        let cu_init: Option<CuInitFn> = {
            let p = libc::dlsym(h, c"cuInit".as_ptr());
            if p.is_null() {
                None
            } else {
                Some(std::mem::transmute::<*mut c_void, CuInitFn>(p))
            }
        };
        let cu_dev_get: Option<CuDeviceGetFn> = {
            let p = libc::dlsym(h, c"cuDeviceGet".as_ptr());
            if p.is_null() {
                None
            } else {
                Some(std::mem::transmute::<*mut c_void, CuDeviceGetFn>(p))
            }
        };
        let cu_attr: Option<CuDeviceGetAttrFn> = {
            let p = libc::dlsym(h, c"cuDeviceGetAttribute".as_ptr());
            if p.is_null() {
                None
            } else {
                Some(std::mem::transmute::<*mut c_void, CuDeviceGetAttrFn>(p))
            }
        };

        let result =
            if let (Some(init), Some(dev_get), Some(get_attr)) = (cu_init, cu_dev_get, cu_attr) {
                let mut dev: c_int = 0;
                let mut major: c_int = 0;
                let mut minor: c_int = 0;
                // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75, MINOR = 76
                if init(0) == 0
                    && dev_get(&mut dev, ordinal) == 0
                    && get_attr(&mut major, 75, dev) == 0
                    && get_attr(&mut minor, 76, dev) == 0
                {
                    library_for_capability(major, minor)
                } else {
                    None
                }
            } else {
                None
            };
        let _ = libc::dlclose(h);
        result
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

fn push_unique(list: &mut Vec<PathBuf>, p: PathBuf) {
    if !list.iter().any(|x| x == &p) {
        list.push(p);
    }
}

fn detect_accel_lib() -> Option<&'static str> {
    #[cfg(target_os = "linux")]
    {
        if Path::new("/dev/accel/accel0").exists() || Path::new("/dev/hl0").exists() {
            return Some("lib1cat_gaudi2.so");
        }
    }
    None
}

/// The library names to try, first one first. A detected device decides alone. Without one, a set
/// `ONECAT_SM75_LIB_DIR`, `ONECAT_SM80_LIB_DIR` or `ONECAT_SM86_LIB_DIR` puts its library first (in
/// this order when several are set) and the other CUDA libraries follow; a set
/// `ONECAT_GAUDI2_LIB_DIR` puts the Gaudi 2 library before all of them.
fn library_names(
    detected: Option<&'static str>,
    sm75_dir_set: bool,
    sm80_dir_set: bool,
    sm86_dir_set: bool,
    gaudi2_dir_set: bool,
) -> Vec<&'static str> {
    if let Some(lib) = detected {
        return vec![lib];
    }
    const SM70: &str = "lib1cat_sm70.so";
    const SM75: &str = "lib1cat_sm75.so";
    const SM80: &str = "lib1cat_sm80.so";
    const SM86: &str = "lib1cat_sm86.so";
    let cuda = if sm75_dir_set {
        [SM75, SM80, SM86, SM70]
    } else if sm80_dir_set {
        [SM80, SM75, SM86, SM70]
    } else if sm86_dir_set {
        [SM86, SM80, SM75, SM70]
    } else {
        [SM70, SM75, SM80, SM86]
    };
    gaudi2_dir_set
        .then_some("lib1cat_gaudi2.so")
        .into_iter()
        .chain(cuda)
        .collect()
}

fn candidate_library_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();

    if let Some(explicit) = std::env::var_os("ONECAT_BACKEND_LIB").filter(|v| !v.is_empty()) {
        push_unique(&mut out, PathBuf::from(explicit));
    }

    let detected = detect_cuda_sm_lib(*BACKEND_CARD.get_or_init(|| 0)).or_else(detect_accel_lib);
    let lib_names = library_names(
        detected,
        std::env::var_os("ONECAT_SM75_LIB_DIR").is_some(),
        std::env::var_os("ONECAT_SM80_LIB_DIR").is_some(),
        std::env::var_os("ONECAT_SM86_LIB_DIR").is_some(),
        std::env::var_os("ONECAT_GAUDI2_LIB_DIR").is_some(),
    );

    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(d) = std::env::var_os("ONECAT_BACKEND_LIB_DIR").filter(|v| !v.is_empty()) {
        push_unique(&mut dirs, PathBuf::from(d));
    }
    if (detected == Some("lib1cat_gaudi2.so") || detected.is_none())
        && let Some(d) = std::env::var_os("ONECAT_GAUDI2_LIB_DIR").filter(|v| !v.is_empty())
    {
        push_unique(&mut dirs, PathBuf::from(d));
    }
    if (detected == Some("lib1cat_sm75.so") || detected.is_none())
        && let Some(d) = std::env::var_os("ONECAT_SM75_LIB_DIR").filter(|v| !v.is_empty())
    {
        push_unique(&mut dirs, PathBuf::from(d));
    }
    if (detected == Some("lib1cat_sm80.so") || detected.is_none())
        && let Some(d) = std::env::var_os("ONECAT_SM80_LIB_DIR").filter(|v| !v.is_empty())
    {
        push_unique(&mut dirs, PathBuf::from(d));
    }
    if (detected == Some("lib1cat_sm86.so") || detected.is_none())
        && let Some(d) = std::env::var_os("ONECAT_SM86_LIB_DIR").filter(|v| !v.is_empty())
    {
        push_unique(&mut dirs, PathBuf::from(d));
    }
    if (detected == Some("lib1cat_sm70.so") || detected.is_none())
        && let Some(d) = std::env::var_os("ONECAT_SM70_LIB_DIR").filter(|v| !v.is_empty())
    {
        push_unique(&mut dirs, PathBuf::from(d));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        push_unique(&mut dirs, parent.to_path_buf());
        push_unique(&mut dirs, parent.join("../lib"));
    }
    let is_release_build = option_env!("ONECAT_RELEASE_BUILD")
        .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"));
    if !is_release_build && let Some(manifest) = option_env!("CARGO_MANIFEST_DIR") {
        let root = Path::new(manifest).join("../..");
        for rel in [
            "build/sm75",
            "build/sm80",
            "build/sm86",
            "build/cpp",
            "build/csrc/sm75",
            "build/csrc/sm80",
            "build/csrc/sm86",
            "build/csrc/sm70",
            "build",
        ] {
            push_unique(&mut dirs, root.join(rel));
        }
    }

    for lib in &lib_names {
        for dir in &dirs {
            let cand = dir.join(lib);
            if cand.is_file() {
                push_unique(&mut out, cand);
            }
        }
    }
    // Dynamic linker fallback (LD_LIBRARY_PATH / RPATH / ld.so.cache).
    for lib in &lib_names {
        push_unique(&mut out, PathBuf::from(lib));
    }
    out
}

fn load_backend() -> std::result::Result<BackendHandle, String> {
    let candidates = candidate_library_paths();
    let mut errors = Vec::new();

    for cand in candidates {
        let s = cand.to_string_lossy().into_owned();
        let Ok(cpath) = CString::new(s.as_str()) else {
            continue;
        };
        let flags = libc::RTLD_NOW | libc::RTLD_LOCAL;
        let handle = unsafe { libc::dlopen(cpath.as_ptr(), flags) };
        if !handle.is_null() {
            // Verify mandatory Tier-1 identity symbols exist before accepting the plugin.
            let abi_sym = unsafe { libc::dlsym(handle, c"onecat_abi_version".as_ptr()) };
            let info_sym = unsafe { libc::dlsym(handle, c"onecat_query_backend_info".as_ptr()) };
            if !abi_sym.is_null() && !info_sym.is_null() {
                return Ok(BackendHandle {
                    handle,
                    lib_label: s,
                });
            }
            unsafe {
                let _ = libc::dlclose(handle);
            }
            errors.push(format!(
                "{s}: missing mandatory symbols onecat_abi_version/onecat_query_backend_info"
            ));
        } else {
            let err = unsafe {
                let p = libc::dlerror();
                if p.is_null() {
                    "dlopen failed".to_string()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            errors.push(format!("{s}: {err}"));
        }
    }

    Err(format!(
        "failed to load 1CatRT native backend plugin (set ONECAT_BACKEND_LIB_DIR or ONECAT_SM75_LIB_DIR / ONECAT_SM80_LIB_DIR / ONECAT_SM86_LIB_DIR / ONECAT_SM70_LIB_DIR): {}",
        errors.join("; ")
    ))
}

fn backend() -> std::result::Result<&'static BackendHandle, &'static str> {
    BACKEND
        .get_or_init(load_backend)
        .as_ref()
        .map_err(String::as_str)
}

pub(crate) fn backend_load_error() -> Option<&'static str> {
    backend().err()
}

#[inline]
pub unsafe fn resolve_symbol<T: Copy>(name: &CStr) -> Option<T> {
    let b = backend().ok()?;
    let ptr = unsafe { libc::dlsym(b.handle, name.as_ptr()) };
    if ptr.is_null() {
        None
    } else {
        Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
    }
}

pub fn record_missing_error(sym: &str) {
    let msg = match backend() {
        Ok(b) => format!(
            "symbol '{sym}' is not provided by loaded backend '{}'",
            b.lib_label
        ),
        Err(e) => format!("cannot call '{sym}': {e}"),
    };
    let cmsg = CString::new(msg).unwrap_or_else(|_| c"missing backend symbol".to_owned());
    MISSING_SYM_ERROR.with(|slot| {
        *slot.borrow_mut() = Some(cmsg);
    });
}

#[inline]
pub fn clear_missing_error() {
    MISSING_SYM_ERROR.with(|slot| {
        *slot.borrow_mut() = None;
    });
}

pub fn take_missing_error_ptr() -> Option<*const c_char> {
    MISSING_SYM_ERROR.with(|slot| slot.borrow().as_ref().map(|c| c.as_ptr()))
}

#[inline]
pub fn missing_status(sym: &str) -> OnecatStatus {
    record_missing_error(sym);
    OnecatStatus::ONECAT_ERR_UNSUPPORTED
}

pub trait FfiFallback {
    fn on_missing(sym: &str) -> Self;
}

impl FfiFallback for crate::ffi::OnecatStream {
    #[inline]
    fn on_missing(_sym: &str) -> Self {
        crate::ffi::OnecatStream(::std::ptr::null_mut())
    }
}

impl FfiFallback for OnecatStatus {
    #[inline]
    fn on_missing(sym: &str) -> Self {
        missing_status(sym)
    }
}

impl FfiFallback for crate::ffi::OnecatCommTransport {
    #[inline]
    fn on_missing(_sym: &str) -> Self {
        Self::ONECAT_COMM_TRANSPORT_SINGLE_GPU
    }
}

impl FfiFallback for () {
    #[inline]
    fn on_missing(_sym: &str) -> Self {}
}

impl FfiFallback for bool {
    #[inline]
    fn on_missing(_sym: &str) -> Self {
        false
    }
}

impl FfiFallback for i32 {
    #[inline]
    fn on_missing(_sym: &str) -> Self {
        -1
    }
}

impl FfiFallback for u32 {
    #[inline]
    fn on_missing(_sym: &str) -> Self {
        0
    }
}

impl FfiFallback for usize {
    #[inline]
    fn on_missing(_sym: &str) -> Self {
        0
    }
}

impl<T> FfiFallback for *const T {
    #[inline]
    fn on_missing(_sym: &str) -> Self {
        ::std::ptr::null()
    }
}

impl<T> FfiFallback for *mut T {
    #[inline]
    fn on_missing(_sym: &str) -> Self {
        ::std::ptr::null_mut()
    }
}

#[macro_export]
macro_rules! onecat_ffi_dispatch {
    (
        $(
            pub fn $name:ident ( $( $arg:ident : $ty:ty ),* $(,)? ) $( -> $ret:ty )? ;
        )*
    ) => {
        $(
            $crate::onecat_ffi_dispatch_item!(pub fn $name ( $( $arg : $ty ),* ) $( -> $ret )? );
        )*
    };
}

#[macro_export]
macro_rules! onecat_ffi_dispatch_item {
    (pub fn $name:ident ( $( $arg:ident : $ty:ty ),* ) -> $ret:ty) => {
        #[allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
        #[inline]
        pub unsafe fn $name( $( $arg : $ty ),* ) -> $ret {
            static SYM: ::std::sync::OnceLock<
                Option<unsafe extern "C" fn( $( $ty ),* ) -> $ret>,
            > = ::std::sync::OnceLock::new();
            let f = *SYM.get_or_init(|| unsafe {
                $crate::loader::resolve_symbol(
                    ::std::ffi::CStr::from_bytes_with_nul_unchecked(
                        concat!(stringify!($name), "\0").as_bytes(),
                    ),
                )
            });
            match f {
                Some(func) => {
                    $crate::loader::clear_missing_error();
                    unsafe { func( $( $arg ),* ) }
                }
                None => <$ret as $crate::loader::FfiFallback>::on_missing(stringify!($name)),
            }
        }
    };
    (pub fn $name:ident ( $( $arg:ident : $ty:ty ),* )) => {
        $crate::onecat_ffi_dispatch_item!(pub fn $name ( $( $arg : $ty ),* ) -> ());
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn without_a_card_the_named_directory_chooses_the_library() {
        assert_eq!(
            library_names(None, true, false, false, false)[0],
            "lib1cat_sm75.so"
        );
        assert_eq!(
            library_names(None, false, false, true, false)[0],
            "lib1cat_sm86.so"
        );
        assert_eq!(
            library_names(None, false, false, false, false)[0],
            "lib1cat_sm70.so"
        );
        for (sm75, sm80, sm86) in [
            (false, false, false),
            (true, false, false),
            (false, true, false),
            (false, false, true),
        ] {
            let names = library_names(None, sm75, sm80, sm86, false);
            assert!(names.contains(&"lib1cat_sm75.so"), "{names:?}");
            assert!(!names.contains(&"lib1cat_gaudi2.so"), "{names:?}");
        }
    }

    #[test]
    fn of_several_named_directories_sm75_leads_then_sm80_then_sm86() {
        for (sm75, sm80, sm86, first) in [
            (false, true, false, "lib1cat_sm80.so"),
            (false, true, true, "lib1cat_sm80.so"),
            (true, true, true, "lib1cat_sm75.so"),
            (true, false, true, "lib1cat_sm75.so"),
        ] {
            assert_eq!(library_names(None, sm75, sm80, sm86, false)[0], first);
        }
    }

    #[test]
    fn the_gaudi2_directory_puts_its_library_before_the_cuda_ones() {
        for (sm75, sm80, sm86) in [
            (false, false, false),
            (true, false, false),
            (false, true, false),
            (false, false, true),
        ] {
            let names = library_names(None, sm75, sm80, sm86, true);
            assert_eq!(names[0], "lib1cat_gaudi2.so");
            assert_eq!(names[1..], library_names(None, sm75, sm80, sm86, false));
        }
    }

    #[test]
    fn a_visible_card_alone_chooses_the_library() {
        assert_eq!(
            library_names(Some("lib1cat_sm70.so"), true, true, true, true),
            ["lib1cat_sm70.so"]
        );
    }

    /// A stage process names its own first card before the library is loaded; naming the same
    /// card again is fine, another card is refused.
    #[test]
    fn the_card_that_selects_the_library_is_fixed_once() {
        let slot = OnceLock::new();
        assert!(fix_backend_card(&slot, 3).is_ok());
        assert!(fix_backend_card(&slot, 3).is_ok());
        let err = fix_backend_card(&slot, 0).unwrap_err().to_string();
        assert!(err.contains("card 3") && err.contains("card 0"), "{err}");
        assert_eq!(slot.get(), Some(&3));
    }

    /// A library loaded before any card was named took the first visible card; a later request
    /// for another card must not pass silently with the wrong library.
    #[test]
    fn a_load_without_a_named_card_fixes_the_first_visible_card() {
        let slot = OnceLock::new();
        assert_eq!(*slot.get_or_init(|| 0), 0);
        assert!(fix_backend_card(&slot, 0).is_ok());
        assert!(fix_backend_card(&slot, 2).is_err());
    }
}
