// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Safe host pointer wrappers, mmap tables, fadvise, prefetch, and LUT helpers.

use std::ffi::c_void;
use std::fs::File;
use std::mem::size_of;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, bail};

use crate::mem::{DeviceMutPtr, DevicePtr};

// ============================================================================
// HostPtr / HostMutPtr (Send + Sync wrappers for worker-thread slice dispatch)
// ============================================================================

/// Read-only host pointer (`Send + Sync`) for dispatching pinned/borrowed slices across
/// synchronized worker threads without raw pointer arithmetic in model code.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct HostPtr(*const c_void);

unsafe impl Send for HostPtr {}
unsafe impl Sync for HostPtr {}

impl Default for HostPtr {
    #[inline]
    fn default() -> Self {
        Self::null()
    }
}

impl HostPtr {
    #[inline]
    pub const fn null() -> Self {
        Self(ptr::null())
    }

    #[inline]
    pub fn is_null(self) -> bool {
        self.0.is_null()
    }

    #[inline]
    pub const fn from_raw(ptr: *const c_void) -> Self {
        Self(ptr)
    }

    #[inline]
    pub fn from_slice<T>(slice: &[T]) -> Self {
        Self(slice.as_ptr() as *const c_void)
    }

    #[inline]
    pub fn from_raw_u64(addr: u64) -> Self {
        Self(addr as usize as *const c_void)
    }

    #[inline]
    pub fn as_u64(self) -> u64 {
        self.0 as usize as u64
    }

    #[inline]
    pub fn byte_add(self, bytes: usize) -> Self {
        Self(self.0.cast::<u8>().wrapping_add(bytes).cast())
    }

    #[inline]
    pub fn elem_add<T>(self, elems: usize) -> Self {
        self.byte_add(elems.saturating_mul(size_of::<T>()))
    }

    #[inline]
    pub const fn as_ptr(self) -> *const c_void {
        self.0
    }

    #[inline]
    pub const fn as_device_ptr(self) -> DevicePtr {
        DevicePtr::from_raw(self.0)
    }

    /// Reinterprets `[self .. self + len * size_of::<T>()]` as an immutable slice.
    #[inline]
    pub fn read_slice<'a, T: Copy>(self, len: usize) -> &'a [T] {
        if len == 0 || self.0.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.0 as *const T, len) }
        }
    }

    #[inline]
    pub fn as_slice<'a, T: Copy>(self, len: usize) -> &'a [T] {
        self.read_slice(len)
    }

    #[inline]
    pub fn with_slice<T: Copy, R>(self, len: usize, f: impl FnOnce(&[T]) -> R) -> R {
        f(self.read_slice::<T>(len))
    }
}

/// Writable host pointer (`Send + Sync`) for synchronized disjoint writes from background
/// pread/PLE worker threads into caller-owned pinned/heap staging buffers.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct HostMutPtr(*mut c_void);

unsafe impl Send for HostMutPtr {}
unsafe impl Sync for HostMutPtr {}

impl Default for HostMutPtr {
    #[inline]
    fn default() -> Self {
        Self::null()
    }
}

impl HostMutPtr {
    #[inline]
    pub const fn null() -> Self {
        Self(ptr::null_mut())
    }

    #[inline]
    pub fn is_null(self) -> bool {
        self.0.is_null()
    }

    #[inline]
    pub const fn from_raw(ptr: *mut c_void) -> Self {
        Self(ptr)
    }

    #[inline]
    pub fn from_mut_slice<T>(slice: &mut [T]) -> Self {
        Self(slice.as_mut_ptr() as *mut c_void)
    }

    #[inline]
    pub fn from_raw_u64(addr: u64) -> Self {
        Self(addr as usize as *mut c_void)
    }

    #[inline]
    pub fn as_u64(self) -> u64 {
        self.0 as usize as u64
    }

    #[inline]
    pub fn byte_add(self, bytes: usize) -> Self {
        Self(self.0.cast::<u8>().wrapping_add(bytes).cast())
    }

    #[inline]
    pub fn elem_add<T>(self, elems: usize) -> Self {
        self.byte_add(elems.saturating_mul(size_of::<T>()))
    }

    #[inline]
    pub const fn as_const(self) -> HostPtr {
        HostPtr(self.0 as *const c_void)
    }

    #[inline]
    pub const fn as_ptr(self) -> *const c_void {
        self.0 as *const c_void
    }

    #[inline]
    pub const fn as_mut_ptr(self) -> *mut c_void {
        self.0
    }

    #[inline]
    pub const fn as_device_mut_ptr(self) -> DeviceMutPtr {
        DeviceMutPtr::from_raw(self.0)
    }

    #[inline]
    pub fn read_slice<'a, T: Copy>(self, len: usize) -> &'a [T] {
        self.as_const().read_slice(len)
    }

    /// Reinterprets `[self .. self + len * size_of::<T>()]` as a mutable slice.
    #[inline]
    pub fn write_slice<'a, T: Copy>(self, len: usize) -> &'a mut [T] {
        if len == 0 || self.0.is_null() {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.0 as *mut T, len) }
        }
    }

    #[inline]
    pub fn as_mut_slice<'a, T: Copy>(self, len: usize) -> &'a mut [T] {
        self.write_slice(len)
    }

    #[inline]
    pub fn with_mut_slice<T: Copy, R>(self, len: usize, f: impl FnOnce(&mut [T]) -> R) -> R {
        f(self.write_slice::<T>(len))
    }

    #[inline]
    pub fn copy_from_slice<T: Copy>(self, src: &[T]) {
        if src.is_empty() || self.0.is_null() {
            return;
        }
        unsafe {
            ptr::copy_nonoverlapping(src.as_ptr(), self.0 as *mut T, src.len());
        }
    }

    #[inline]
    pub fn copy_nonoverlapping<T: Copy>(self, src: HostPtr, count: usize) {
        if count == 0 || self.0.is_null() || src.0.is_null() {
            return;
        }
        unsafe {
            ptr::copy_nonoverlapping(src.0 as *const T, self.0 as *mut T, count);
        }
    }

    #[inline]
    pub fn write_bytes(self, val: u8, count: usize) {
        if count == 0 || self.0.is_null() {
            return;
        }
        unsafe {
            ptr::write_bytes(self.0 as *mut u8, val, count);
        }
    }
}

// ============================================================================
// Safe Host OS / Memory-Mapped Table / Prefetch / LUT Helpers
// ============================================================================

/// Read-only `MAP_PRIVATE` memory mapping with `MADV_RANDOM` and page-residency probing.
pub struct MmapReadOnly {
    _file: File,
    ptr: *const u8,
    len: usize,
    locked: AtomicBool,
}

unsafe impl Send for MmapReadOnly {}
unsafe impl Sync for MmapReadOnly {}

impl MmapReadOnly {
    pub fn open_random(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("failed to open mmap file {}", path.display()))?;
        let len = file
            .metadata()
            .with_context(|| format!("failed to stat {}", path.display()))?
            .len() as usize;
        if len == 0 {
            bail!("mmap file {} is empty", path.display());
        }
        let mapped = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if mapped == libc::MAP_FAILED || mapped.is_null() {
            bail!("mmap failed for {} ({len} bytes)", path.display());
        }
        unsafe {
            let _ = libc::madvise(mapped, len, libc::MADV_RANDOM);
        }
        Ok(Self {
            _file: file,
            ptr: mapped as *const u8,
            len,
            locked: AtomicBool::new(false),
        })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 || self.ptr.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Reads the mapped `file` in and locks it in RAM (`mlock(2)`), so the kernel cannot drop pages of
    /// it. Piece by piece, and what is missing of a piece is read just before its lock: when the cache
    /// is full, reading all of it first would push out the pieces read before. It needs a memlock limit
    /// (`RLIMIT_MEMLOCK`) as large as the mapping; when it fails nothing stays locked.
    pub fn lock_in_ram(&self, file: &File) -> std::io::Result<()> {
        const STEP: usize = 64 << 20;
        let mut buf = vec![0u8; 4 << 20];
        for off in (0..self.len).step_by(STEP) {
            let n = STEP.min(self.len - off);
            for at in (off..off + n).step_by(buf.len()) {
                let take = buf.len().min(off + n - at);
                if !self.is_range_resident(at, take) {
                    file.read_exact_at(&mut buf[..take], at as u64)?;
                }
            }
            // SAFETY: `off + n <= len`, inside the mapping this value owns.
            if unsafe { libc::mlock(self.ptr.add(off) as *const c_void, n) } != 0 {
                let err = std::io::Error::last_os_error();
                unsafe {
                    let _ = libc::munlock(self.ptr as *const c_void, off + n);
                }
                return Err(err);
            }
        }
        self.locked.store(true, Ordering::Release);
        Ok(())
    }

    /// Did [`Self::lock_in_ram`] lock the mapping? Costs nothing, so a step may ask.
    #[inline]
    pub fn is_locked(&self) -> bool {
        self.locked.load(Ordering::Acquire)
    }

    /// Bytes of the mapping that are locked in RAM, from `/proc/self/smaps`; 0 where that cannot be read.
    /// Not for a step: the kernel walks every page of the process, a second with large pinned pools.
    pub fn locked_bytes(&self) -> usize {
        let (start, end) = (self.ptr as usize, self.ptr as usize + self.len);
        let (mut ours, mut kib) = (false, 0usize);
        let smaps = std::fs::read_to_string("/proc/self/smaps").unwrap_or_default();
        for line in smaps.lines() {
            let (word, rest) = line.split_once(' ').unwrap_or((line, ""));
            if word == "Locked:" && ours {
                kib += rest.trim_end_matches("kB").trim().parse().unwrap_or(0);
            } else if let Some((lo, _)) = word.split_once('-') {
                ours = usize::from_str_radix(lo, 16).is_ok_and(|lo| (start..end).contains(&lo));
            }
        }
        kib * 1024
    }

    /// Samples `samples` evenly-spaced 4KB pages via `mincore(2)` and returns
    /// `(resident_pages, sampled_pages)`. Always returns `(samples, samples)` on non-Linux.
    pub fn sampled_residency(&self, samples: usize) -> (usize, usize) {
        const PAGE_SZ: usize = 4096;
        if samples == 0 || self.len < PAGE_SZ || self.ptr.is_null() {
            return (samples, samples);
        }
        #[cfg(target_os = "linux")]
        {
            let total_pages = self.len / PAGE_SZ;
            let mut resident = 0usize;
            for s in 0..samples {
                let p_idx = (s * total_pages) / samples;
                let mut flag: libc::c_uchar = 0;
                let rc = unsafe {
                    libc::mincore(
                        self.ptr.add(p_idx * PAGE_SZ) as *mut c_void,
                        PAGE_SZ,
                        &mut flag,
                    )
                };
                if rc == 0 && (flag & 1) != 0 {
                    resident += 1;
                }
            }
            (resident, samples)
        }
        #[cfg(not(target_os = "linux"))]
        {
            (samples, samples)
        }
    }

    /// Returns `true` if every 4 KiB page overlapping `[offset .. offset + len)` is
    /// currently resident in the OS page cache (`mincore(2)`). Returns `false` on
    /// non-Linux, out-of-bounds offsets, or if `mincore(2)` fails.
    pub fn is_range_resident(&self, offset: usize, len: usize) -> bool {
        if len == 0 {
            return true;
        }
        if self.ptr.is_null() || offset >= self.len {
            return false;
        }
        #[cfg(target_os = "linux")]
        {
            const PAGE_SZ: usize = 4096;
            const BATCH_PAGES: usize = 256; // 1 MiB per stack-allocated mincore batch
            let start = offset & !(PAGE_SZ - 1);
            let end = offset.saturating_add(len).min(self.len);
            if end <= start {
                return false;
            }
            let mut flags = [0 as libc::c_uchar; BATCH_PAGES];
            let mut cur = start;
            while cur < end {
                let remaining = end - cur;
                let batch_pages = remaining.div_ceil(PAGE_SZ).min(BATCH_PAGES);
                let batch_bytes = (batch_pages * PAGE_SZ).min(self.len - cur);
                let rc = unsafe {
                    libc::mincore(
                        self.ptr.add(cur) as *mut c_void,
                        batch_bytes,
                        flags.as_mut_ptr(),
                    )
                };
                if rc != 0 {
                    return false;
                }
                if flags[..batch_pages].iter().any(|&f| (f & 1) == 0) {
                    return false;
                }
                cur = cur.saturating_add(batch_pages * PAGE_SZ);
            }
            true
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }
}

/// Parses Linux `/sys/devices/system/node/online` (e.g. `"0-1\n"` or `"0,2-3"`) into a
/// bitmask of online NUMA node indices in `0..63`. Returns `None` when empty or invalid.
#[cfg(any(target_os = "linux", test))]
fn parse_numa_online_mask(text: &str) -> Option<usize> {
    let mut mask = 0usize;
    let max_node = (usize::BITS as usize).saturating_sub(1);
    for token in text.trim().split(',') {
        let part = token.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((lo_s, hi_s)) = part.split_once('-') {
            let lo = lo_s.trim().parse::<usize>().ok()?;
            let hi = hi_s.trim().parse::<usize>().ok()?;
            if lo > hi {
                return None;
            }
            for node in lo..=hi.min(max_node.saturating_sub(1)) {
                mask |= 1usize << node;
            }
        } else {
            let node = part.parse::<usize>().ok()?;
            if node < max_node {
                mask |= 1usize << node;
            }
        }
    }
    (mask != 0).then_some(mask)
}

/// Best-effort per-thread NUMA interleaving (`MPOL_INTERLEAVE`) across all online NUMA
/// nodes so large multi-tens-of-GB page-cache warm-up spreads evenly across sockets on
/// dual-socket hosts instead of overflowing one socket's local LRU. No-op on single-node
/// hosts or when blocked by container seccomp.
pub fn set_thread_numa_interleave_all() -> bool {
    #[cfg(target_os = "linux")]
    {
        use std::sync::OnceLock;
        const MPOL_INTERLEAVE: libc::c_int = 3;
        static ONLINE_MASK: OnceLock<Option<usize>> = OnceLock::new();
        let Some(mask) = *ONLINE_MASK.get_or_init(|| {
            let text = std::fs::read_to_string("/sys/devices/system/node/online").ok()?;
            parse_numa_online_mask(&text)
        }) else {
            return false;
        };
        if mask.count_ones() <= 1 {
            return false;
        }
        let maxnode = usize::BITS as usize;
        let rc = unsafe {
            libc::syscall(
                libc::SYS_set_mempolicy,
                MPOL_INTERLEAVE,
                &mask as *const usize,
                maxnode,
            )
        };
        rc == 0
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

impl Drop for MmapReadOnly {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                let _ = libc::munmap(self.ptr as *mut c_void, self.len);
            }
            self.ptr = ptr::null();
            self.len = 0;
        }
    }
}

/// Hints to the OS kernel to drop cached pages for `[offset..offset+len]` of `file`.
#[inline]
pub fn fadvise_dontneed(file: &File, offset: i64, len: i64) {
    #[cfg(target_os = "linux")]
    unsafe {
        let _ = libc::posix_fadvise(
            file.as_raw_fd(),
            offset as libc::off_t,
            len as libc::off_t,
            libc::POSIX_FADV_DONTNEED,
        );
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, offset, len);
    }
}

/// Hints to the OS kernel to asynchronously read ahead `[offset..offset+len]` of `file`.
#[inline]
pub fn fadvise_willneed(file: &File, offset: i64, len: i64) {
    onecat_sys::os::fadvise_willneed(file, offset, len);
}

/// Ends the process at once with `code`, without the exit handlers of the loaded libraries.
///
/// `std::process::exit` runs them, the CUDA runtime's among them. They wait for what a thread that
/// is stuck inside the driver holds, so a process that is ended because of such a thread would
/// never end.
pub fn exit_without_handlers(code: i32) -> ! {
    // SAFETY: `_exit` takes no pointer and does not return.
    unsafe { libc::_exit(code) }
}

/// Non-faulting L1 cache prefetch hint at `slice[offset]`.
#[inline(always)]
pub fn prefetch_t0(slice: &[u8], offset: usize) {
    onecat_sys::os::prefetch_read_t0(slice, offset);
}

/// Sets the calling thread's NUMA allocation policy to `MPOL_INTERLEAVE` across all online nodes.
#[inline]
pub fn set_thread_numa_interleave() -> bool {
    onecat_sys::os::set_thread_numa_interleave()
}

/// Restores the calling thread's NUMA allocation policy to `MPOL_DEFAULT`.
#[inline]
pub fn reset_thread_numa_policy() {
    onecat_sys::os::reset_thread_numa_policy();
}

pub use onecat_sys::os::CpuDmaLatencyGuard;

/// Best-effort Linux `SO_BUSY_POLL` hint (microseconds) on a TCP socket.
#[inline]
pub fn set_tcp_busy_poll(stream: &std::net::TcpStream, usecs: i32) -> bool {
    onecat_sys::os::set_tcp_busy_poll(stream, usecs)
}

/// Parses `/proc/meminfo` `MemAvailable:` (in KiB) into bytes.
#[inline]
pub(crate) fn parse_meminfo_available_bytes(content: &str) -> Option<u64> {
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return kb.checked_mul(1024);
        }
    }
    None
}

/// Parses a cgroup v2 (`memory.max` + `memory.current`) or v1 (`memory.limit_in_bytes` +
/// `memory.usage_in_bytes`) remaining-RAM pair, ignoring `"max"` or sentinel limits >= 1 PiB.
#[inline]
pub(crate) fn parse_cgroup_available_bytes(limit_raw: &str, current_raw: &str) -> Option<u64> {
    const MAX_REAL_LIMIT: u64 = 1u64 << 50; // 1 PiB sentinel filter for unlimited cgroups
    let limit_str = limit_raw.trim();
    if limit_str.is_empty() || limit_str == "max" {
        return None;
    }
    let limit: u64 = limit_str.parse().ok()?;
    if limit == 0 || limit >= MAX_REAL_LIMIT {
        return None;
    }
    let current: u64 = current_raw.trim().parse().ok()?;
    Some(limit.saturating_sub(current))
}

/// Detects container-aware available host RAM in bytes on Linux (`min(MemAvailable, cgroup_avail)`).
/// Returns `None` on non-Linux hosts or if procfs/sysfs cannot be read.
pub fn available_host_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let proc_avail = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|s| parse_meminfo_available_bytes(&s));
        let cg_v2 = std::fs::read_to_string("/sys/fs/cgroup/memory.max")
            .ok()
            .zip(std::fs::read_to_string("/sys/fs/cgroup/memory.current").ok())
            .and_then(|(lim, cur)| parse_cgroup_available_bytes(&lim, &cur));
        let cg_v1 = if cg_v2.is_none() {
            std::fs::read_to_string("/sys/fs/cgroup/memory/memory.limit_in_bytes")
                .ok()
                .zip(std::fs::read_to_string("/sys/fs/cgroup/memory/memory.usage_in_bytes").ok())
                .and_then(|(lim, cur)| parse_cgroup_available_bytes(&lim, &cur))
        } else {
            None
        };
        let cg_avail = cg_v2.or(cg_v1);
        match (proc_avail, cg_avail) {
            (Some(p), Some(c)) => Some(p.min(c)),
            (Some(p), None) => Some(p),
            (None, Some(c)) => Some(c),
            (None, None) => None,
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// What a NUMA node can still give, free or file cache, from its `/sys/devices/system/node/nodeN/meminfo`.
#[cfg(any(target_os = "linux", test))]
fn parse_node_available_bytes(content: &str) -> Option<u64> {
    let kib = |name: &str| -> Option<u64> {
        let line = content.lines().find(|line| line.contains(name))?;
        line.split_whitespace().rev().nth(1)?.parse().ok()
    };
    Some((kib("MemFree:")? + kib("Active(file):")? + kib("Inactive(file):")?) * 1024)
}

/// `available_host_ram_bytes`, counted only on the NUMA nodes this process may take memory from
/// (`docker run --cpuset-mems`): the kernel fails or swaps there while another node has plenty.
pub fn available_bound_ram_bytes() -> Option<u64> {
    let host = available_host_ram_bytes();
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let list = status
            .lines()
            .find_map(|l| l.strip_prefix("Mems_allowed_list:"));
        let mask = list.and_then(parse_numa_online_mask).unwrap_or(0);
        let nodes = (0..usize::BITS).filter(|n| mask >> n & 1 == 1);
        let bound: Option<u64> = nodes
            .map(|n| {
                let path = format!("/sys/devices/system/node/node{n}/meminfo");
                parse_node_available_bytes(&std::fs::read_to_string(path).ok()?)
            })
            .sum();
        if let (Some(host), Some(bound @ 1..)) = (host, bound) {
            return Some(host.min(bound));
        }
    }
    host
}

/// Fast 8x-unrolled byte-to-u16 LUT decode (`dst[i] = lut[src[i]]`) with zero bounds checks in the hot loop.
#[inline(always)]
pub fn decode_fp8_row_lut(src: &[u8], dst: &mut [u16], lut: &[u16; 256]) {
    let n = src.len().min(dst.len());
    let mut d = 0usize;
    unsafe {
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        while d + 8 <= n {
            *dp.add(d) = *lut.get_unchecked(*sp.add(d) as usize);
            *dp.add(d + 1) = *lut.get_unchecked(*sp.add(d + 1) as usize);
            *dp.add(d + 2) = *lut.get_unchecked(*sp.add(d + 2) as usize);
            *dp.add(d + 3) = *lut.get_unchecked(*sp.add(d + 3) as usize);
            *dp.add(d + 4) = *lut.get_unchecked(*sp.add(d + 4) as usize);
            *dp.add(d + 5) = *lut.get_unchecked(*sp.add(d + 5) as usize);
            *dp.add(d + 6) = *lut.get_unchecked(*sp.add(d + 6) as usize);
            *dp.add(d + 7) = *lut.get_unchecked(*sp.add(d + 7) as usize);
            d += 8;
        }
        while d < n {
            *dp.add(d) = *lut.get_unchecked(*sp.add(d) as usize);
            d += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        MmapReadOnly, parse_cgroup_available_bytes, parse_meminfo_available_bytes,
        parse_node_available_bytes, parse_numa_online_mask,
    };

    #[test]
    fn parse_host_ram_helpers_handle_meminfo_and_cgroup_limits() {
        let meminfo = "MemTotal:       65536000 kB\nMemFree:        12000000 kB\nMemAvailable:   33554432 kB\n";
        assert_eq!(
            parse_meminfo_available_bytes(meminfo),
            Some(32 * 1024 * 1024 * 1024)
        );
        assert_eq!(parse_meminfo_available_bytes("MemTotal: 1024 kB\n"), None);
        assert_eq!(parse_cgroup_available_bytes("max\n", "1234\n"), None);
        assert_eq!(
            parse_cgroup_available_bytes("9223372036854771712\n", "1024\n"),
            None
        );
        assert_eq!(
            parse_cgroup_available_bytes("17179869184\n", "4294967296\n"),
            Some(12 * 1024 * 1024 * 1024)
        );
    }

    #[test]
    fn a_node_can_give_its_free_memory_and_its_file_cache() {
        let node = "Node 1 MemTotal:       264189952 kB\nNode 1 MemFree:         1757812 kB\n\
                    Node 1 Active:          1900000 kB\nNode 1 Inactive:       220000000 kB\n\
                    Node 1 Active(anon):       1000 kB\nNode 1 Active(file):    1953125 kB\n\
                    Node 1 Inactive(file): 209082031 kB\nNode 1 Unevictable:        3072 kB\n";
        assert_eq!(
            parse_node_available_bytes(node),
            Some((1_757_812 + 1_953_125 + 209_082_031) * 1024)
        );
        assert_eq!(parse_node_available_bytes("Node 1 MemFree: 5 kB\n"), None);
    }

    #[test]
    fn parse_numa_online_mask_handles_ranges_lists_and_invalid() {
        assert_eq!(parse_numa_online_mask("0\n"), Some(0b1));
        assert_eq!(parse_numa_online_mask("0-1\n"), Some(0b11));
        assert_eq!(parse_numa_online_mask("0,2-3\n"), Some(0b1101));
        assert_eq!(parse_numa_online_mask(""), None);
        assert_eq!(parse_numa_online_mask("3-1"), None);
        assert_eq!(parse_numa_online_mask("abc"), None);
    }

    #[test]
    fn mmap_is_range_resident_bounds_and_touched_pages() {
        let path = std::env::temp_dir().join(format!(
            "onecat_host_mincore_test_{}.bin",
            std::process::id()
        ));
        let data = vec![0x3Cu8; 16 * 1024];
        std::fs::write(&path, &data).unwrap();
        let mmap = MmapReadOnly::open_random(&path).unwrap();
        assert!(mmap.is_range_resident(0, 0));
        assert!(!mmap.is_range_resident(data.len(), 4096));
        let sum: usize = mmap
            .as_slice()
            .iter()
            .step_by(4096)
            .map(|&b| b as usize)
            .sum();
        assert!(sum > 0);
        #[cfg(target_os = "linux")]
        assert!(mmap.is_range_resident(0, data.len()));
        #[cfg(not(target_os = "linux"))]
        assert!(!mmap.is_range_resident(0, data.len()));
        drop(mmap);
        let _ = std::fs::remove_file(&path);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_locked_mapping_is_locked_to_its_last_page() {
        let path =
            std::env::temp_dir().join(format!("onecat_host_mlock_test_{}.bin", std::process::id()));
        std::fs::write(&path, vec![0x3Cu8; 65 * 1024]).unwrap();
        let mmap = MmapReadOnly::open_random(&path).unwrap();
        assert_eq!(mmap.locked_bytes(), 0);
        mmap.lock_in_ram(&std::fs::File::open(&path).unwrap())
            .unwrap();
        assert_eq!(mmap.locked_bytes(), 68 * 1024);
        drop(mmap);
        let _ = std::fs::remove_file(&path);
    }
}
