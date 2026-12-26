// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — One mapping of the PLE table for all ranks, locked in RAM.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::thread;
use std::time::{Duration, Instant};

use onecat_ops::host::available_bound_ram_bytes;
use onecat_ops::mem::MmapReadOnly;
use tracing::info;

use super::ple_prefetch::ple_prefetch_active;

const POLL: Duration = Duration::from_millis(200);

/// Tables that are mapped now, by their canonical path.
static TABLES: Mutex<Vec<SharedTable>> = Mutex::new(Vec::new());
/// Held by the thread that locks a table: a second one finds the work done.
static LOCKING: Mutex<()> = Mutex::new(());

struct SharedTable {
    path: PathBuf,
    table: Weak<MmapReadOnly>,
    /// Keeps a table that was locked ahead mapped until the first rank asks for it.
    waiting: Option<Arc<MmapReadOnly>>,
}

/// Maps the table, or returns the mapping another rank has: its pages are mapped, and locked, once.
pub(super) fn open_shared_table(path: &Path) -> anyhow::Result<Arc<MmapReadOnly>> {
    let key = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let mut tables = TABLES.lock().unwrap_or_else(PoisonError::into_inner);
    tables.retain(|t| t.table.strong_count() > 0);
    if let Some(known) = tables.iter_mut().find(|t| t.path == key)
        && let Some(table) = known.waiting.take().or_else(|| known.table.upgrade())
    {
        return Ok(table);
    }
    let table = Arc::new(MmapReadOnly::open_random(path)?);
    tables.push(SharedTable {
        path: key,
        table: Arc::downgrade(&table),
        waiting: None,
    });
    Ok(table)
}

/// Starts to lock the table while the weights load, before `pinned_later` bytes are pinned in host
/// RAM for the KV pool. Those come out of the page cache, and the table's pages with them; the
/// warm-up that brings them back stands aside for every request, so an engine that is used right
/// after its start read rows from the disk for minutes. Without room for both nothing happens here,
/// and [`lock_table_when_warm`] looks again.
pub(super) fn lock_table_early(path: &Path, pinned_later: u64) {
    let Ok(table) = open_shared_table(path) else {
        return;
    };
    if !room_for(&table, pinned_later) {
        return;
    }
    let mut tables = TABLES.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(ours) = tables
        .iter_mut()
        .find(|t| std::ptr::eq(t.table.as_ptr(), Arc::as_ptr(&table)))
    {
        ours.waiting = Some(Arc::clone(&table));
    }
    drop(tables);
    let path = path.to_path_buf();
    let _ = thread::Builder::new()
        .name("onecat-ple-lock".to_string())
        .spawn(move || lock_table(&path, &table));
}

/// Locks the table in RAM once its warm-up is over, on a thread of its own, if it is not locked yet.
///
/// Page cache is the first thing the kernel takes back when a socket's memory runs short, for the
/// model's own weights, a pinned KV pool or another engine, and the warm-up does not run again. A
/// row that is gone then costs a disk read in the middle of a step, and every token looks up 16.
pub(super) fn lock_table_when_warm(path: &Path, table: &Arc<MmapReadOnly>) {
    let (path, table) = (path.to_path_buf(), Arc::downgrade(table));
    let _ = thread::Builder::new()
        .name("onecat-ple-lock".to_string())
        .spawn(move || {
            while ple_prefetch_active() {
                if table.strong_count() == 0 {
                    return;
                }
                thread::sleep(POLL);
            }
            if let Some(table) = table.upgrade() {
                lock_table(&path, &table);
            }
        });
}

/// Is there RAM for the table and `more` bytes? Its own pages count as available; a quarter of its
/// size stays for the rest.
fn room_for(table: &MmapReadOnly, more: u64) -> bool {
    let len = table.len() as u64;
    let need = (len + len / 4).saturating_add(more);
    available_bound_ram_bytes().is_none_or(|avail| avail >= need)
}

fn lock_table(path: &Path, table: &MmapReadOnly) {
    let _one = LOCKING.lock().unwrap_or_else(PoisonError::into_inner);
    let len = table.len() as u64;
    if table.locked_bytes() as u64 >= len {
        return;
    }
    if !room_for(table, 0) {
        info!(table = %path.display(), "the PLE table stays unlocked: not enough free host RAM");
        return;
    }
    let t0 = Instant::now();
    match fs::File::open(path).and_then(|file| table.lock_in_ram(&file)) {
        Ok(()) => info!(
            table = %path.display(),
            gb = format_args!("{:.2}", len as f64 / 1e9),
            elapsed_s = format_args!("{:.2}", t0.elapsed().as_secs_f64()),
            "locked the PLE table in RAM"
        ),
        Err(err) => {
            let memlock_bytes = read_effective_memlock_bytes();
            let in_user_slice = in_systemd_user_slice();
            let hint = if in_user_slice {
                "running under a systemd user slice (unit-level LimitMEMLOCK=infinity is silently ignored without CAP_SYS_RESOURCE): raise the limit via /etc/security/limits.d/ or DefaultLimitMEMLOCK=infinity in /etc/systemd/user.conf, then verify with `grep locked /proc/<pid>/limits`"
            } else {
                "raise RLIMIT_MEMLOCK via `LimitMEMLOCK=infinity` (systemd system unit), `ulimit -l unlimited` (shell), or `docker run --ulimit memlock=-1` (Docker), then verify with `grep locked /proc/<pid>/limits`"
            };
            info!(
                table = %path.display(),
                table_gb = format_args!("{:.2}", len as f64 / 1e9),
                effective_memlock_bytes = ?memlock_bytes,
                systemd_user_slice = in_user_slice,
                %err,
                "the PLE table stays unlocked, so the kernel may drop parts of it: {hint}"
            );
        }
    }
}

fn read_effective_memlock_bytes() -> Option<u64> {
    let limits = fs::read_to_string("/proc/self/limits").ok()?;
    for line in limits.lines() {
        if let Some(rest) = line.strip_prefix("Max locked memory") {
            let soft = rest.split_whitespace().next()?;
            if soft.eq_ignore_ascii_case("unlimited") {
                return None;
            }
            return soft.parse::<u64>().ok();
        }
    }
    None
}

fn in_systemd_user_slice() -> bool {
    fs::read_to_string("/proc/self/cgroup")
        .map(|s| s.contains("user.slice") || s.contains("/user@"))
        .unwrap_or(false)
}

#[cfg(test)]
#[cfg(target_os = "linux")]
mod tests {
    use super::super::ple_prefetch::TEST_LOCK;
    use super::super::start_ple_prefetch_for_pack_dir;
    use super::*;

    #[test]
    fn a_warm_table_is_mapped_once_and_locked() {
        let name = format!("onecat_ple_lock_{}.bin", std::process::id());
        let path = std::env::temp_dir().join(name);
        fs::write(&path, vec![0x42u8; 256 * 1024]).unwrap();
        let table = open_shared_table(&path).unwrap();
        assert!(Arc::ptr_eq(&table, &open_shared_table(&path).unwrap()));
        assert_eq!(table.locked_bytes(), 0);

        lock_table_when_warm(&path, &table);
        let deadline = Instant::now() + Duration::from_secs(20);
        while table.locked_bytes() != 256 * 1024 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(table.locked_bytes(), 256 * 1024);

        // Locked once is enough: a second call leaves it alone.
        lock_table(&path, &table);
        assert_eq!(table.locked_bytes(), 256 * 1024);

        // A mapping nobody uses any more is not handed out again.
        while Arc::strong_count(&table) > 1 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(20));
        }
        drop(table);
        assert_eq!(open_shared_table(&path).unwrap().locked_bytes(), 0);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn a_table_is_locked_while_the_weights_load_if_the_pool_fits_beside_it() {
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = std::env::temp_dir().join(format!("onecat_ple_early_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ple_ngram_fp8.bin");
        fs::write(&path, vec![0x17u8; 256 * 1024]).unwrap();

        start_ple_prefetch_for_pack_dir(&dir, u64::MAX / 2);
        thread::sleep(Duration::from_millis(300));
        assert_eq!(open_shared_table(&path).unwrap().locked_bytes(), 0);

        // Nobody has the table mapped when this returns; the model gets the locked mapping later.
        start_ple_prefetch_for_pack_dir(&dir, 0);
        thread::sleep(Duration::from_millis(300));
        let table = open_shared_table(&path).unwrap();
        let deadline = Instant::now() + Duration::from_secs(20);
        while table.locked_bytes() != 256 * 1024 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(table.locked_bytes(), 256 * 1024);

        // And it goes with the model.
        while Arc::strong_count(&table) > 1 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(Arc::strong_count(&table), 1);
        let _ = fs::remove_dir_all(&dir);
    }
}
