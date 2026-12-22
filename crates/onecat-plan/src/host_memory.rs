// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Startup, load and wake RAM estimates for the high-capacity Host KV backend only.

use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, bail};

const GIB: u64 = 1 << 30;
const MEMINFO: &str = "/proc/meminfo";
const CGROUP: &str = "/proc/self/cgroup";
const MOUNTINFO: &str = "/proc/self/mountinfo";

/// Estimates how many more host bytes the instance (all ranks together) can allocate.
///
/// `None` selects automatic sizing (including a configured GiB value of zero).
/// `Some` caps the additional bytes; `Some(0)` means the explicit cap is exhausted.
/// Pass the full cap when no allocations covered by it are live. Otherwise deduct
/// those live bytes **from the cap only**. Do not deduct allocations already
/// reflected in the snapshot from the returned headroom. Compare the estimate
/// with not-yet-charged allocations, including staging; it is not a pinning guarantee.
/// Call once per planning stage, not once per rank.
pub fn hostkv_available_bytes(remaining_cap_bytes: Option<u64>) -> Result<u64> {
    probe_with(
        |path| {
            if cfg!(target_os = "linux") {
                std::fs::read_to_string(path).ok()
            } else {
                None
            }
        },
        remaining_cap_bytes,
    )
}

fn probe_with(
    read: impl Fn(&Path) -> Option<String>,
    remaining_cap_bytes: Option<u64>,
) -> Result<u64> {
    let meminfo = read(Path::new(MEMINFO)).unwrap_or_default();
    let meminfo_bytes = |key| {
        let value = meminfo.lines().find_map(|line| line.strip_prefix(key))?;
        let mut fields = value.split_whitespace();
        let kib = fields.next()?.parse::<u64>().ok()?;
        (fields.next()? == "kB").then_some(())?;
        kib.checked_mul(1024)
    };
    let host_total = meminfo_bytes("MemTotal:").filter(|&total| total > 0);
    let host_available = meminfo_bytes("MemAvailable:");
    let cgroup = cgroup_bounds(&read);
    let missing = match (host_total, host_available) {
        (None, None) => Some("/proc/meminfo MemTotal and MemAvailable"),
        (None, _) => Some("/proc/meminfo MemTotal"),
        (_, None) => Some("/proc/meminfo MemAvailable"),
        _ => cgroup.missing.as_deref(),
    };
    if remaining_cap_bytes.is_none()
        && let Some(missing) = missing
    {
        bail!("cannot size Host KV RAM automatically: missing {missing}; specify --hostkv-ram-gb");
    }

    let total = min_known(host_total, cgroup.total);
    let available = min_known(host_available, cgroup.available);
    // With partial readings, T is still a ceiling, not a substitute for measured A.
    let ceiling = min_known(total, available);
    let reserve = ceiling.map(|_| total.map_or(4 * GIB, |t| (t / 32).clamp(4 * GIB, 16 * GIB)));
    let system_budget = ceiling.zip(reserve).map(|(a, r)| a.saturating_sub(r));
    let budget = min_known(system_budget, remaining_cap_bytes)
        .context("missing Host KV RAM budget; specify --hostkv-ram-gb")?;
    tracing::debug!(
        host_total_bytes = ?host_total,
        host_available_bytes = ?host_available,
        cgroup_total_bytes = ?cgroup.total,
        cgroup_available_bytes = ?cgroup.available,
        reserve_bytes = ?reserve,
        ?remaining_cap_bytes,
        budget_bytes = budget,
        ?missing,
        "Host KV RAM estimate for additional allocations"
    );
    Ok(budget)
}

fn min_known(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    a.into_iter().chain(b).min()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CgroupVersion {
    V1,
    V2,
}

#[derive(Default)]
struct CgroupBounds {
    total: Option<u64>,
    available: Option<u64>,
    missing: Option<String>,
}

fn membership(text: &str) -> Option<(CgroupVersion, &str)> {
    let mut v2 = None;
    for line in text.lines() {
        let Some((id, rest)) = line.split_once(':') else {
            continue;
        };
        let Some((controllers, path)) = rest.split_once(':') else {
            continue;
        };
        if controllers.split(',').any(|name| name == "memory") {
            return Some((CgroupVersion::V1, path));
        }
        if id == "0" && controllers.is_empty() {
            v2 = Some((CgroupVersion::V2, path));
        }
    }
    v2
}

fn mount_path(field: &str) -> PathBuf {
    // procfs escapes whitespace and backslashes in mountinfo paths.
    field
        .replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
        .into()
}

fn cgroup_dirs(mountinfo: &str, version: CgroupVersion, path: &Path) -> Option<(PathBuf, PathBuf)> {
    if !path.is_absolute() || path.components().any(|c| c == Component::ParentDir) {
        return None;
    }
    mountinfo
        .lines()
        .filter_map(|line| {
            let (pre, post) = line.split_once(" - ")?;
            let mut fields = post.split_whitespace();
            match (version, fields.next()?) {
                (CgroupVersion::V2, "cgroup2") => (),
                (CgroupVersion::V1, "cgroup")
                    if fields.nth(1)?.split(',').any(|opt| opt == "memory") => {}
                _ => return None,
            }
            let mut fields = pre.split_whitespace().skip(3);
            let root = mount_path(fields.next()?);
            let mount = mount_path(fields.next()?);
            let relative = path.strip_prefix(&root).ok()?;
            let leaf = mount.join(relative);
            Some((root.components().count(), mount, leaf))
        })
        // Prefer the mount exposing the most ancestors of this cgroup.
        .min_by_key(|(depth, _, _)| *depth)
        .map(|(_, mount, leaf)| (mount, leaf))
}

fn stat_bytes(stat: &str, key: &str) -> Option<u64> {
    stat.lines().find_map(|line| {
        let mut fields = line.split_whitespace();
        (fields.next()? == key).then_some(())?;
        fields.next()?.parse().ok()
    })
}

fn cgroup_bounds(read: &impl Fn(&Path) -> Option<String>) -> CgroupBounds {
    let mut bounds = CgroupBounds::default();
    let Some(groups) = read(Path::new(CGROUP)) else {
        bounds.missing = Some(CGROUP.into());
        return bounds;
    };
    let Some((version, path)) = membership(&groups) else {
        return bounds;
    };
    let mountinfo = read(Path::new(MOUNTINFO)).unwrap_or_default();
    let Some((mount, leaf)) = cgroup_dirs(&mountinfo, version, Path::new(path)) else {
        bounds.missing = Some(format!("memory cgroup mount for {path} in {MOUNTINFO}"));
        return bounds;
    };
    let v1 = version == CgroupVersion::V1;
    let (limit_file, usage_file, inactive_key) = if v1 {
        (
            "memory.limit_in_bytes",
            "memory.usage_in_bytes",
            "total_inactive_file",
        )
    } else {
        ("memory.max", "memory.current", "inactive_file")
    };
    // v1's unlimited sentinel is page-aligned near i64::MAX. v2 uses "max".
    let finite = |limit| !v1 || limit < (1u64 << 60);
    let mut hierarchical_limit = None;
    for dir in leaf.ancestors().take_while(|dir| dir.starts_with(&mount)) {
        let read_here = |file| read(&dir.join(file));
        let hierarchical = !v1 || read_here("memory.use_hierarchy").is_none_or(|s| s.trim() != "0");
        if !hierarchical && dir != leaf {
            continue;
        }
        let limit = read_here(limit_file)
            .and_then(|s| s.trim().parse::<u64>().ok())
            .filter(|&limit| finite(limit));
        let stat = if limit.is_some() || (v1 && dir == leaf) {
            read_here("memory.stat").unwrap_or_default()
        } else {
            String::new()
        };
        if v1 && hierarchical && dir == leaf {
            hierarchical_limit =
                stat_bytes(&stat, "hierarchical_memory_limit").filter(|&limit| finite(limit));
        }
        let Some(limit) = limit else { continue };
        bounds.total = min_known(bounds.total, Some(limit));
        let Some(usage) = read_here(usage_file).and_then(|s| s.trim().parse::<u64>().ok()) else {
            bounds.missing = Some(dir.join(usage_file).display().to_string());
            continue;
        };
        let inactive = if hierarchical {
            stat_bytes(&stat, inactive_key)
        } else {
            None
        };
        // Credit only inactive file bytes from the same cgroup and scope as usage.
        let remaining = limit.saturating_sub(usage.saturating_sub(inactive.unwrap_or(0)));
        bounds.available = min_known(bounds.available, Some(remaining));
    }
    if let Some(limit) = hierarchical_limit.filter(|&l| bounds.total.is_none_or(|t| l < t)) {
        // An unmounted ancestor's v1 limit is visible in the leaf stat, but its usage isn't.
        bounds.total = Some(limit);
        bounds.missing = Some("usage for the ancestor's hierarchical_memory_limit".into());
    }
    bounds
}

#[cfg(test)]
#[path = "host_memory_tests.rs"]
mod tests;
