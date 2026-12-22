// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use std::collections::HashMap;

use super::*;

const MOUNT: &str = "/sys/fs/cgroup";
const V2_MOUNT: &str = "30 24 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n";
const LEAF: &str = "/sys/fs/cgroup/parent/leaf";
const PARENT: &str = "/sys/fs/cgroup/parent";
const V1_MOUNT: &str = "40 30 0:35 / /mem rw - cgroup cgroup rw,memory\n";

#[derive(Default)]
struct Files(HashMap<String, String>);

impl Files {
    fn host(total: u64, available: u64) -> Self {
        let mut fs = Self::default();
        fs.set(
            MEMINFO,
            format!(
                "MemTotal: {} kB\nMemAvailable: {} kB\n",
                total * GIB / 1024,
                available * GIB / 1024
            ),
        );
        fs.set(CGROUP, "4:cpu:/\n");
        fs
    }

    fn v2(total: u64, available: u64, membership: &str) -> Self {
        let mut fs = Self::host(total, available);
        fs.set(CGROUP, format!("0::{membership}\n"));
        fs.set(MOUNTINFO, V2_MOUNT);
        fs
    }

    fn set(&mut self, path: &str, contents: impl Into<String>) {
        self.0.insert(path.into(), contents.into());
    }

    fn level_v2(&mut self, dir: &str, limit: u64, usage: u64) {
        self.set(&format!("{dir}/memory.max"), (limit * GIB).to_string());
        self.set(&format!("{dir}/memory.current"), (usage * GIB).to_string());
    }

    fn level_v1(&mut self, dir: &str, limit: u64, usage: u64) {
        self.set(
            &format!("{dir}/memory.limit_in_bytes"),
            (limit * GIB).to_string(),
        );
        self.set(
            &format!("{dir}/memory.usage_in_bytes"),
            (usage * GIB).to_string(),
        );
    }

    fn budget(&self, cap: Option<u64>) -> Result<u64> {
        probe_with(|path| self.0.get(path.to_str()?).cloned(), cap)
    }
}

#[test]
fn applies_one_reserve_with_floor_and_ceiling() {
    for (total, available, expected) in [(64, 32, 28), (64, 0, 0), (64, 3, 0), (768, 600, 584)] {
        assert_eq!(
            Files::host(total, available).budget(None).unwrap(),
            expected * GIB
        );
    }
    // Integer bytes, not rounded to GiB or MiB.
    let mut fs = Files::host(200, 180);
    fs.set(
        MEMINFO,
        "MemTotal: 209715201 kB\nMemAvailable: 188743680 kB\n",
    );
    assert_eq!(
        fs.budget(None).unwrap(),
        180 * GIB - (200 * GIB + 1024) / 32
    );
}

#[test]
fn b1_v2_file_credit_is_same_level_and_never_added_to_host() {
    let mut fs = Files::v2(512, 400, "/parent/leaf");
    fs.level_v2(LEAF, 200, 70);
    fs.set(
        &format!("{PARENT}/memory.stat"),
        format!("inactive_file {}\n", 60 * GIB),
    );
    let cap = Some(144 * GIB);
    let reserve = 200 * GIB / 32;
    // Missing stat or active/other file bytes alone do not count.
    assert_eq!(fs.budget(cap).unwrap(), 130 * GIB - reserve);
    fs.set(
        &format!("{LEAF}/memory.stat"),
        format!(
            "active_file {0}\nfile {0}\ntotal_inactive_file {0}\n",
            60 * GIB
        ),
    );
    assert_eq!(fs.budget(cap).unwrap(), 130 * GIB - reserve);
    fs.set(
        &format!("{LEAF}/memory.stat"),
        format!("inactive_file {}\n", 60 * GIB),
    );
    assert_eq!(fs.budget(None).unwrap(), 190 * GIB - reserve);
    assert_eq!(fs.budget(cap).unwrap(), 144 * GIB);
    fs.set(
        MEMINFO,
        "MemTotal: 536870912 kB\nMemAvailable: 146800640 kB\n",
    );
    assert_eq!(fs.budget(cap).unwrap(), 140 * GIB - reserve);
}

#[test]
fn total_and_remaining_can_be_limited_by_different_ancestors() {
    let mut fs = Files::v2(512, 400, "/parent/leaf");
    fs.level_v2(LEAF, 160, 10);
    fs.level_v2(PARENT, 256, 156);
    assert_eq!(fs.budget(None).unwrap(), 95 * GIB);
    fs.set(
        &format!("{PARENT}/memory.stat"),
        format!("inactive_file {}\n", 60 * GIB),
    );
    assert_eq!(fs.budget(None).unwrap(), 145 * GIB);
    fs.level_v2(MOUNT, 216, 196);
    assert_eq!(fs.budget(None).unwrap(), 15 * GIB);
}

#[test]
fn file_credit_is_subtracted_from_usage_before_applying_limit() {
    let mut fs = Files::v2(512, 400, "/");
    fs.level_v2(MOUNT, 64, 70);
    let stat = format!("{MOUNT}/memory.stat");
    fs.set(&stat, format!("inactive_file {}\n", 20 * GIB));
    assert_eq!(fs.budget(None).unwrap(), 10 * GIB);
    fs.set(&stat, format!("inactive_file {}\n", 80 * GIB));
    assert_eq!(fs.budget(None).unwrap(), 60 * GIB);
    fs.set(&stat, "inactive_file unknown\n");
    assert_eq!(fs.budget(None).unwrap(), 0);
}

#[test]
fn v2_ignores_throttle_threshold_but_honors_zero_hard_limit() {
    let mut fs = Files::v2(64, 32, "/");
    fs.set(&format!("{MOUNT}/memory.max"), "max\n");
    fs.set(&format!("{MOUNT}/memory.high"), "1\n");
    assert_eq!(fs.budget(None).unwrap(), 28 * GIB);
    fs.level_v2(MOUNT, 0, 0);
    assert_eq!(fs.budget(Some(1)).unwrap(), 0);
}

#[test]
fn v1_walks_ancestors_and_uses_hierarchical_inactive_file_only() {
    let mut fs = Files::host(512, 400);
    fs.set(CGROUP, "0::/\n4:cpu,memory:/parent/leaf\n");
    fs.set(MOUNTINFO, format!("{V2_MOUNT}{V1_MOUNT}"));
    fs.set(
        "/mem/parent/leaf/memory.limit_in_bytes",
        "9223372036854771712\n",
    );
    fs.set(
        "/mem/parent/leaf/memory.usage_in_bytes",
        (10 * GIB).to_string(),
    );
    fs.level_v1("/mem/parent", 160, 60);
    let stat = "/mem/parent/memory.stat";
    fs.set(
        stat,
        format!(
            "inactive_file {0}\ntotal_active_file {0}\ntotal_cache {0}\n",
            50 * GIB
        ),
    );
    assert_eq!(fs.budget(None).unwrap(), 95 * GIB);
    fs.set(stat, format!("total_inactive_file {}\n", 30 * GIB));
    assert_eq!(fs.budget(None).unwrap(), 125 * GIB);
    fs.level_v1("/mem/parent", 160, 160);
    fs.set("/mem/parent/memory.use_hierarchy", "0\n");
    fs.level_v1("/mem/parent/leaf", 64, 20);
    fs.set("/mem/parent/leaf/memory.use_hierarchy", "0\n");
    fs.set(
        "/mem/parent/leaf/memory.stat",
        format!("total_inactive_file {}\n", 10 * GIB),
    );
    assert_eq!(fs.budget(None).unwrap(), 40 * GIB);
}

#[test]
fn v1_hidden_ancestor_cap_is_not_paired_with_leaf_usage() {
    let mut fs = Files::host(512, 400);
    fs.set(CGROUP, "4:memory:/parent/leaf\n");
    fs.set(
        MOUNTINFO,
        "40 30 0:35 /parent/leaf /mem rw - cgroup cgroup rw,memory\n",
    );
    fs.level_v1("/mem", 200, 150);
    fs.set(
        "/mem/memory.stat",
        format!("hierarchical_memory_limit {}\n", 160 * GIB),
    );
    let error = fs.budget(None).unwrap_err().to_string();
    assert!(error.contains("hierarchical_memory_limit"));
    assert_eq!(fs.budget(Some(144 * GIB)).unwrap(), 45 * GIB);
}

#[test]
fn mount_root_is_resolved_without_crossing_into_the_mount_parent() {
    let mut fs = Files::v2(512, 400, "/my slice/leaf");
    fs.set(
        MOUNTINFO,
        "30 24 0:26 /my\\040slice /alt/cg rw - cgroup2 cgroup rw\n",
    );
    fs.level_v2("/alt/cg/leaf", 160, 10);
    fs.level_v2("/alt/cg", 256, 156);
    fs.level_v2("/alt", 64, 64);
    assert_eq!(fs.budget(None).unwrap(), 95 * GIB);
    fs.set(CGROUP, "0::/my slice-extra/leaf\n");
    assert!(fs.budget(None).unwrap_err().to_string().contains(MOUNTINFO));
    assert_eq!(fs.budget(Some(144 * GIB)).unwrap(), 144 * GIB);
}

#[test]
fn missing_host_fields_require_explicit_cap_but_apply_known_bounds() {
    let cap = Some(144 * GIB);
    let mut fs = Files::v2(512, 400, "/");
    fs.0.remove(MEMINFO);
    let err = fs.budget(None).unwrap_err().to_string();
    for text in ["MemTotal", "MemAvailable", "--hostkv-ram-gb"] {
        assert!(err.contains(text));
    }
    assert_eq!(fs.budget(cap).unwrap(), 144 * GIB);
    fs.level_v2(MOUNT, 200, 70);
    assert_eq!(fs.budget(cap).unwrap(), 130 * GIB - 200 * GIB / 32);

    let mut fs = Files::host(200, 160);
    fs.set(MEMINFO, "MemAvailable: 139264 kB\n");
    assert!(
        fs.budget(None)
            .unwrap_err()
            .to_string()
            .contains("MemTotal")
    );
    assert_eq!(fs.budget(cap).unwrap(), 0);
    fs.set(MEMINFO, "MemTotal: 67108864 kB\n");
    assert!(
        fs.budget(None)
            .unwrap_err()
            .to_string()
            .contains("MemAvailable")
    );
    assert_eq!(fs.budget(cap).unwrap(), 60 * GIB);
}

#[test]
fn finite_limit_with_missing_usage_is_not_unlimited_or_zero_usage() {
    let mut fs = Files::v2(512, 400, "/parent/leaf");
    fs.set(&format!("{LEAF}/memory.max"), (64 * GIB).to_string());
    fs.level_v2(PARENT, 256, 200);
    assert!(
        fs.budget(None)
            .unwrap_err()
            .to_string()
            .contains("leaf/memory.current")
    );
    assert_eq!(fs.budget(Some(144 * GIB)).unwrap(), 52 * GIB);
    fs.0.remove(&format!("{PARENT}/memory.max"));
    assert_eq!(fs.budget(Some(144 * GIB)).unwrap(), 60 * GIB);
}

#[test]
fn reprobe_compares_additional_bytes_without_charging_live_allocations_twice() {
    let mut fs = Files::v2(512, 400, "/");
    fs.level_v2(MOUNT, 200, 30);
    assert_eq!(fs.budget(Some(144 * GIB)).unwrap(), 144 * GIB);
    // 60 GiB is now charged to usage and also consumes part of the explicit cap.
    fs.level_v2(MOUNT, 200, 90);
    assert_eq!(fs.budget(Some((144 - 60) * GIB)).unwrap(), 84 * GIB);
    assert_eq!(fs.budget(None).unwrap(), 110 * GIB - 200 * GIB / 32);
    assert_eq!(fs.budget(Some(0)).unwrap(), 0);
}
