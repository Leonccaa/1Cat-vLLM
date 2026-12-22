// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use anyhow::Result;

// A long-context graph can replay short sequences, even in bucket 1. Submit both
// writers and let the device seq_lens, not the capture bound, select the writer.
pub(super) fn run_gated_decode(
    budget: i32,
    dense: impl FnOnce(i32) -> Result<()>,
    sparse: impl FnOnce(i32) -> Result<()>,
) -> Result<()> {
    dense(budget)?;
    sparse(budget)
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    #[test]
    fn gated_decode_c1_long_graph_has_one_writer_on_each_side_of_budget() -> Result<()> {
        use std::cell::RefCell;

        // Record one bucket-1 FP16 QSA launch schedule, then simulate replaying it
        // with different verify lengths. The simulated guards match the CUDA ABI.
        let budget = 2048;
        let launch_order = RefCell::new(Vec::new());
        run_gated_decode(
            budget,
            |max_dense_len| {
                launch_order.borrow_mut().push(("dense", max_dense_len));
                Ok(())
            },
            |min_sparse_len| {
                launch_order.borrow_mut().push(("sparse", min_sparse_len));
                Ok(())
            },
        )?;
        let launches = launch_order.into_inner();
        assert_eq!(launches, [("dense", budget), ("sparse", budget)]);
        for (base, writer) in [(1016, "dense"), (2040, "dense"), (2041, "sparse")] {
            let live_len = base + 8; // DFlash2 K=7: anchor plus seven draft tokens.
            let writers: Vec<_> = launches
                .iter()
                .filter(|&&(path, limit)| {
                    if path == "dense" {
                        limit == 0 || live_len <= limit
                    } else {
                        limit == 0 || live_len > limit
                    }
                })
                .map(|&(path, _)| path)
                .collect();
            assert_eq!(writers, [writer], "live length {live_len}");
        }
        Ok(())
    }

    #[test]
    fn gated_decode_stops_on_dense_launch_error() {
        let sparse_launched = Cell::new(false);
        let result = run_gated_decode(
            2048,
            |_| anyhow::bail!("dense launch failed"),
            |_| {
                sparse_launched.set(true);
                Ok(())
            },
        );
        assert!(result.is_err());
        assert!(!sparse_launched.get());
    }
}
