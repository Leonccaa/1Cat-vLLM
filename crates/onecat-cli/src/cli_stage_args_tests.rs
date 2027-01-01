// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! `--tp N --pp M` and `--stage-tp`, the two notations of the pipeline's shape.

use clap::Parser;
use onecat_plan::StageLayout;

use super::{Cli, Commands, StageArgs};

/// The stage flags of `onecat <command> --model m --out o <flags>` (`--out` only for `pack`).
fn stage_args_of(command: &str, flags: &[&str]) -> Result<StageArgs, clap::Error> {
    let out: &[&str] = if command == "pack" {
        &["--out", "o"]
    } else {
        &[]
    };
    let args = ["onecat", command, "--model", "m"]
        .into_iter()
        .chain(out.iter().copied())
        .chain(flags.iter().copied());
    match Cli::try_parse_from(args)?.command {
        Commands::Plan { stage, .. }
        | Commands::Pack { stage, .. }
        | Commands::Bench { stage, .. }
        | Commands::Serve { stage, .. } => Ok(stage),
        other => panic!("no stage flags on {other:?}"),
    }
}

const STAGE_COMMANDS: [&str; 4] = ["plan", "pack", "bench", "serve"];

#[test]
fn stage_tp_names_the_width_of_every_stage() {
    for command in STAGE_COMMANDS {
        let stage = stage_args_of(command, &["--stage-tp", "1,2,2"]).unwrap();
        let layout = stage
            .layout_with_tp(|_| unreachable!("--stage-tp needs no auto width"))
            .unwrap();
        assert_eq!(layout.widths(), [1, 2, 2], "{command}");
        assert!(!stage.is_single_stage(), "{command}");
    }
}

#[test]
fn tp_and_pp_stay_the_notation_for_equal_stages() {
    for command in STAGE_COMMANDS {
        let stage = stage_args_of(command, &["--tp", "1", "--pp", "5"]).unwrap();
        assert_eq!(
            stage.layout_with_tp(|tp| tp.unwrap()).unwrap(),
            StageLayout::uniform(1, 5).unwrap(),
            "{command}"
        );
    }
    // Without --tp the caller's auto-detection (or the pack default) decides the width.
    let auto = stage_args_of("plan", &["--pp", "2"]).unwrap();
    assert_eq!(
        auto.layout_with_tp(|tp| {
            assert_eq!(tp, None);
            4
        })
        .unwrap(),
        StageLayout::uniform(4, 2).unwrap()
    );
    assert!(stage_args_of("serve", &[]).unwrap().is_single_stage());
    assert!(
        stage_args_of("serve", &["--stage-tp", "4"])
            .unwrap()
            .is_single_stage()
    );
}

#[test]
fn stage_tp_together_with_tp_or_pp_is_an_error() {
    for command in STAGE_COMMANDS {
        assert!(stage_args_of(command, &["--stage-tp", "1,2,2", "--tp", "2"]).is_err());
        assert!(stage_args_of(command, &["--stage-tp", "1,2,2", "--pp", "3"]).is_err());
    }
}

#[test]
fn a_stage_width_without_an_allreduce_kernel_is_rejected_while_parsing() {
    let err = stage_args_of("plan", &["--stage-tp", "1,3,2"])
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("pipeline stage 1") && err.contains("width 3"),
        "{err}"
    );
    assert!(stage_args_of("plan", &["--stage-tp", "1,x"]).is_err());
    // Equal stages of an unsupported width are rejected when the layout is built.
    let three = stage_args_of("serve", &["--tp", "3"]).unwrap();
    assert!(three.layout_with_tp(|tp| tp.unwrap()).is_err());
}

#[test]
fn plan_takes_the_stage_whose_plan_it_prints() {
    let args = [
        "onecat",
        "plan",
        "--model",
        "m",
        "--stage-tp",
        "1,2,2",
        "--pp-stage",
        "1",
    ];
    let Commands::Plan {
        stage, pp_stage, ..
    } = Cli::try_parse_from(args).unwrap().command
    else {
        panic!("not a plan command");
    };
    let layout = stage
        .layout_with_tp(|_| unreachable!("--stage-tp needs no auto width"))
        .unwrap()
        .at_stage(pp_stage.expect("--pp-stage was given"))
        .unwrap();
    assert_eq!((layout.own_stage(), layout.own_width()), (1, 2));
}
