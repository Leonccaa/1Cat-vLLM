// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! `--tp N --pp M` and `--stage-tp`, the two notations of the pipeline's shape.

use clap::Parser;
use onecat_plan::StageLayout;

use super::{Cli, Commands, StageArgs};

/// The card that selects the backend library is the first card of the process's own pipeline
/// stage. `--devices 1,3,4,0,2` is the development host: stages 0 to 2 on V100, 3 and 4 on Turing.
#[test]
fn the_backend_card_is_the_first_card_of_the_own_stage() {
    let card = |args: &[&str]| {
        Cli::try_parse_from(["onecat"].into_iter().chain(args.iter().copied()))
            .unwrap()
            .command
            .backend_card()
    };
    let pipeline = ["--model", "/m", "--tp", "1", "--pp", "5", "--devices"];
    for command in ["serve", "bench"] {
        for (pp_stage, expected) in [("0", 1), ("1", 3), ("2", 4), ("3", 0), ("4", 2)] {
            let mut args = vec![command];
            args.extend(pipeline);
            args.extend(["1,3,4,0,2", "--pp-stage", pp_stage]);
            assert_eq!(card(&args).unwrap(), Some(expected), "{command} {pp_stage}");
        }
        // Two cards per stage: the stage's first one.
        let tp2 = [command, "--model", "/m", "--tp", "2", "--pp", "2"];
        let mut args = tp2.to_vec();
        args.extend(["--devices", "4,5,0,1", "--pp-stage", "1"]);
        assert_eq!(card(&args).unwrap(), Some(0));
        // A process that lists only its own stage's cards, and one without pipeline stages.
        let mut args = vec![command];
        args.extend(pipeline);
        args.extend(["2", "--pp-stage", "4"]);
        assert_eq!(card(&args).unwrap(), Some(2));
        let single = [command, "--model", "/m", "--devices", "3,4"];
        assert_eq!(card(&single).unwrap(), Some(3));
        // Without a card list the loader keeps its default, the first visible card.
        assert_eq!(card(&[command, "--model", "/m"]).unwrap(), None);
    }
    // `plan` plans the stage `--pp-stage` names, stage 0 without it; the commands without a card
    // list name no card.
    let mut args = vec!["plan"];
    args.extend(pipeline);
    args.push("1,3,4,0,2");
    assert_eq!(card(&args).unwrap(), Some(1));
    args.extend(["--pp-stage", "3"]);
    assert_eq!(card(&args).unwrap(), Some(0));
    assert_eq!(card(&["doctor"]).unwrap(), None);
}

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
