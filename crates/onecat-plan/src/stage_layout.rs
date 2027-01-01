// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The one description of how a run is cut into pipeline stages: the
// tensor-parallel width of every stage, seen from one of its stages. Everything that needs a
// stage's width, its cards or its offset in the card list asks this type; nothing multiplies
// `tp * pp` on its own.

use std::fmt;
use std::ops::Range;

use anyhow::{Result, anyhow, bail};
use serde::{Deserialize, Serialize};

/// The tensor-parallel widths an all-reduce kernel exists for; the only place that says which
/// widths are valid.
pub const VALID_TP_WIDTHS: [usize; 4] = [1, 2, 4, 8];

/// Width of the single stage a config has until a layout says otherwise (TP4, one stage).
pub const DEFAULT_TP_WIDTH: usize = 4;

/// Tensor-parallel width of every pipeline stage, in stage order: `[1, 1, 1, 1, 1]` is PP5,
/// `[2]` is TP2, `[4, 4, 4, 4]` is TP4 PP4, `[1, 2, 2]` is a one-card stage followed by two
/// two-card stages. Stage `s` runs on the `widths[s]` cards that follow the cards of the stages
/// before it in the device list.
///
/// Every pipeline stage is its own process, so a layout also names the stage it is seen from
/// (`own_stage`, stage 0 until `at_stage` says otherwise). Both fields are private and every
/// constructor checks them, so `own_stage` is always one of the layout's stages and `own_width`
/// cannot fail.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "StageLayoutWire", into = "StageLayoutWire")]
pub struct StageLayout {
    widths: Vec<usize>,
    own_stage: usize,
}

/// The serialized form of a [`StageLayout`]; loading it runs the same checks as the constructors.
#[derive(Serialize, Deserialize)]
struct StageLayoutWire {
    widths: Vec<usize>,
    own_stage: usize,
}

impl Default for StageLayout {
    fn default() -> Self {
        Self {
            widths: vec![DEFAULT_TP_WIDTH],
            own_stage: 0,
        }
    }
}

impl StageLayout {
    /// Whether an all-reduce kernel exists for a stage of `width` cards.
    pub fn is_valid_width(width: usize) -> bool {
        VALID_TP_WIDTHS.contains(&width)
    }

    /// Fails for a width without an all-reduce kernel. For callers that hold one width and no
    /// layout (the packers, the GGUF reader).
    pub fn check_width(width: usize) -> Result<()> {
        if !Self::is_valid_width(width) {
            bail!(
                "tensor-parallel width {width} is not supported (valid widths: {})",
                join(&VALID_TP_WIDTHS)
            );
        }
        Ok(())
    }

    /// Fails for an empty list and for a width without an all-reduce kernel, naming the stage.
    pub fn new(widths: Vec<usize>) -> Result<Self> {
        if widths.is_empty() {
            bail!("a stage layout needs at least one pipeline stage");
        }
        for (stage, &width) in widths.iter().enumerate() {
            Self::check_width(width).map_err(|err| anyhow!("pipeline stage {stage}: {err}"))?;
        }
        Ok(Self {
            widths,
            own_stage: 0,
        })
    }

    /// The same layout seen from `stage`; an error for a stage outside the layout. The only way to
    /// pick an own stage other than 0.
    pub fn at_stage(self, stage: usize) -> Result<Self> {
        if stage >= self.widths.len() {
            return Err(self.outside(stage));
        }
        Ok(Self {
            own_stage: stage,
            ..self
        })
    }

    /// `pp` stages of `tp` cards each: the layout `--tp N --pp M` stands for. The only place that
    /// turns the two numbers into a layout.
    pub fn uniform(tp: usize, pp: usize) -> Result<Self> {
        if pp == 0 {
            bail!("pp_size must be >= 1 (got 0)");
        }
        Self::new(vec![tp; pp])
    }

    /// Parses the comma list of `--stage-tp`, e.g. `1,2,2`.
    pub fn parse(list: &str) -> Result<Self> {
        let widths = list
            .split(',')
            .map(|entry| {
                entry.trim().parse::<usize>().map_err(|_| {
                    anyhow!("stage widths must be a comma list of numbers, got '{list}'")
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Self::new(widths)
    }

    /// Number of pipeline stages.
    pub fn num_stages(&self) -> usize {
        self.widths.len()
    }

    /// Tensor-parallel width of every stage, in stage order.
    pub fn widths(&self) -> &[usize] {
        &self.widths
    }

    /// Tensor-parallel width of `stage`; an error for a stage outside the layout.
    pub fn width(&self, stage: usize) -> Result<usize> {
        self.widths
            .get(stage)
            .copied()
            .ok_or_else(|| self.outside(stage))
    }

    /// The stage this layout is seen from: the stage of the process that holds it.
    pub fn own_stage(&self) -> usize {
        self.own_stage
    }

    /// Tensor-parallel width of the own stage.
    pub fn own_width(&self) -> usize {
        self.widths[self.own_stage]
    }

    /// Number of cards of all stages together.
    pub fn world_size(&self) -> usize {
        self.widths.iter().sum()
    }

    /// The positions of `stage`'s cards in the card list of all stages.
    pub fn stage_range(&self, stage: usize) -> Result<Range<usize>> {
        let width = self.width(stage)?;
        let first: usize = self.widths.iter().take(stage).sum();
        Ok(first..first + width)
    }

    /// The cards of `stage` out of the cards of all stages; an error unless `all` lists exactly
    /// the cards of every stage.
    pub fn stage_cards<'a, T>(&self, all: &'a [T], stage: usize) -> Result<&'a [T]> {
        self.ensure_all_stages(all.len())?;
        Ok(&all[self.stage_range(stage)?])
    }

    /// The cards of every stage, in stage order, out of the cards of all stages.
    pub fn split_cards<'a, T>(&self, all: &'a [T]) -> Result<Vec<&'a [T]>> {
        (0..self.num_stages())
            .map(|stage| self.stage_cards(all, stage))
            .collect()
    }

    fn ensure_all_stages(&self, cards: usize) -> Result<()> {
        if cards != self.world_size() {
            bail!(
                "the stage layout {self} needs {} cards, got {cards}",
                self.world_size()
            );
        }
        Ok(())
    }

    fn outside(&self, stage: usize) -> anyhow::Error {
        anyhow!(
            "pipeline stage {stage} is outside the {} stages of the layout {self}",
            self.num_stages()
        )
    }

    /// The width every stage has, `None` when the stages differ.
    pub fn uniform_width(&self) -> Option<usize> {
        let first = *self.widths.first()?;
        self.widths.iter().all(|&w| w == first).then_some(first)
    }

    /// The widths as printed in plan summaries: `4` for four equal stages, `1,2,2` otherwise.
    pub fn describe_widths(&self) -> String {
        match self.uniform_width() {
            Some(width) => width.to_string(),
            None => join(&self.widths),
        }
    }
}

fn join(widths: &[usize]) -> String {
    let parts: Vec<String> = widths.iter().map(usize::to_string).collect();
    parts.join(",")
}

impl TryFrom<StageLayoutWire> for StageLayout {
    type Error = anyhow::Error;

    fn try_from(wire: StageLayoutWire) -> Result<Self> {
        Self::new(wire.widths)?.at_stage(wire.own_stage)
    }
}

impl From<StageLayout> for StageLayoutWire {
    fn from(layout: StageLayout) -> Self {
        Self {
            widths: layout.widths,
            own_stage: layout.own_stage,
        }
    }
}

impl fmt::Display for StageLayout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&join(&self.widths))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cards_follow_the_stage_widths_in_the_device_list() {
        let layout = StageLayout::parse("1,2,2").unwrap();
        let cards = [1, 3, 4, 0, 2];
        assert_eq!(layout.num_stages(), 3);
        assert_eq!(layout.world_size(), 5);
        assert_eq!(layout.stage_cards(&cards, 0).unwrap(), [1]);
        assert_eq!(layout.stage_cards(&cards, 1).unwrap(), [3, 4]);
        assert_eq!(layout.stage_cards(&cards, 2).unwrap(), [0, 2]);
        assert_eq!(layout.stage_range(2).unwrap(), 3..5);
        assert_eq!(
            layout.split_cards(&cards).unwrap(),
            [&[1][..], &[3, 4], &[0, 2]]
        );
    }

    #[test]
    fn a_stage_or_a_card_list_that_does_not_fit_the_layout_is_an_error_not_a_panic() {
        let layout = StageLayout::parse("1,2,2").unwrap();
        let err = layout.width(3).unwrap_err().to_string();
        assert!(
            err.contains("pipeline stage 3") && err.contains("3 stages") && err.contains("1,2,2"),
            "{err}"
        );
        assert!(layout.stage_range(7).is_err());
        assert_eq!(layout.width(2).unwrap(), 2);
        // Four cards for five slots, six for five: neither is split.
        for len in [4usize, 6] {
            let cards = vec![0; len];
            assert!(layout.stage_cards(&cards, 0).is_err(), "{len} cards");
            assert!(layout.split_cards(&cards).is_err(), "{len} cards");
        }
    }

    #[test]
    fn uniform_layouts_are_the_lists_of_tp_and_pp() {
        for (tp, pp) in [(1, 5), (2, 1), (4, 4), (1, 8)] {
            let layout = StageLayout::uniform(tp, pp).unwrap();
            assert_eq!(layout.widths(), vec![tp; pp]);
            assert_eq!(layout.world_size(), tp * pp);
            assert_eq!(layout.uniform_width(), Some(tp));
            assert_eq!(layout.describe_widths(), tp.to_string());
        }
        assert_eq!(StageLayout::parse("1,2,2").unwrap().uniform_width(), None);
        assert_eq!(
            StageLayout::parse("1,2,2").unwrap().describe_widths(),
            "1,2,2"
        );
        assert_eq!(
            StageLayout::parse(" 4 , 4 ").unwrap(),
            StageLayout::uniform(4, 2).unwrap()
        );
    }

    #[test]
    fn an_invalid_width_is_an_error_naming_the_stage() {
        let err = StageLayout::parse("1,3,2").unwrap_err().to_string();
        assert!(
            err.contains("pipeline stage 1") && err.contains("width 3"),
            "{err}"
        );
        assert!(err.contains("1,2,4,8"), "{err}");
        assert!(StageLayout::parse("1,0").is_err());
        assert!(StageLayout::parse("1,x").is_err());
        assert!(StageLayout::parse("").is_err());
        assert!(StageLayout::new(Vec::new()).is_err());
        assert!(StageLayout::uniform(3, 2).is_err());
        assert!(StageLayout::uniform(2, 0).is_err());
        for width in VALID_TP_WIDTHS {
            assert!(StageLayout::is_valid_width(width));
        }
        assert!(!StageLayout::is_valid_width(6));
    }

    #[test]
    fn the_layout_serializes_with_its_own_stage_and_validates_on_load() {
        let layout = StageLayout::parse("1,2,2").unwrap().at_stage(2).unwrap();
        let json = serde_json::to_string(&layout).unwrap();
        assert_eq!(json, r#"{"widths":[1,2,2],"own_stage":2}"#);
        assert_eq!(serde_json::from_str::<StageLayout>(&json).unwrap(), layout);
        assert!(serde_json::from_str::<StageLayout>(r#"{"widths":[1,3],"own_stage":0}"#).is_err());
        assert!(serde_json::from_str::<StageLayout>(r#"{"widths":[1,2],"own_stage":2}"#).is_err());
        assert_eq!(layout.to_string(), "1,2,2");
    }

    #[test]
    fn the_own_stage_is_always_a_stage_of_the_layout() {
        let layout = StageLayout::parse("1,2,2").unwrap();
        assert_eq!((layout.own_stage(), layout.own_width()), (0, 1));
        let last = layout.clone().at_stage(2).unwrap();
        assert_eq!((last.own_stage(), last.own_width()), (2, 2));
        assert_eq!(last.widths(), layout.widths());
        let err = layout.at_stage(3).unwrap_err().to_string();
        assert!(
            err.contains("pipeline stage 3") && err.contains("3 stages"),
            "{err}"
        );
    }
}
