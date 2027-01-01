// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The drafts of a round as trees: which rows of its sequence each verify row follows from, and which
//! way through its tree a text took (pure safe Rust).

/// Trees of a round's drafts, `rows` verify rows a sequence. Row 0 of a sequence is its last accepted
/// token, row `n` its draft `n - 1`, and a row stands behind the one that it follows from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftTrees {
    rows: usize,
    /// `[sequence][rows]`: the rows of its sequence that each row follows from, itself among them, bit
    /// by bit.
    ways: Vec<u32>,
}

impl DraftTrees {
    pub fn new(rows: usize, ways: Vec<u32>) -> Self {
        debug_assert!(rows > 0 && ways.len().is_multiple_of(rows));
        Self { rows, ways }
    }

    /// How many tokens behind the last accepted one a `row` of the round stands.
    pub fn place(&self, row: usize) -> usize {
        self.ways[row].count_ones() as usize - 1
    }

    /// The rows of `sequence`, by their number in it, that its text took: from the last accepted token
    /// on, always the one whose draft is what the target `said(n, row)` to the one before, the n-th.
    fn way(
        &self,
        sequence: usize,
        drafts: &[i32],
        said: impl Fn(usize, usize) -> i32,
    ) -> Vec<usize> {
        let of = &self.ways[sequence * self.rows..][..self.rows];
        let (mut way, mut last) = (vec![0], 0);
        for (row, &from) in of.iter().enumerate().skip(1) {
            // A way's rows stand in their order, so one look at each is enough.
            let before = (from & !(1 << row)).ilog2() as usize;
            let draft = drafts[sequence * (self.rows - 1) + row - 1];
            if before == last && draft == said(way.len() - 1, last) {
                way.push(row);
                last = row;
            }
        }
        way
    }

    fn sequences(&self) -> usize {
        self.ways.len() / self.rows
    }

    /// From what the target `said` to every row: how many tokens each sequence goes on by, and these
    /// tokens, `[sequence][rows]` with 0 behind the last one.
    pub fn follow(&self, drafts: &[i32], said: &[i32]) -> (Vec<i32>, Vec<i32>) {
        let mut counts = Vec::with_capacity(self.sequences());
        let mut words = vec![0; self.ways.len()];
        for (s, words) in words.chunks_exact_mut(self.rows).enumerate() {
            let said = &said[s * self.rows..][..self.rows];
            let way = self.way(s, drafts, |_, row| said[row]);
            for (to, &row) in words.iter_mut().zip(&way) {
                *to = said[row];
            }
            counts.push(way.len() as i32);
        }
        (counts, words)
    }

    /// [`crate::MtpSyncInput::kept_rows`] for the `words` that [`Self::follow`] gave: nothing if every
    /// way taken is its tree's first rows.
    pub fn kept_rows(&self, drafts: &[i32], words: &[i32]) -> Vec<i32> {
        let mut kept = vec![-1; self.ways.len()];
        let mut aside = false;
        for (s, kept) in kept.chunks_exact_mut(self.rows).enumerate() {
            let way = self.way(s, drafts, |n, _| words[s * self.rows + n]);
            for (n, &row) in way.iter().enumerate() {
                kept[n] = row as i32;
                aside |= n != row;
            }
        }
        if aside { kept } else { Vec::new() }
    }
}

#[cfg(test)]
mod tests {
    use super::DraftTrees;

    /// First sequence: 2 behind 1, 3 behind 0. Second: a chain of two and a side way behind its first.
    fn trees() -> DraftTrees {
        DraftTrees::new(4, vec![1, 0b11, 0b111, 0b1001, 1, 0b11, 0b111, 0b1011])
    }
    const DRAFTS: [i32; 6] = [10, 11, 20, 30, 31, 32];

    #[test]
    fn a_tree_is_followed_along_what_the_target_says() {
        // A side way, and a chain up to its end.
        let (counts, words) = trees().follow(&DRAFTS, &[20, 11, 0, 77, 30, 31, 33, 0]);
        assert_eq!(counts, [2, 3]);
        assert_eq!(words, [20, 77, 0, 0, 30, 31, 33, 0]);
        assert_eq!(
            trees().kept_rows(&DRAFTS, &words),
            [0, 3, -1, -1, 0, 1, 2, -1]
        );
        // A side way behind a draft, and none of them.
        let (counts, words) = trees().follow(&DRAFTS, &[9, 0, 0, 0, 30, 32, 0, 8]);
        assert_eq!((counts, &words[4..]), (vec![1, 3], &[30, 32, 8, 0][..]));
        assert_eq!(trees().kept_rows(&DRAFTS, &words)[4..], [0, 1, 3, -1]);
    }

    #[test]
    fn nothing_moves_if_the_chains_were_taken() {
        let (counts, words) = trees().follow(&DRAFTS, &[10, 99, 0, 77, 98, 31, 33, 0]);
        assert_eq!(counts, [2, 1]);
        assert!(trees().kept_rows(&DRAFTS, &words).is_empty());
        assert_eq!(
            [0, 1, 2, 3, 7].map(|row| trees().place(row)),
            [0, 1, 2, 1, 2]
        );
    }
}
