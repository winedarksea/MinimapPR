use super::*;

/// The stable descending sort the selection replaced.
fn sorted_top_indices(scores: &[f32], count: usize) -> Vec<usize> {
    let mut ranked: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
    ranked.sort_by(|(_, left), (_, right)| right.partial_cmp(left).unwrap_or(Ordering::Equal));
    ranked.truncate(count.min(ranked.len()));
    ranked.into_iter().map(|(index, _)| index).collect()
}

fn lcg_scores(len: usize, seed: u32, levels: u32) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) % levels) as f32 * 0.25
        })
        .collect()
}

#[test]
fn top_scoring_indices_matches_stable_sort_including_ties() {
    for (len, levels) in [(0, 4), (1, 4), (5, 2), (8, 3), (9, 3), (100, 3), (1000, 50), (60_000, 7)] {
        for seed in 0..5 {
            let scores = lcg_scores(len, seed, levels);
            for count in [0, 1, 8, 20] {
                assert_eq!(
                    top_scoring_indices(&scores, count),
                    sorted_top_indices(&scores, count),
                    "len {len} levels {levels} seed {seed} count {count}"
                );
            }
        }
    }
}

#[test]
fn top_scoring_indices_keeps_the_sort_order_when_a_score_is_nan() {
    let scores = [0.5, f32::NAN, 0.75, 0.5, 0.1];
    assert_eq!(top_scoring_indices(&scores, 3), sorted_top_indices(&scores, 3));
}

#[test]
fn median_score_matches_sorted_median() {
    for (len, levels) in [(1, 4), (2, 4), (7, 2), (8, 3), (1001, 50), (60_000, 9)] {
        for seed in 0..5 {
            let scores = lcg_scores(len, seed, levels);
            assert_eq!(median_score(&scores).to_bits(), super::super::median(&scores).to_bits());
        }
    }
    assert_eq!(median_score(&[]), 0.0);
    assert!(median_score(&[1.0, f32::NAN, 2.0]).to_bits() == super::super::median(&[1.0, f32::NAN, 2.0]).to_bits());
}
