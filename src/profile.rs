//! Real expert co-activation profiling.
//!
//! During decode the router selects a small top-k set of experts per layer.
//! Experts that are selected together on the same token are likely to be
//! useful together, so a cache layout that keeps co-activated experts adjacent
//! can turn many random SSD reads into fewer sequential ones. This module
//! records those observations from the live router callbacks and reports a
//! greedy co-activation ordering score.

use std::collections::{BTreeSet, HashMap, HashSet};

#[derive(Debug, Default)]
pub struct CoActivationProfiler {
    /// (layer, min_expert, max_expert) -> number of tokens where both fired.
    pair_counts: HashMap<(u32, u32, u32), u32>,
    /// (layer, expert) -> number of tokens where the expert fired.
    expert_counts: HashMap<(u32, u32), u32>,
    /// Total number of experts known for the model (0 = infer from observations).
    total_experts: u32,
    max_expert: Option<u32>,
    tokens: u64,
}

impl CoActivationProfiler {
    pub fn new() -> Self {
        Self::default()
    }

    /// Provide the model's true expert count so the summary can compare active
    /// experts against the full expert population instead of inferring it.
    pub fn set_total_experts(&mut self, total_experts: u32) {
        self.total_experts = total_experts;
    }

    pub fn token_count(&self) -> u64 {
        self.tokens
    }

    pub fn pair_count(&self, layer: u32, a: u32, b: u32) -> u32 {
        let (lo, hi) = ordered_pair(a, b);
        self.pair_counts
            .get(&(layer, lo, hi))
            .copied()
            .unwrap_or(0)
    }

    pub fn expert_activation_count(&self, layer: u32, expert: u32) -> u32 {
        self.expert_counts
            .get(&(layer, expert))
            .copied()
            .unwrap_or(0)
    }

    /// Record the experts that fired for one token in `layer`.
    ///
    /// Negative ids and duplicates are ignored. Every unordered pair of
    /// distinct experts is counted once for this token.
    pub fn record(&mut self, layer: u32, experts: &[i32]) {
        self.tokens = self.tokens.saturating_add(1);

        let mut ids: Vec<u32> = experts
            .iter()
            .filter(|&&expert| expert >= 0)
            .map(|&expert| expert as u32)
            .collect();
        ids.sort_unstable();
        ids.dedup();

        for &expert in &ids {
            self.max_expert = Some(self.max_expert.map_or(expert, |m| m.max(expert)));
            let count = self.expert_counts.entry((layer, expert)).or_insert(0);
            *count = count.saturating_add(1);
        }

        for i in 0..ids.len() {
            for j in (i + 1)..ids.len() {
                let count = self
                    .pair_counts
                    .entry((layer, ids[i], ids[j]))
                    .or_insert(0);
                *count = count.saturating_add(1);
            }
        }
    }

    /// Greedy nearest-neighbour ordering of the experts observed in `layer`.
    ///
    /// The chain starts at the most frequently activated expert and repeatedly
    /// appends the unvisited expert with the strongest co-activation weight to
    /// the current tail, breaking ties by expert id.
    pub fn greedy_ordering(&self, layer: u32) -> Vec<u32> {
        let mut nodes: Vec<u32> = self
            .expert_counts
            .keys()
            .filter(|(l, _)| *l == layer)
            .map(|(_, expert)| *expert)
            .collect();
        nodes.sort_unstable();
        nodes.dedup();
        if nodes.is_empty() {
            return Vec::new();
        }

        let mut by_frequency = nodes.clone();
        by_frequency.sort_by(|a, b| {
            self.expert_activation_count(layer, *b)
                .cmp(&self.expert_activation_count(layer, *a))
                .then_with(|| a.cmp(b))
        });
        let start = by_frequency[0];

        let mut remaining: HashSet<u32> = nodes.iter().copied().collect();
        remaining.remove(&start);

        let mut order = Vec::with_capacity(nodes.len());
        order.push(start);
        while !remaining.is_empty() {
            let last = *order.last().expect("order is never empty");
            let next = remaining
                .iter()
                .copied()
                .max_by(|a, b| {
                    self.pair_weight(layer, last, *a)
                        .cmp(&self.pair_weight(layer, last, *b))
                        // `max_by` picks the greater element; invert the id
                        // comparison so the smallest id wins ties.
                        .then_with(|| b.cmp(a))
                })
                .expect("remaining is non-empty");
            remaining.remove(&next);
            order.push(next);
        }
        order
    }

    /// Sum of co-activation counts for consecutive experts in `order`.
    pub fn adjacency_events(&self, layer: u32, order: &[u32]) -> u64 {
        order
            .windows(2)
            .map(|pair| self.pair_weight(layer, pair[0], pair[1]) as u64)
            .sum()
    }

    /// Human-readable summary of the observed co-activation structure.
    pub fn summary(&self, top_n: usize) -> String {
        let layers: BTreeSet<u32> = self.expert_counts.keys().map(|(layer, _)| *layer).collect();
        let active_slots = self.expert_counts.len();
        let distinct_ids: HashSet<u32> = self.expert_counts.keys().map(|(_, expert)| *expert).collect();
        let total_experts = self.effective_total_experts();
        let total_slots = total_experts as usize * layers.len();
        let slot_pct = if total_slots > 0 {
            active_slots as f64 * 100.0 / total_slots as f64
        } else {
            0.0
        };
        let id_pct = if total_experts > 0 {
            distinct_ids.len() as f64 * 100.0 / total_experts as f64
        } else {
            0.0
        };

        let mut out = String::new();
        out.push_str("expert co-activation profile:\n");
        out.push_str(&format!("  tokens observed: {}\n", self.token_count()));
        out.push_str(&format!(
            "  unique active experts: {} / {} ids ({:.1}%), {} / {} layer-expert slots ({:.1}%) across {} layers\n",
            distinct_ids.len(),
            total_experts,
            id_pct,
            active_slots,
            total_slots,
            slot_pct,
            layers.len()
        ));

        let mut pairs: Vec<((u32, u32, u32), u32)> = self
            .pair_counts
            .iter()
            .map(|(key, count)| (*key, *count))
            .collect();
        pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        out.push_str(&format!("  top {} co-activated expert pairs:\n", top_n));
        if pairs.is_empty() {
            out.push_str("    (none)\n");
        }
        for ((layer, a, b), count) in pairs.iter().take(top_n) {
            out.push_str(&format!(
                "    layer {:>3}: experts {:>3} & {:>3} -> {} co-activations\n",
                layer, a, b, count
            ));
        }

        let total_pair_events: u64 = self.pair_counts.values().map(|&v| v as u64).sum();
        let mut greedy_adjacent = 0u64;
        let mut natural_adjacent = 0u64;
        for &layer in &layers {
            let greedy = self.greedy_ordering(layer);
            greedy_adjacent += self.adjacency_events(layer, &greedy);

            let mut natural: Vec<u32> = self
                .expert_counts
                .keys()
                .filter(|(l, _)| *l == layer)
                .map(|(_, expert)| *expert)
                .collect();
            natural.sort_unstable();
            natural_adjacent += self.adjacency_events(layer, &natural);
        }
        let greedy_pct = if total_pair_events > 0 {
            greedy_adjacent as f64 * 100.0 / total_pair_events as f64
        } else {
            0.0
        };
        let improvement = if natural_adjacent > 0 {
            (greedy_adjacent as f64 / natural_adjacent as f64 - 1.0) * 100.0
        } else {
            0.0
        };
        out.push_str(&format!(
            "  greedy cluster adjacency: {} / {} co-activations adjacent ({:.1}%), natural order: {} ({:+.1}%)\n",
            greedy_adjacent, total_pair_events, greedy_pct, natural_adjacent, improvement
        ));
        out
    }

    fn effective_total_experts(&self) -> u32 {
        if self.total_experts > 0 {
            self.total_experts
        } else {
            self.max_expert.map_or(0, |expert| expert.saturating_add(1))
        }
    }

    fn pair_weight(&self, layer: u32, a: u32, b: u32) -> u32 {
        self.pair_count(layer, a, b)
    }
}

fn ordered_pair(a: u32, b: u32) -> (u32, u32) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_counts_pairs_and_activations() {
        let mut profiler = CoActivationProfiler::new();
        profiler.record(3, &[2, 5, 9]);
        profiler.record(3, &[9, 2, 2]); // duplicates must not self-pair
        profiler.record(4, &[-1, 1]); // negative ids are ignored

        assert_eq!(profiler.token_count(), 3);
        assert_eq!(profiler.pair_count(3, 2, 5), 1);
        assert_eq!(profiler.pair_count(3, 2, 9), 2);
        assert_eq!(profiler.pair_count(3, 5, 9), 1);
        assert_eq!(profiler.pair_count(4, 1, 1), 0);

        assert_eq!(profiler.expert_activation_count(3, 2), 2);
        assert_eq!(profiler.expert_activation_count(3, 5), 1);
        assert_eq!(profiler.expert_activation_count(3, 9), 2);
        assert_eq!(profiler.expert_activation_count(4, 1), 1);
    }

    #[test]
    fn greedy_clustering_improves_adjacency() {
        let mut profiler = CoActivationProfiler::new();
        profiler.set_total_experts(10);
        for _ in 0..10 {
            profiler.record(0, &[0, 4]);
        }
        for _ in 0..8 {
            profiler.record(0, &[1, 5]);
        }
        for _ in 0..6 {
            profiler.record(0, &[2, 3]);
        }

        let greedy = profiler.greedy_ordering(0);
        assert_eq!(greedy, vec![0, 4, 1, 5, 2, 3]);

        let natural = vec![0u32, 1, 2, 3, 4, 5];
        let greedy_adjacent = profiler.adjacency_events(0, &greedy);
        let natural_adjacent = profiler.adjacency_events(0, &natural);
        assert_eq!(greedy_adjacent, 24);
        assert_eq!(natural_adjacent, 6);
        assert!(
            greedy_adjacent > natural_adjacent,
            "greedy ordering must improve adjacency"
        );

        let summary = profiler.summary(5);
        assert!(summary.contains("greedy cluster adjacency"));
        assert!(summary.contains("experts   0 &   4"));
    }
}
