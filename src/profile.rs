//! Real expert co-activation profiling.
//!
//! During decode the router selects a small top-k set of experts per layer.
//! Experts that are selected together on the same token are likely to be
//! useful together, so a cache layout that keeps co-activated experts adjacent
//! can turn many random SSD reads into fewer sequential ones. This module
//! records those observations from the live router callbacks and reports a
//! greedy co-activation ordering score.

use anyhow::{bail, Context, Result};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Upper bound on replay traces kept in memory / on disk.
///
/// A decode run can produce millions of traces; keeping the first few
/// thousand real router decisions is enough to replay a representative
/// access sequence in `bench-oxf` while keeping the profile compact.
pub const MAX_TRACES: usize = 8192;

#[derive(Debug, Default)]
pub struct CoActivationProfiler {
    /// (layer, min_expert, max_expert) -> number of tokens where both fired.
    pair_counts: HashMap<(u32, u32, u32), u32>,
    /// (layer, expert) -> number of tokens where the expert fired.
    expert_counts: HashMap<(u32, u32), u32>,
    /// (layer, expert) -> accumulated normalized router probability mass.
    expert_router_mass: HashMap<(u32, u32), f64>,
    /// Total number of experts known for the model (0 = infer from observations).
    total_experts: u32,
    max_expert: Option<u32>,
    tokens: u64,
    /// Real observed top-k selections, in router order, one per routed layer
    /// per decode token. Bounded by [`MAX_TRACES`].
    observed_traces: Vec<(u32, Vec<u32>)>,
}

/// Persisted co-activation profile: per-layer packing permutations plus the
/// real observed routing traces used to replay an identical access sequence.
#[derive(Debug, Clone, PartialEq)]
pub struct SavedProfile {
    pub first_layer: u32,
    pub total_layers: u32,
    pub expert_count: u32,
    pub perms: HashMap<u32, Vec<u32>>,
    pub traces: Vec<(u32, Vec<u32>)>,
    pub version: u32,
    pub expert_stats: HashMap<(u32, u32), (u32, f64)>,
}

impl SavedProfile {
    /// Select the hottest experts in `layer` until their cumulative router
    /// mass reaches `target_mass_frac` of the layer's total router mass.
    ///
    /// For v1 profiles (or layers without any positive router mass), falls
    /// back to taking `ceil(target_mass_frac * expert_count)` experts from the
    /// layer's saved packing permutation.
    #[allow(dead_code)]
    pub fn hot_experts_by_mass(&self, layer: u32, target_mass_frac: f64) -> Vec<u32> {
        let target = if target_mass_frac.is_nan() {
            0.0
        } else {
            target_mass_frac.clamp(0.0, 1.0)
        };
        if target <= 0.0 {
            return Vec::new();
        }

        let mut entries: Vec<(u32, u32, f64)> = self
            .expert_stats
            .iter()
            .filter(|((l, _), _)| *l == layer)
            .map(|((_, expert), (count, mass))| (*expert, *count, *mass))
            .collect();
        let total_layer_mass: f64 = entries
            .iter()
            .map(|(_, _, mass)| mass.max(0.0))
            .sum();

        if total_layer_mass <= 0.0 || !total_layer_mass.is_finite() {
            let mut out = Vec::new();
            if let Some(perm) = self.perms.get(&layer) {
                let count = (target * self.expert_count as f64).ceil() as usize;
                out.extend(perm.iter().copied().take(count));
            }
            return out;
        }

        entries.sort_by(|a, b| {
            b.2.partial_cmp(&a.2)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.0.cmp(&b.0))
        });

        let threshold = target * total_layer_mass;
        let mut out = Vec::new();
        let mut cumulative = 0.0f64;
        for (expert, _count, mass) in entries {
            out.push(expert);
            cumulative += mass.max(0.0);
            if cumulative >= threshold {
                break;
            }
        }
        out
    }
}

impl CoActivationProfiler {
    pub fn new() -> Self {
        Self::default()
    }

    /// Build a profiler from per-layer activation counts as stored in the live
    /// `.oxf` frequency table (`num_layers * expert_count` entries, row-major by
    /// layer relative to `first_layer`).
    ///
    /// Pair counts are unknown, so greedy ordering starts at the hottest expert
    /// in each layer and fills the rest by ascending expert id. Synthetic
    /// single-expert traces preserve the relative activation frequencies so
    /// `prewarm_from_profile` still ranks the hottest experts first.
    pub fn from_activation_counts(
        first_layer: u32,
        num_layers: u32,
        expert_count: u32,
        counts: &[u16],
    ) -> Self {
        let mut profiler = Self::new();
        profiler.set_total_experts(expert_count);
        if num_layers == 0 || expert_count == 0 {
            return profiler;
        }
        let per_layer = expert_count as usize;
        let mut max_expert: Option<u32> = None;
        let mut entries: Vec<(u32, u32, u32)> = Vec::new();
        for rel_layer in 0..num_layers as usize {
            let start = rel_layer * per_layer;
            let Some(row) = counts.get(start..start + per_layer) else {
                break;
            };
            let layer = first_layer.saturating_add(rel_layer as u32);
            for (expert, &count) in row.iter().enumerate() {
                if count == 0 {
                    continue;
                }
                let expert = expert as u32;
                profiler
                    .expert_counts
                    .insert((layer, expert), count as u32);
                max_expert = Some(max_expert.map_or(expert, |m| m.max(expert)));
                entries.push((layer, expert, count as u32));
            }
        }
        profiler.max_expert = max_expert;

        entries.sort_by(|a, b| {
            b.2.cmp(&a.2)
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });
        let total_weight: u64 = entries.iter().map(|&(_, _, count)| count as u64).sum();
        if total_weight > 0 {
            let budget = MAX_TRACES as u64;
            let mut emitted = 0u64;
            for (layer, expert, count) in entries {
                if emitted >= budget {
                    break;
                }
                let weight = if total_weight <= budget {
                    count as u64
                } else {
                    (count as u64 * budget / total_weight).max(1)
                };
                let weight = weight.min(budget - emitted);
                for _ in 0..weight {
                    profiler.observed_traces.push((layer, vec![expert]));
                }
                emitted += weight;
            }
        }
        profiler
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

        if !ids.is_empty() && self.observed_traces.len() < MAX_TRACES {
            self.observed_traces.push((layer, ids));
        }
    }

    /// Record a token's selected experts together with their router weights.
    ///
    /// Activation counts and co-activations are recorded exactly as in
    /// [`Self::record`]. The non-negative router weights for valid expert ids
    /// are normalized by their positive sum and accumulated into per-expert
    /// router mass.
    pub fn record_weighted(&mut self, layer: u32, experts: &[i32], weights: &[f32]) {
        self.record(layer, experts);
        let mut sum = 0.0f64;
        for (&expert, &weight) in experts.iter().zip(weights.iter()) {
            if expert >= 0 && weight.is_finite() && weight > 0.0 {
                sum += weight as f64;
            }
        }
        if sum <= 0.0 {
            return;
        }
        for (&expert, &weight) in experts.iter().zip(weights.iter()) {
            if expert >= 0 && weight.is_finite() && weight > 0.0 {
                let mass = self
                    .expert_router_mass
                    .entry((layer, expert as u32))
                    .or_insert(0.0);
                *mass += weight as f64 / sum;
            }
        }
    }

    pub fn expert_router_mass(&self, layer: u32, expert: u32) -> f64 {
        self.expert_router_mass
            .get(&(layer, expert))
            .copied()
            .unwrap_or(0.0)
    }

    /// Observed top-k selections in router order: `(layer, sorted expert ids)`.
    pub fn observed_traces(&self) -> &[(u32, Vec<u32>)] {
        &self.observed_traces
    }

    /// Full packing permutation for every layer in `first_layer..total_layers`.
    ///
    /// Observed experts are placed first in greedy co-activation order; any
    /// unobserved expert ids follow in ascending id order so that every layer
    /// yields a complete permutation of `0..expert_count`. Layers with no
    /// observations fall back to the identity ordering.
    pub fn compute_layer_permutations(
        &self,
        first_layer: u32,
        total_layers: u32,
        expert_count: u32,
    ) -> Vec<Vec<u32>> {
        if expert_count == 0 || first_layer >= total_layers {
            return Vec::new();
        }
        let count = expert_count as usize;
        (first_layer..total_layers)
            .map(|layer| {
                let mut seen = vec![false; count];
                let mut perm = Vec::with_capacity(count);
                for expert in self.greedy_ordering(layer) {
                    let idx = expert as usize;
                    if idx < count && !seen[idx] {
                        seen[idx] = true;
                        perm.push(expert);
                    }
                }
                for expert in 0..expert_count {
                    if !seen[expert as usize] {
                        perm.push(expert);
                    }
                }
                perm
            })
            .collect()
    }

    /// Save the profile as a clean, human-readable text file.
    ///
    /// The file contains a small key/value header, one `L:<layer> ...` line per
    /// layer with the complete packing permutation, one `S:<layer> ...` line
    /// per layer with per-expert counts and router mass, one `T:<layer> ...`
    /// line per observed routing trace, and informational `P:` lines for the
    /// top co-activated pairs (ignored on load).
    pub fn save_profile(
        &self,
        path: &Path,
        first_layer: u32,
        total_layers: u32,
        expert_count: u32,
    ) -> Result<()> {
        if expert_count == 0 {
            bail!("cannot save profile: expert_count must be greater than zero");
        }
        if first_layer > total_layers {
            bail!(
                "cannot save profile: first_layer {first_layer} exceeds total_layers {total_layers}"
            );
        }

        let file = File::create(path)
            .with_context(|| format!("failed to create profile file {}", path.display()))?;
        let mut out = BufWriter::new(file);
        let write_ctx = || format!("failed to write profile file {}", path.display());

        writeln!(out, "# oxide-flash profile v2").with_context(write_ctx)?;
        writeln!(out, "first_layer {first_layer}").with_context(write_ctx)?;
        writeln!(out, "total_layers {total_layers}").with_context(write_ctx)?;
        writeln!(out, "expert_count {expert_count}").with_context(write_ctx)?;
        writeln!(out, "# layer permutations: L:<layer> <expert ids in packing order>")
            .with_context(write_ctx)?;
        let perms = self.compute_layer_permutations(first_layer, total_layers, expert_count);
        for (offset, perm) in perms.iter().enumerate() {
            let layer = first_layer + offset as u32;
            write!(out, "L:{layer}").with_context(write_ctx)?;
            for expert in perm {
                write!(out, " {expert}").with_context(write_ctx)?;
            }
            writeln!(out).with_context(write_ctx)?;
        }

        writeln!(
            out,
            "# expert stats: S:<layer> <expert>:<count>:<router mass>"
        )
        .with_context(write_ctx)?;
        let mut keys: BTreeSet<(u32, u32)> = BTreeSet::new();
        keys.extend(self.expert_counts.keys().copied());
        keys.extend(self.expert_router_mass.keys().copied());
        let mut stats: Vec<(u32, u32, u32, f64)> = Vec::new();
        for (layer, expert) in keys {
            let count = self.expert_activation_count(layer, expert);
            let mass = self.expert_router_mass(layer, expert);
            if count > 0 || mass != 0.0 {
                stats.push((layer, expert, count, mass));
            }
        }
        let mut idx = 0usize;
        while idx < stats.len() {
            let layer = stats[idx].0;
            write!(out, "S:{layer}").with_context(write_ctx)?;
            while idx < stats.len() && stats[idx].0 == layer {
                let (_, expert, count, mass) = stats[idx];
                write!(out, " {expert}:{count}:{mass:.6}").with_context(write_ctx)?;
                idx += 1;
            }
            writeln!(out).with_context(write_ctx)?;
        }

        writeln!(
            out,
            "# observed routing traces: T:<layer> <top-k expert ids in router order>"
        )
        .with_context(write_ctx)?;
        for (layer, ids) in self.observed_traces() {
            write!(out, "T:{layer}").with_context(write_ctx)?;
            for expert in ids {
                write!(out, " {expert}").with_context(write_ctx)?;
            }
            writeln!(out).with_context(write_ctx)?;
        }

        let mut pairs: Vec<((u32, u32, u32), u32)> = self
            .pair_counts
            .iter()
            .map(|(key, count)| (*key, *count))
            .collect();
        pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        writeln!(out, "# top co-activated pairs (informational): P:<layer> <a> <b> <count>")
            .with_context(write_ctx)?;
        for ((layer, a, b), count) in pairs.iter().take(16) {
            writeln!(out, "P:{layer} {a} {b} {count}").with_context(write_ctx)?;
        }
        out.flush().with_context(write_ctx)?;
        Ok(())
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

fn validate_permutation(layer: u32, perm: &[u32], expert_count: u32) -> Result<()> {
    if perm.len() != expert_count as usize {
        bail!(
            "layer {layer} permutation has {} entries, expected {expert_count}",
            perm.len()
        );
    }
    let mut seen = vec![false; expert_count as usize];
    for &expert in perm {
        if expert >= expert_count {
            bail!("layer {layer} permutation contains out-of-range expert {expert}");
        }
        if seen[expert as usize] {
            bail!("layer {layer} permutation repeats expert {expert}");
        }
        seen[expert as usize] = true;
    }
    Ok(())
}

/// Load a profile written by [`CoActivationProfiler::save_profile`].
pub fn load_profile(path: &Path) -> Result<SavedProfile> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read profile file {}", path.display()))?;

    let mut first_layer: Option<u32> = None;
    let mut total_layers: Option<u32> = None;
    let mut expert_count: Option<u32> = None;
    let mut perms: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut traces: Vec<(u32, Vec<u32>)> = Vec::new();
    let mut has_stats = false;
    let mut expert_stats: HashMap<(u32, u32), (u32, f64)> = HashMap::new();

    for (line_no, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let bad = |what: &str| {
            anyhow::anyhow!(
                "{}:{}: invalid {what}: '{line}'",
                path.display(),
                line_no + 1
            )
        };

        let mut fields = line.split_whitespace();
        let first = fields.next().ok_or_else(|| bad("empty line"))?;

        if let Some(layer_str) = first.strip_prefix("L:") {
            let layer: u32 = layer_str
                .parse()
                .map_err(|_| bad("layer permutation header"))?;
            let perm: Vec<u32> = fields
                .map(|value| value.parse::<u32>())
                .collect::<std::result::Result<_, _>>()
                .map_err(|_| bad("layer permutation entry"))?;
            if perms.insert(layer, perm).is_some() {
                bail!("{}:{}: duplicate permutation for layer {layer}", path.display(), line_no + 1);
            }
        } else if let Some(layer_str) = first.strip_prefix("S:") {
            has_stats = true;
            let layer: u32 = layer_str
                .parse()
                .map_err(|_| bad("expert stats header"))?;
            for field in fields {
                let mut parts = field.split(':');
                let expert_str = parts.next().ok_or_else(|| bad("expert stats entry"))?;
                let count_str = parts.next().ok_or_else(|| bad("expert stats count"))?;
                let mass_str = parts.next().ok_or_else(|| bad("expert stats mass"))?;
                if parts.next().is_some() {
                    return Err(bad("expert stats entry"));
                }
                let expert: u32 = expert_str
                    .parse()
                    .map_err(|_| bad("expert stats expert id"))?;
                let count: u32 = count_str.parse().map_err(|_| bad("expert stats count"))?;
                let mass: f64 = mass_str.parse().map_err(|_| bad("expert stats mass"))?;
                if !mass.is_finite() || mass < 0.0 {
                    return Err(bad("expert stats mass"));
                }
                if expert_stats
                    .insert((layer, expert), (count, mass))
                    .is_some()
                {
                    bail!(
                        "{}:{}: duplicate expert stats for layer {layer}, expert {expert}",
                        path.display(),
                        line_no + 1
                    );
                }
            }
        } else if let Some(layer_str) = first.strip_prefix("T:") {
            let layer: u32 = layer_str
                .parse()
                .map_err(|_| bad("trace header"))?;
            let ids: Vec<u32> = fields
                .map(|value| value.parse::<u32>())
                .collect::<std::result::Result<_, _>>()
                .map_err(|_| bad("trace expert id"))?;
            if ids.is_empty() {
                return Err(bad("empty trace"));
            }
            traces.push((layer, ids));
        } else if first.starts_with("P:") {
            // Informational top-pair lines are not needed for packing/replay.
        } else {
            let value = fields.next().ok_or_else(|| bad("profile header value"))?;
            let parsed: u32 = value.parse().map_err(|_| bad("profile header value"))?;
            match first {
                "first_layer" => first_layer = Some(parsed),
                "total_layers" => total_layers = Some(parsed),
                "expert_count" => expert_count = Some(parsed),
                other => bail!(
                    "{}:{}: unrecognized profile key '{other}'",
                    path.display(),
                    line_no + 1
                ),
            }
        }
    }

    let first_layer = first_layer
        .ok_or_else(|| anyhow::anyhow!("{}: missing first_layer header", path.display()))?;
    let total_layers = total_layers
        .ok_or_else(|| anyhow::anyhow!("{}: missing total_layers header", path.display()))?;
    let expert_count = expert_count
        .ok_or_else(|| anyhow::anyhow!("{}: missing expert_count header", path.display()))?;
    if expert_count == 0 {
        bail!("{}: expert_count must be greater than zero", path.display());
    }
    if first_layer > total_layers {
        bail!(
            "{}: first_layer {first_layer} exceeds total_layers {total_layers}",
            path.display()
        );
    }

    for (layer, perm) in &perms {
        if *layer < first_layer || *layer >= total_layers {
            bail!(
                "{}: permutation layer {layer} outside {}..{total_layers}",
                path.display(),
                first_layer
            );
        }
        validate_permutation(*layer, perm, expert_count)
            .with_context(|| format!("{}: invalid profile", path.display()))?;
    }
    for (layer, ids) in &traces {
        if *layer >= total_layers {
            bail!(
                "{}: trace layer {layer} outside 0..{total_layers}",
                path.display()
            );
        }
        for &expert in ids {
            if expert >= expert_count {
                bail!(
                    "{}: trace for layer {layer} contains out-of-range expert {expert}",
                    path.display()
                );
            }
        }
    }
    for ((layer, expert), (_, mass)) in &expert_stats {
        if *layer < first_layer || *layer >= total_layers {
            bail!(
                "{}: expert stats layer {layer} outside {}..{total_layers}",
                path.display(),
                first_layer
            );
        }
        if *expert >= expert_count {
            bail!(
                "{}: expert stats for layer {layer} contains out-of-range expert {expert}",
                path.display()
            );
        }
        if !mass.is_finite() || *mass < 0.0 {
            bail!(
                "{}: expert stats for layer {layer} expert {expert} has invalid mass {mass}",
                path.display()
            );
        }
    }

    Ok(SavedProfile {
        first_layer,
        total_layers,
        expert_count,
        perms,
        traces,
        version: if has_stats { 2 } else { 1 },
        expert_stats,
    })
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

    #[test]
    fn permutations_cover_every_expert_with_identity_fallback() {
        let mut profiler = CoActivationProfiler::new();
        profiler.set_total_experts(8);
        for _ in 0..5 {
            profiler.record(3, &[6, 1]);
        }
        for _ in 0..3 {
            profiler.record(3, &[4, 6]);
        }

        let perms = profiler.compute_layer_permutations(2, 5, 8);
        assert_eq!(perms.len(), 3);

        // Layer 2 has no observations -> identity.
        assert_eq!(perms[0], (0..8).collect::<Vec<u32>>());
        // Layer 4 has no observations -> identity.
        assert_eq!(perms[2], (0..8).collect::<Vec<u32>>());

        let layer3 = &perms[1];
        let mut sorted = layer3.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..8).collect::<Vec<u32>>());
        // Observed experts lead the chain, starting with the hottest one.
        assert_eq!(&layer3[..3], &[6, 1, 4]);
        // Unobserved experts follow in ascending order.
        assert_eq!(&layer3[3..], &[0, 2, 3, 5, 7]);

        assert!(profiler.compute_layer_permutations(5, 5, 8).is_empty());
        assert!(profiler.compute_layer_permutations(0, 3, 0).is_empty());
    }

    #[test]
    fn activation_counts_round_trip_preserves_hottest_experts() -> Result<()> {
        // Layers 2..4, 4 experts per layer.
        let counts = [1u16, 0, 9, 3, 0, 7, 0, 2];
        let profiler = CoActivationProfiler::from_activation_counts(2, 2, 4, &counts);

        let path = std::env::temp_dir().join(format!(
            "oxide-flash-activation-profile-test-{}.prof",
            std::process::id()
        ));
        let result = (|| -> Result<()> {
            profiler.save_profile(&path, 2, 4, 4)?;
            let saved = load_profile(&path)?;

            assert_eq!(saved.first_layer, 2);
            assert_eq!(saved.total_layers, 4);
            assert_eq!(saved.expert_count, 4);
            assert_eq!(saved.perms.len(), 2);

            // Hottest expert per layer leads its packing permutation.
            assert_eq!(saved.perms.get(&2).map(|p| p[0]), Some(2));
            assert_eq!(saved.perms.get(&3).map(|p| p[0]), Some(1));
            for perm in saved.perms.values() {
                let mut sorted = perm.clone();
                sorted.sort_unstable();
                assert_eq!(sorted, vec![0, 1, 2, 3]);
            }

            // Synthetic traces preserve relative heat for prewarm ranking.
            assert_eq!(saved.traces.first(), Some(&(2, vec![2])));
            let count_expert = |layer: u32, expert: u32| {
                saved
                    .traces
                    .iter()
                    .filter(|(l, ids)| *l == layer && ids.contains(&expert))
                    .count()
            };
            assert_eq!(count_expert(2, 2), 9);
            assert_eq!(count_expert(2, 3), 3);
            assert_eq!(count_expert(2, 0), 1);
            assert_eq!(count_expert(2, 1), 0);
            assert_eq!(count_expert(3, 1), 7);
            assert_eq!(count_expert(3, 3), 2);
            Ok(())
        })();
        let _ = std::fs::remove_file(&path);
        result
    }

    #[test]
    fn profile_round_trip_preserves_perms_and_traces() -> Result<()> {
        let mut profiler = CoActivationProfiler::new();
        profiler.set_total_experts(8);
        profiler.record(2, &[6, 1]);
        profiler.record(2, &[1, 6, 4]);
        profiler.record(3, &[0, 7]);
        profiler.record(4, &[5]);

        let path = std::env::temp_dir().join(format!(
            "oxide-flash-profile-test-{}.prof",
            std::process::id()
        ));
        let result = (|| -> Result<()> {
            profiler.save_profile(&path, 2, 5, 8)?;
            let saved = load_profile(&path)?;

            assert_eq!(saved.first_layer, 2);
            assert_eq!(saved.total_layers, 5);
            assert_eq!(saved.expert_count, 8);
            assert_eq!(saved.perms.len(), 3);
            let expected = profiler.compute_layer_permutations(2, 5, 8);
            for (offset, layer) in (2..5u32).enumerate() {
                assert_eq!(saved.perms.get(&layer), Some(&expected[offset]));
            }
            assert_eq!(saved.traces, profiler.observed_traces().to_vec());
            assert_eq!(saved.traces[0], (2, vec![1, 6]));

            let text = std::fs::read_to_string(&path)?;
            assert!(text.contains("L:2 "));
            assert!(text.contains("T:2 1 6"));
            Ok(())
        })();
        let _ = std::fs::remove_file(&path);
        result
    }

    #[test]
    fn v1_profile_loads_with_empty_stats_and_fallback_hot_experts() -> Result<()> {
        let path = std::env::temp_dir().join(format!(
            "oxide-flash-v1-profile-test-{}.prof",
            std::process::id()
        ));
        let v1 = "\
# oxide-flash co-activation profile v1
first_layer 0
total_layers 2
expert_count 4
L:0 3 1 0 2
L:1 2 0 3 1
T:0 1 0
";
        std::fs::write(&path, v1)?;
        let result = (|| -> Result<()> {
            let saved = load_profile(&path)?;
            assert_eq!(saved.version, 1);
            assert!(saved.expert_stats.is_empty());
            assert_eq!(saved.hot_experts_by_mass(0, 0.0), Vec::<u32>::new());
            assert_eq!(saved.hot_experts_by_mass(0, 0.25), vec![3]);
            assert_eq!(saved.hot_experts_by_mass(0, 0.5), vec![3, 1]);
            assert_eq!(saved.hot_experts_by_mass(0, 1.0), vec![3, 1, 0, 2]);
            Ok(())
        })();
        let _ = std::fs::remove_file(&path);
        result
    }

    #[test]
    fn v2_profile_round_trip_preserves_expert_stats_perms_and_traces() -> Result<()> {
        let mut profiler = CoActivationProfiler::new();
        profiler.set_total_experts(4);
        profiler.record_weighted(1, &[2, 0], &[0.75, 0.25]);
        profiler.record_weighted(1, &[2], &[1.0]);
        profiler.record(1, &[3]);

        let path = std::env::temp_dir().join(format!(
            "oxide-flash-v2-profile-test-{}.prof",
            std::process::id()
        ));
        let result = (|| -> Result<()> {
            profiler.save_profile(&path, 1, 3, 4)?;
            let text = std::fs::read_to_string(&path)?;
            assert!(text.contains("# oxide-flash profile v2"));
            assert!(text.contains("S:1 0:1:0.250000 2:2:1.750000 3:1:0.000000"));

            let saved = load_profile(&path)?;
            assert_eq!(saved.version, 2);
            assert_eq!(saved.first_layer, 1);
            assert_eq!(saved.total_layers, 3);
            assert_eq!(saved.expert_count, 4);
            assert_eq!(saved.expert_stats.get(&(1, 0)), Some(&(1, 0.25)));
            assert_eq!(saved.expert_stats.get(&(1, 2)), Some(&(2, 1.75)));
            assert_eq!(saved.expert_stats.get(&(1, 3)), Some(&(1, 0.0)));
            assert!((saved.expert_stats[&(1, 0)].1 - 0.25).abs() < 1e-6);
            assert!((saved.expert_stats[&(1, 2)].1 - 1.75).abs() < 1e-6);

            let expected_perms = profiler.compute_layer_permutations(1, 3, 4);
            for (offset, layer) in (1..3u32).enumerate() {
                assert_eq!(saved.perms.get(&layer), Some(&expected_perms[offset]));
            }
            assert_eq!(saved.traces, profiler.observed_traces().to_vec());
            Ok(())
        })();
        let _ = std::fs::remove_file(&path);
        result
    }

    #[test]
    fn hot_experts_by_mass_selects_by_router_mass_not_count() -> Result<()> {
        // Expert 0 fires less often but carries far more router mass than expert 1.
        let mut expert_stats = HashMap::new();
        expert_stats.insert((0, 0), (2, 0.8));
        expert_stats.insert((0, 1), (5, 0.2));
        let saved = SavedProfile {
            first_layer: 0,
            total_layers: 1,
            expert_count: 4,
            perms: HashMap::from([(0, vec![1, 3, 2, 0])]),
            traces: Vec::new(),
            version: 2,
            expert_stats,
        };
        assert_eq!(saved.hot_experts_by_mass(0, 0.5), vec![0]);
        assert_eq!(saved.hot_experts_by_mass(0, 0.9), vec![0, 1]);

        let mut profiler = CoActivationProfiler::new();
        profiler.set_total_experts(4);
        profiler.record_weighted(0, &[0, 2], &[0.75, 0.25]);
        profiler.record_weighted(0, &[2], &[1.0]);
        assert_eq!(profiler.expert_activation_count(0, 0), 1);
        assert_eq!(profiler.expert_activation_count(0, 2), 2);
        assert!((profiler.expert_router_mass(0, 0) - 0.75).abs() < 1e-9);
        assert!((profiler.expert_router_mass(0, 2) - 1.25).abs() < 1e-9);
        Ok(())
    }
}
