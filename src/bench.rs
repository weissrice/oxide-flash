use crate::cache::{nudge_router_logits, select_top_k, ExpertCache, ExpertKey};
use crate::gguf::{FileSlice, GgufModel};
use crate::io::{AlignedBuf, DirectUringReader};
use anyhow::{bail, Result};
use std::path::Path;
use std::time::{Duration, Instant};

struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    fn next_f32(&mut self) -> f32 {
        // Uniform in [0, 1).
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

struct PhaseResult {
    elapsed: Duration,
    bytes_read: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    cache_used_bytes: usize,
    cache_entries: usize,
    tokens: usize,
}

impl PhaseResult {
    fn secs(&self) -> f64 {
        self.elapsed.as_secs_f64()
    }

    fn mb_read(&self) -> f64 {
        self.bytes_read as f64 / (1024.0 * 1024.0)
    }

    fn gb_per_sec(&self) -> f64 {
        let s = self.secs();
        if s > 0.0 {
            self.bytes_read as f64 / s / 1e9
        } else {
            0.0
        }
    }

    fn ms_per_token(&self) -> f64 {
        if self.tokens > 0 {
            self.secs() * 1000.0 / self.tokens as f64
        } else {
            0.0
        }
    }

    fn tokens_per_sec(&self) -> f64 {
        let s = self.secs();
        if s > 0.0 {
            self.tokens as f64 / s
        } else {
            0.0
        }
    }

    fn hit_pct(&self) -> f64 {
        let total = self.hits + self.misses;
        if total > 0 {
            self.hits as f64 * 100.0 / total as f64
        } else {
            0.0
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_cached_phase(
    model: &GgufModel,
    reader: &mut DirectUringReader,
    scratch: &mut Vec<AlignedBuf>,
    active_layers: &[u32],
    top_k: usize,
    cluster_size: usize,
    steps: usize,
    cache_bytes: usize,
    beta: f32,
    seed: u64,
) -> Result<PhaseResult> {
    let expert_count = model.info.expert_count as usize;
    let mut rng = XorShift64::new(seed);
    let mut cache = ExpertCache::new(cache_bytes);
    let mut bytes_read = 0u64;
    let mut logits = vec![0.0f32; expert_count];
    let mut layer_slices: Vec<FileSlice> = Vec::with_capacity(top_k * 3);
    let mut insert_queue: Vec<(ExpertKey, usize)> = Vec::with_capacity(top_k);

    let start = Instant::now();
    for _step in 0..steps {
        for &layer in active_layers {
            let hot_start = ((layer as usize).wrapping_mul(17) + 3) % expert_count;
            for (expert, logit) in logits.iter_mut().enumerate() {
                let noise = rng.next_f32() * 0.35;
                let hot = (expert + expert_count - hot_start) % expert_count < cluster_size;
                *logit = noise + if hot { 1.25 } else { 0.0 };
            }

            if beta != 0.0 {
                nudge_router_logits(layer, &mut logits, &cache, beta);
            }
            let selected = select_top_k(&logits, top_k);

            layer_slices.clear();
            insert_queue.clear();
            for expert in selected {
                let key = ExpertKey {
                    layer,
                    expert: expert as u32,
                };
                if cache.get(&key).is_some() {
                    continue;
                }
                let slices = model
                    .experts
                    .expert_slices(layer, expert as u32)
                    .ok_or_else(|| {
                        anyhow::anyhow!("missing expert slices for layer {layer}, expert {expert}")
                    })?;
                let arr = slices.as_array();
                layer_slices.extend_from_slice(&arr);
                insert_queue.push((key, slices.total_len() as usize));
            }

            if !layer_slices.is_empty() {
                bytes_read += reader.read_slices(&layer_slices, scratch)?;
            }
            for (key, size) in insert_queue.drain(..) {
                cache.insert(key, vec![0u8; size]);
            }
        }
    }
    let elapsed = start.elapsed();

    Ok(PhaseResult {
        elapsed,
        bytes_read,
        hits: cache.hits,
        misses: cache.misses,
        evictions: cache.evictions,
        cache_used_bytes: cache.used_bytes(),
        cache_entries: cache.len(),
        tokens: steps,
    })
}

pub fn run_bench(
    model: &GgufModel,
    path: &Path,
    layers: usize,
    cache_mb: usize,
    steps: usize,
    beta: f32,
) -> Result<()> {
    if steps == 0 {
        bail!("steps must be greater than zero");
    }
    let expert_count = model.info.expert_count;
    if expert_count == 0 {
        bail!("model has no MoE experts (expert_count is 0)");
    }
    if model.info.block_count == 0 {
        bail!("model has block_count == 0");
    }

    let layers = layers.min(model.info.block_count as usize);
    if layers == 0 {
        bail!("layers must be greater than zero");
    }
    let start_layer = model.info.block_count - layers as u32;

    let active_layers: Vec<u32> = (start_layer..model.info.block_count)
        .filter(|&l| model.experts.has_layer(l))
        .collect();
    if active_layers.is_empty() {
        bail!("no routed MoE layers found in the last {layers} layers");
    }

    let top_k = (model.info.expert_used_count.max(1) as usize).min(expert_count as usize);
    // A hot topic cluster larger than top_k creates realistic per-token choice
    // variation inside the cluster while keeping all non-hot experts cold.
    let cluster_size = (top_k * 2 + 1).max(4).min(expert_count as usize);
    let cache_bytes = cache_mb.saturating_mul(1024 * 1024);

    let mut reader = DirectUringReader::open(path)?;
    let mut scratch: Vec<AlignedBuf> = Vec::new();

    println!("oxide-flash benchmark");
    println!("  model: {}", path.display());
    println!(
        "  arch: {}, layers: {}..{} ({} active MoE layers of {}), top_k: {}, experts: {}",
        model.info.arch,
        start_layer,
        model.info.block_count,
        active_layers.len(),
        model.info.block_count,
        top_k,
        expert_count
    );
    println!(
        "  cache: {} MiB, steps: {}, beta: {:.3}, O_DIRECT: {}",
        cache_mb, steps, beta, reader.direct_io
    );

    // Phase A: cold random top-k, no cache.
    let mut rng = XorShift64::new(0xA11CE_5EED);
    let mut random_logits = vec![0.0f32; expert_count as usize];
    let mut slices_buf: Vec<FileSlice> = Vec::with_capacity(top_k * 3);
    let mut phase_a_bytes = 0u64;

    let a_start = Instant::now();
    for _step in 0..steps {
        for &layer in &active_layers {
            for logit in random_logits.iter_mut() {
                *logit = rng.next_f32();
            }
            let selected = select_top_k(&random_logits, top_k);
            slices_buf.clear();
            for expert in selected {
                let slices = model
                    .experts
                    .expert_slices(layer, expert as u32)
                    .ok_or_else(|| {
                        anyhow::anyhow!("missing expert slices for layer {layer}, expert {expert}")
                    })?;
                slices_buf.extend_from_slice(&slices.as_array());
            }
            phase_a_bytes += reader.read_slices(&slices_buf, &mut scratch)?;
        }
    }
    let a_elapsed = a_start.elapsed();

    let result_a = PhaseResult {
        elapsed: a_elapsed,
        bytes_read: phase_a_bytes,
        hits: 0,
        misses: steps as u64 * active_layers.len() as u64 * top_k as u64,
        evictions: 0,
        cache_used_bytes: 0,
        cache_entries: 0,
        tokens: steps,
    };

    // Phase B: clustered workload, LRU cache, beta = 0.0.
    let result_b = run_cached_phase(
        model,
        &mut reader,
        &mut scratch,
        &active_layers,
        top_k,
        cluster_size,
        steps,
        cache_bytes,
        0.0,
        0xB_B1A5E_5EED,
    )?;

    // Phase C: same clustered workload, cache-aware nudged routing.
    let result_c = run_cached_phase(
        model,
        &mut reader,
        &mut scratch,
        &active_layers,
        top_k,
        cluster_size,
        steps,
        cache_bytes,
        beta,
        0xB_B1A5E_5EED,
    )?;

    println!();
    println!("Phase A: Cold Random Top-K (no cache)");
    println!(
        "  total read: {:.2} MiB | time: {:.3} s | NVMe: {:.3} GB/s | {:.3} ms/token | {:.1} tok/s",
        result_a.mb_read(),
        result_a.secs(),
        result_a.gb_per_sec(),
        result_a.ms_per_token(),
        result_a.tokens_per_sec()
    );

    println!();
    println!("Phase B: Clustered/Topic Workload + LRU Cache (beta = 0.0)");
    println!(
        "  cache hit: {:.1}% | misses: {} | evictions: {} | cache: {} bytes/{} entries | NVMe read: {:.2} MiB | NVMe: {:.3} GB/s | {:.3} ms/token | {:.1} tok/s",
        result_b.hit_pct(),
        result_b.misses,
        result_b.evictions,
        result_b.cache_used_bytes,
        result_b.cache_entries,
        result_b.mb_read(),
        result_b.gb_per_sec(),
        result_b.ms_per_token(),
        result_b.tokens_per_sec()
    );

    let misses_avoided = result_b.misses.saturating_sub(result_c.misses);
    let mb_saved = result_b.mb_read() - result_c.mb_read();
    let speedup_a = if result_c.secs() > 0.0 {
        result_a.secs() / result_c.secs()
    } else {
        0.0
    };
    let speedup_b = if result_c.secs() > 0.0 {
        result_b.secs() / result_c.secs()
    } else {
        0.0
    };

    println!();
    println!(
        "Phase C: Clustered/Topic Workload + LRU Cache + Cache-Aware Nudged Routing (beta = {:.3})",
        beta
    );
    println!(
        "  cache hit: {:.1}% | misses: {} | evictions: {} | cache: {} bytes/{} entries | NVMe read: {:.2} MiB | NVMe: {:.3} GB/s | {:.3} ms/token | {:.1} tok/s",
        result_c.hit_pct(),
        result_c.misses,
        result_c.evictions,
        result_c.cache_used_bytes,
        result_c.cache_entries,
        result_c.mb_read(),
        result_c.gb_per_sec(),
        result_c.ms_per_token(),
        result_c.tokens_per_sec()
    );
    println!(
        "  misses avoided vs B: {} | NVMe saved vs B: {:.2} MiB | speedup vs A: {:.2}x | speedup vs B: {:.2}x",
        misses_avoided,
        mb_saved,
        speedup_a,
        speedup_b
    );

    Ok(())
}
