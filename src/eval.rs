use crate::engine::{LoadedEngine, RunParams};
use anyhow::{bail, Context, Result};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 4] = b"OXEV";
const VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq)]
pub struct PosRecord {
    pub target: u32,
    pub argmax: u32,
    pub nll: f32,
    pub top: Vec<(u32, f32)>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EvalDump {
    pub n_vocab: u32,
    pub top_k: u32,
    pub records: Vec<PosRecord>,
    pub routing: BTreeMap<u32, Vec<Vec<u16>>>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompareReport {
    pub n_pos: usize,
    pub base_ppl: f64,
    pub cand_ppl: f64,
    pub delta_ppl_pct: f64,
    pub mean_kl: f64,
    pub median_kl: f64,
    pub p99_kl: f64,
    pub max_kl: f64,
    pub top1_agree: f64,
    pub routing_mean_jaccard: f64,
    pub routing_exact_match: f64,
    pub routing_pairs: usize,
}

/// Numerically stable log-softmax summary: `(max, logsumexp, argmax)`.
pub fn log_softmax_stats(logits: &[f32]) -> (f32, f32, u32) {
    if logits.is_empty() {
        return (f32::NEG_INFINITY, f32::NEG_INFINITY, 0);
    }
    let mut max_val = f64::NEG_INFINITY;
    let mut argmax = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        let vf = v as f64;
        if vf > max_val {
            max_val = vf;
            argmax = i;
        }
    }
    let mut sum = 0.0f64;
    for &v in logits {
        sum += ((v as f64) - max_val).exp();
    }
    let lse = max_val + sum.ln();
    (max_val as f32, lse as f32, argmax as u32)
}

/// Return the top-`k` token ids and their log-probabilities, sorted by
/// descending log-probability.
pub fn top_k_logprobs(logits: &[f32], lse: f32, k: usize) -> Vec<(u32, f32)> {
    if k == 0 || logits.is_empty() {
        return Vec::new();
    }
    let mut indices: Vec<usize> = (0..logits.len()).collect();
    let compare = |&a: &usize, &b: &usize| -> std::cmp::Ordering {
        let av = logits[a];
        let bv = logits[b];
        match bv.partial_cmp(&av) {
            Some(std::cmp::Ordering::Equal) | None => a.cmp(&b),
            Some(ord) => ord,
        }
    };
    if k < indices.len() {
        indices.select_nth_unstable_by(k, compare);
        indices.truncate(k);
    }
    indices.sort_unstable_by(compare);
    indices
        .into_iter()
        .map(|id| (id as u32, logits[id] - lse))
        .collect()
}

/// Approximate KL(P_base || Q_cand) using the baseline top-K ids plus a tail term.
pub fn kl_topk(base_top: &[(u32, f32)], cand_logits: &[f32], cand_lse: f32) -> f64 {
    let mut kl = 0.0f64;
    let mut p_sum = 0.0f64;
    let mut q_sum = 0.0f64;
    let cand_lse_f = cand_lse as f64;
    for &(id, base_logp) in base_top {
        let lp = base_logp as f64;
        let p = lp.exp();
        let q_logp = if (id as usize) < cand_logits.len() {
            (cand_logits[id as usize] as f64) - cand_lse_f
        } else {
            f64::NEG_INFINITY
        };
        if p > 0.0 {
            kl += p * (lp - q_logp);
        }
        p_sum += p;
        if q_logp.is_finite() {
            q_sum += q_logp.exp();
        }
    }
    let p_tail = (1.0 - p_sum).max(1e-10);
    let q_tail = (1.0 - q_sum).max(1e-10);
    kl += p_tail * (p_tail / q_tail).ln();
    kl.max(0.0)
}

fn sorted_set(values: &[u16]) -> Vec<u16> {
    let mut out = values.to_vec();
    out.sort_unstable();
    out.dedup();
    out
}

fn same_set(a: &[u16], b: &[u16]) -> bool {
    sorted_set(a) == sorted_set(b)
}

/// Set Jaccard similarity of two expert id lists; empty vs empty is 1.0.
pub fn jaccard(a: &[u16], b: &[u16]) -> f64 {
    let sa = sorted_set(a);
    let sb = sorted_set(b);
    let mut i = 0usize;
    let mut j = 0usize;
    let mut intersection = 0usize;
    while i < sa.len() && j < sb.len() {
        match sa[i].cmp(&sb[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                intersection += 1;
                i += 1;
                j += 1;
            }
        }
    }
    let union = sa.len() + sb.len() - intersection;
    if union == 0 {
        1.0
    } else {
        intersection as f64 / union as f64
    }
}

fn write_u32<W: Write>(w: &mut W, value: u32) -> Result<()> {
    w.write_all(&value.to_le_bytes())?;
    Ok(())
}

fn write_f32<W: Write>(w: &mut W, value: f32) -> Result<()> {
    w.write_all(&value.to_le_bytes())?;
    Ok(())
}

fn write_u16<W: Write>(w: &mut W, value: u16) -> Result<()> {
    w.write_all(&value.to_le_bytes())?;
    Ok(())
}

fn take<'a>(data: &'a [u8], offset: &mut usize, len: usize) -> Result<&'a [u8]> {
    let end = offset
        .checked_add(len)
        .context("eval dump offset overflow")?;
    if end > data.len() {
        bail!("truncated eval dump");
    }
    let bytes = &data[*offset..end];
    *offset = end;
    Ok(bytes)
}

fn take_u8(data: &[u8], offset: &mut usize) -> Result<u8> {
    Ok(take(data, offset, 1)?[0])
}

fn take_u16(data: &[u8], offset: &mut usize) -> Result<u16> {
    let bytes = take(data, offset, 2)?;
    Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
}

fn take_u32(data: &[u8], offset: &mut usize) -> Result<u32> {
    let bytes = take(data, offset, 4)?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn take_f32(data: &[u8], offset: &mut usize) -> Result<f32> {
    let bytes = take(data, offset, 4)?;
    Ok(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

impl EvalDump {
    pub fn write_to(&self, path: &Path) -> Result<()> {
        let n_records =
            u32::try_from(self.records.len()).context("too many eval records for dump")?;
        let n_layers =
            u32::try_from(self.routing.len()).context("too many routing layers for dump")?;
        let top_k = self.top_k as usize;
        for rec in &self.records {
            if rec.top.len() != top_k {
                bail!(
                    "eval record has {} top logprobs, expected top_k {}",
                    rec.top.len(),
                    top_k
                );
            }
        }
        for toks in self.routing.values() {
            u32::try_from(toks.len()).context("too many routing tokens in layer")?;
            for ids in toks {
                if ids.len() > u8::MAX as usize {
                    bail!("routing token has {} experts (max 255)", ids.len());
                }
            }
        }

        let file = File::create(path)
            .with_context(|| format!("failed to create eval dump {}", path.display()))?;
        let mut w = BufWriter::new(file);
        w.write_all(MAGIC)?;
        write_u32(&mut w, VERSION)?;
        write_u32(&mut w, self.n_vocab)?;
        write_u32(&mut w, self.top_k)?;
        write_u32(&mut w, n_records)?;
        for rec in &self.records {
            write_u32(&mut w, rec.target)?;
            write_u32(&mut w, rec.argmax)?;
            write_f32(&mut w, rec.nll)?;
            for &(id, logp) in &rec.top {
                write_u32(&mut w, id)?;
                write_f32(&mut w, logp)?;
            }
        }
        write_u32(&mut w, n_layers)?;
        for (&layer, toks) in &self.routing {
            write_u32(&mut w, layer)?;
            write_u32(&mut w, toks.len() as u32)?;
            for ids in toks {
                w.write_all(&[ids.len() as u8])?;
                for &id in ids {
                    write_u16(&mut w, id)?;
                }
            }
        }
        w.flush()?;
        Ok(())
    }

    pub fn read_from(path: &Path) -> Result<Self> {
        let data = std::fs::read(path)
            .with_context(|| format!("failed to read eval dump {}", path.display()))?;
        let mut off = 0usize;
        let magic = take(&data, &mut off, 4)
            .with_context(|| format!("truncated eval dump {}", path.display()))?;
        if magic != MAGIC {
            bail!("invalid eval dump magic in {}", path.display());
        }
        let version = take_u32(&data, &mut off)
            .with_context(|| format!("truncated eval dump {}", path.display()))?;
        if version != VERSION {
            bail!(
                "unsupported eval dump version {} in {} (expected {})",
                version,
                path.display(),
                VERSION
            );
        }
        let n_vocab = take_u32(&data, &mut off)?;
        let top_k = take_u32(&data, &mut off)?;
        let n_pos = take_u32(&data, &mut off)?;
        let mut records = Vec::new();
        let top_k_usize = top_k as usize;
        let pair_bytes = top_k_usize
            .checked_mul(8)
            .context("eval dump top_k overflow")?;
        for _ in 0..n_pos {
            let target = take_u32(&data, &mut off)?;
            let argmax = take_u32(&data, &mut off)?;
            let nll = take_f32(&data, &mut off)?;
            take(&data, &mut off, pair_bytes)?;
            let mut top = Vec::with_capacity(top_k_usize);
            let start = off - pair_bytes;
            for i in 0..top_k_usize {
                let base = start + i * 8;
                let id = u32::from_le_bytes([
                    data[base],
                    data[base + 1],
                    data[base + 2],
                    data[base + 3],
                ]);
                let logp = f32::from_le_bytes([
                    data[base + 4],
                    data[base + 5],
                    data[base + 6],
                    data[base + 7],
                ]);
                top.push((id, logp));
            }
            records.push(PosRecord {
                target,
                argmax,
                nll,
                top,
            });
        }
        let n_layers = take_u32(&data, &mut off)?;
        let mut routing = BTreeMap::new();
        for _ in 0..n_layers {
            let layer = take_u32(&data, &mut off)?;
            let n_tok = take_u32(&data, &mut off)?;
            let mut toks = Vec::new();
            for _ in 0..n_tok {
                let n = take_u8(&data, &mut off)? as usize;
                let mut ids = Vec::with_capacity(n);
                for _ in 0..n {
                    ids.push(take_u16(&data, &mut off)?);
                }
                toks.push(ids);
            }
            routing.insert(layer, toks);
        }
        Ok(Self {
            n_vocab,
            top_k,
            records,
            routing,
        })
    }
}

/// Compare a candidate dump against a baseline dump.
pub fn compare(base: &EvalDump, cand: &EvalDump, per_pos_kl: &[f64]) -> CompareReport {
    let n_pos = base
        .records
        .len()
        .min(cand.records.len())
        .min(per_pos_kl.len());

    let mut base_nll = 0.0f64;
    let mut cand_nll = 0.0f64;
    let mut top1_matches = 0usize;
    for i in 0..n_pos {
        base_nll += base.records[i].nll as f64;
        cand_nll += cand.records[i].nll as f64;
        if base.records[i].argmax == cand.records[i].argmax {
            top1_matches += 1;
        }
    }
    let base_ppl = if n_pos > 0 {
        (base_nll / n_pos as f64).exp()
    } else {
        1.0
    };
    let cand_ppl = if n_pos > 0 {
        (cand_nll / n_pos as f64).exp()
    } else {
        1.0
    };
    let delta_ppl_pct = if base_ppl > 0.0 {
        (cand_ppl - base_ppl) / base_ppl * 100.0
    } else {
        0.0
    };

    let mut kls: Vec<f64> = per_pos_kl[..n_pos].to_vec();
    kls.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mean_kl = if n_pos > 0 {
        kls.iter().sum::<f64>() / n_pos as f64
    } else {
        0.0
    };
    let median_kl = if n_pos == 0 {
        0.0
    } else if n_pos % 2 == 1 {
        kls[n_pos / 2]
    } else {
        0.5 * (kls[n_pos / 2 - 1] + kls[n_pos / 2])
    };
    let p99_kl = if n_pos == 0 {
        0.0
    } else {
        let idx = ((0.99 * n_pos as f64).ceil() as usize)
            .saturating_sub(1)
            .min(n_pos - 1);
        kls[idx]
    };
    let max_kl = kls.last().copied().unwrap_or(0.0);
    let top1_agree = if n_pos > 0 {
        top1_matches as f64 / n_pos as f64
    } else {
        1.0
    };

    let mut routing_pairs = 0usize;
    let mut jaccard_sum = 0.0f64;
    let mut exact_matches = 0usize;
    for (&layer, base_toks) in &base.routing {
        let Some(cand_toks) = cand.routing.get(&layer) else {
            continue;
        };
        let n_tok = base_toks.len().min(cand_toks.len());
        for t in 0..n_tok {
            let a = &base_toks[t];
            let b = &cand_toks[t];
            jaccard_sum += jaccard(a, b);
            if same_set(a, b) {
                exact_matches += 1;
            }
            routing_pairs += 1;
        }
    }
    let (routing_mean_jaccard, routing_exact_match) = if routing_pairs > 0 {
        (
            jaccard_sum / routing_pairs as f64,
            exact_matches as f64 / routing_pairs as f64,
        )
    } else {
        (1.0, 1.0)
    };

    CompareReport {
        n_pos,
        base_ppl,
        cand_ppl,
        delta_ppl_pct,
        mean_kl,
        median_kl,
        p99_kl,
        max_kl,
        top1_agree,
        routing_mean_jaccard,
        routing_exact_match,
        routing_pairs,
    }
}

#[derive(Debug, Clone)]
pub struct EvalParams {
    pub text_file: PathBuf,
    pub max_tokens: i32,
    pub batch: i32,
    pub top_k: u32,
    pub out: Option<PathBuf>,
    pub baseline: Option<PathBuf>,
    pub max_mean_kl: Option<f64>,
    pub min_top1: Option<f64>,
    pub json: bool,
    pub cpu_layers: u32,
    pub cache_mb: usize,
    pub beta: f32,
    pub beta_rel: f32,
    pub threads: i32,
    pub n_ctx: i32,
    pub oxf: Option<PathBuf>,
    pub drop_miss_weight: f32,
    pub vram_cache_mb: crate::engine::VramCacheBudget,
    pub prewarm_profile: Option<PathBuf>,
    pub lora: Option<PathBuf>,
    pub kv_type: String,
}

pub fn run_eval(model: &Path, params: &EvalParams) -> Result<i32> {
    let text = std::fs::read_to_string(&params.text_file)
        .with_context(|| format!("failed to read eval text {}", params.text_file.display()))?;
    let n_ctx = if params.n_ctx == 0 {
        params.max_tokens.saturating_add(16)
    } else {
        params.n_ctx
    };
    let run_params = RunParams {
        cpu_layers: params.cpu_layers,
        cache_mb: params.cache_mb,
        beta: params.beta,
        beta_rel: params.beta_rel,
        threads: params.threads,
        n_ctx,
        ssd_stream: false,
        madvise_evict: false,
        prefetch: false,
        profile: false,
        save_profile: None,
        oxf: params.oxf.clone(),
        drop_miss_weight: params.drop_miss_weight,
        vram_cache_mb: params.vram_cache_mb,
        prewarm_profile: params.prewarm_profile.clone(),
        mtp_drafts: 0,
        prompt_lookup: 0,
        draft_model: None,
        draft_max: 0,
        lora: params.lora.clone(),
        kv_type: params.kv_type.clone(),
    };
    let mut loaded =
        LoadedEngine::load(model, &run_params).context("failed to load eval engine")?;

    if params.max_tokens < 0 {
        bail!("--max-tokens must be non-negative");
    }
    let max_tokens = params.max_tokens as usize;
    let mut tokens = loaded.tokenize(&text, true)?;
    if tokens.len() > max_tokens {
        tokens.truncate(max_tokens);
    }
    if tokens.len() < 2 {
        bail!(
            "eval requires at least 2 tokens after truncation (got {})",
            tokens.len()
        );
    }

    let baseline = match params.baseline {
        Some(ref path) => {
            let dump = EvalDump::read_from(path)?;
            let n_check = dump.records.len().min(tokens.len() - 1);
            for p in 0..n_check {
                let current = tokens[p + 1] as u32;
                if dump.records[p].target != current {
                    bail!(
                        "baseline target mismatch at position {p}: baseline has {}, current text has {} (different text or tokenizer?)",
                        dump.records[p].target,
                        current
                    );
                }
            }
            Some(dump)
        }
        None => None,
    };

    if let Some(ref mut oxf) = loaded.controller.oxf_backend {
        oxf.enable_routing_trace();
    }

    let batch = params.batch.clamp(1, 128);
    let n_tokens = tokens.len();
    let max_positions = n_tokens - 1;
    let mut records: Vec<PosRecord> = Vec::with_capacity(max_positions);
    let mut per_pos_kl: Vec<f64> = Vec::new();
    let mut eval_top_k = params.top_k;
    let mut n_vocab = 0u32;
    let mut checked_vocab = false;
    let mut fatal_error: Option<String> = None;

    let eval_ms = loaded.eval_logits(&tokens, batch, |pos, logits| {
        if pos >= max_positions {
            return true;
        }
        if !checked_vocab {
            checked_vocab = true;
            n_vocab = logits.len() as u32;
            if let Some(ref base) = baseline {
                if base.n_vocab != n_vocab {
                    fatal_error = Some(format!(
                        "baseline n_vocab {} does not match model n_vocab {} (different model or tokenizer?)",
                        base.n_vocab, n_vocab
                    ));
                    return false;
                }
            }
            if eval_top_k as usize > logits.len() {
                eval_top_k = logits.len() as u32;
            }
        }
        let target_i = tokens[pos + 1];
        if target_i < 0 || (target_i as usize) >= logits.len() {
            fatal_error = Some(format!(
                "target token id {target_i} is out of range at position {pos}"
            ));
            return false;
        }
        let target = target_i as u32;
        let (_max, lse, argmax) = log_softmax_stats(logits);
        let nll = lse - logits[target as usize];
        let top = top_k_logprobs(logits, lse, eval_top_k as usize);
        if let Some(ref base) = baseline {
            if pos < base.records.len() {
                per_pos_kl.push(kl_topk(&base.records[pos].top, logits, lse));
            }
        }
        records.push(PosRecord {
            target,
            argmax,
            nll,
            top,
        });
        true
    })?;
    if let Some(err) = fatal_error {
        bail!(err);
    }

    let routing: BTreeMap<u32, Vec<Vec<u16>>> = loaded
        .controller
        .oxf_backend
        .as_mut()
        .and_then(|backend| backend.take_routing_trace())
        .unwrap_or_default()
        .into_iter()
        .collect();
    let dump = EvalDump {
        n_vocab,
        top_k: eval_top_k,
        records,
        routing,
    };
    if let Some(ref out_path) = params.out {
        dump.write_to(out_path)?;
    }

    let positions = dump.records.len();
    let mean_nll = if positions > 0 {
        dump.records.iter().map(|r| r.nll as f64).sum::<f64>() / positions as f64
    } else {
        0.0
    };
    let cand_ppl = mean_nll.exp();
    let tok_per_s = if eval_ms > 0.0 {
        n_tokens as f64 / (eval_ms / 1000.0)
    } else {
        0.0
    };

    let report = baseline
        .as_ref()
        .map(|base| compare(base, &dump, &per_pos_kl));

    let mut fail_reasons: Vec<String> = Vec::new();
    if let Some(ref r) = report {
        if let Some(limit) = params.max_mean_kl {
            if r.mean_kl > limit {
                fail_reasons.push(format!("mean KL {:.3} > {:.3}", r.mean_kl, limit));
            }
        }
        if let Some(limit) = params.min_top1 {
            if r.top1_agree < limit {
                fail_reasons.push(format!("top-1 {:.2} < {:.2}", r.top1_agree, limit));
            }
        }
    }
    let gate_pass = fail_reasons.is_empty();

    println!("oxide-flash eval");
    println!(
        "  tokens: {} (positions {}), batch {}, top_k {}, eval time {:.1} ms ({:.1} tok/s)",
        n_tokens, positions, batch, eval_top_k, eval_ms, tok_per_s
    );
    println!("  ppl: {:.4}  (mean nll {:.4})", cand_ppl, mean_nll);

    if let (Some(base_path), Some(ref r)) = (params.baseline.as_ref(), report.as_ref()) {
        println!("vs baseline {}:", base_path.display());
        println!(
            "  ppl: base {:.4} -> cand {:.4} ({:+.2}%)",
            r.base_ppl, r.cand_ppl, r.delta_ppl_pct
        );
        println!(
            "  KL(base||cand): mean {:.5}  median {:.5}  p99 {:.4}  max {:.4}",
            r.mean_kl, r.median_kl, r.p99_kl, r.max_kl
        );
        println!("  top-1 agreement: {:.2}%", r.top1_agree * 100.0);
        println!(
            "  routing: mean jaccard {:.4}, exact-set match {:.2}% over {} (layer, token) pairs",
            r.routing_mean_jaccard,
            r.routing_exact_match * 100.0,
            r.routing_pairs
        );
    }
    if gate_pass {
        println!("  gate: PASS");
    } else {
        println!("  gate: FAIL: {}", fail_reasons.join("; "));
    }

    if params.json {
        let value = match report {
            Some(ref r) => serde_json::json!({
                "n_pos": r.n_pos,
                "base_ppl": r.base_ppl,
                "cand_ppl": r.cand_ppl,
                "delta_ppl_pct": r.delta_ppl_pct,
                "mean_kl": r.mean_kl,
                "median_kl": r.median_kl,
                "p99_kl": r.p99_kl,
                "max_kl": r.max_kl,
                "top1_agree": r.top1_agree,
                "routing_mean_jaccard": r.routing_mean_jaccard,
                "routing_exact_match": r.routing_exact_match,
                "routing_pairs": r.routing_pairs,
                "ppl": cand_ppl,
                "mean_nll": mean_nll,
                "tokens": n_tokens,
                "positions": positions,
                "batch": batch,
                "top_k": eval_top_k,
                "eval_ms": eval_ms,
                "tok_per_s": tok_per_s,
                "gate_pass": gate_pass,
            }),
            None => serde_json::json!({
                "ppl": cand_ppl,
                "mean_nll": mean_nll,
                "tokens": n_tokens,
                "positions": positions,
                "batch": batch,
                "top_k": eval_top_k,
                "eval_ms": eval_ms,
                "tok_per_s": tok_per_s,
                "gate_pass": gate_pass,
            }),
        };
        println!("{}", value);
    }

    Ok(if gate_pass { 0 } else { 3 })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dump_path(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "oxide_eval_{}_{}_{}.oxev",
            tag,
            std::process::id(),
            nanos
        ))
    }

    #[test]
    fn log_softmax_matches_naive_f64() {
        let logits = [-1.0f32, 2.0, 0.5, 2.0, -3.5];
        let (max, lse, argmax) = log_softmax_stats(&logits);
        assert_eq!(argmax, 1);
        assert!((max - 2.0).abs() < 1e-6);
        let m = logits.iter().map(|&v| v as f64).fold(f64::NEG_INFINITY, f64::max);
        let naive = m + logits
            .iter()
            .map(|&v| ((v as f64) - m).exp())
            .sum::<f64>()
            .ln();
        assert!((lse as f64 - naive).abs() < 1e-5);
        let nan_stats = log_softmax_stats(&[]);
        assert_eq!(nan_stats.2, 0);
    }

    #[test]
    fn top_k_returns_largest_sorted_logprobs() {
        let logits = [0.1f32, 3.0, -2.0, 1.5, 0.7, -0.2];
        let (_, lse, _) = log_softmax_stats(&logits);
        let top = top_k_logprobs(&logits, lse, 3);
        assert_eq!(top.len(), 3);
        assert_eq!(top[0].0, 1);
        assert_eq!(top[1].0, 3);
        assert_eq!(top[2].0, 4);
        for pair in top.windows(2) {
            assert!(pair[0].1 >= pair[1].1);
        }
        let mut sum = 0.0f64;
        for &(id, logp) in &top {
            assert!(logp <= 0.0);
            assert!((logp - (logits[id as usize] - lse)).abs() < 1e-6);
            sum += logp as f64;
        }
        assert!(sum <= 0.0);
        assert_eq!(top_k_logprobs(&logits, lse, 0).len(), 0);
        assert_eq!(top_k_logprobs(&logits, lse, 99).len(), logits.len());
    }

    #[test]
    fn kl_topk_identical_and_close_to_exact() {
        let n = 64usize;
        let p: Vec<f32> = (0..n)
            .map(|i| -((i as f32) / 4.0) + 0.25 * ((i % 5) as f32))
            .collect();
        let q: Vec<f32> = (0..n)
            .map(|i| -((i as f32) / 4.5) + 0.2 * ((i % 3) as f32) - 0.05 * ((i % 7) as f32))
            .collect();
        let (_, lse_p, _) = log_softmax_stats(&p);
        let (_, lse_q, _) = log_softmax_stats(&q);

        let top_ident = top_k_logprobs(&p, lse_p, 16);
        let identical = kl_topk(&top_ident, &p, lse_p);
        assert!(identical < 1e-6, "identical KL too large: {identical}");

        let mut exact = 0.0f64;
        let max_p = p.iter().map(|&v| v as f64).fold(f64::NEG_INFINITY, f64::max);
        let max_q = q.iter().map(|&v| v as f64).fold(f64::NEG_INFINITY, f64::max);
        let exact_lse_p =
            max_p + p.iter().map(|&v| ((v as f64) - max_p).exp()).sum::<f64>().ln();
        let exact_lse_q =
            max_q + q.iter().map(|&v| ((v as f64) - max_q).exp()).sum::<f64>().ln();
        for i in 0..n {
            let lp = (p[i] as f64) - exact_lse_p;
            let lq = (q[i] as f64) - exact_lse_q;
            exact += lp.exp() * (lp - lq);
        }
        assert!(exact > 0.0);

        let top_full = top_k_logprobs(&p, lse_p, 64);
        let approx_full = kl_topk(&top_full, &q, lse_q);
        assert!(approx_full > 0.0);
        let rel_full = (approx_full - exact).abs() / exact;
        assert!(rel_full < 0.05, "K=64 relative error {rel_full} (exact {exact}, approx {approx_full})");

        let top16 = top_k_logprobs(&p, lse_p, 16);
        let approx16 = kl_topk(&top16, &q, lse_q);
        assert!(approx16 > 0.0);
        let rel16 = (approx16 - exact).abs() / exact;
        assert!(rel16 < 0.10, "K=16 relative error {rel16} (exact {exact}, approx {approx16})");
    }

    #[test]
    fn jaccard_edge_cases() {
        assert_eq!(jaccard(&[], &[]), 1.0);
        assert_eq!(jaccard(&[1, 2], &[]), 0.0);
        assert_eq!(jaccard(&[1, 2], &[1, 2]), 1.0);
        assert_eq!(jaccard(&[1, 1, 2], &[1, 2, 2]), 1.0);
        assert!((jaccard(&[1, 2], &[2, 3]) - 1.0 / 3.0).abs() < 1e-12);
        assert!((jaccard(&[1], &[1, 2]) - 0.5).abs() < 1e-12);
        assert_eq!(jaccard(&[1, 2], &[3, 4]), 0.0);
    }

    #[test]
    fn eval_dump_round_trip_and_truncation() {
        let mut routing = BTreeMap::new();
        routing.insert(1, vec![vec![1u16, 2], vec![]]);
        routing.insert(3, vec![vec![7]]);
        let dump = EvalDump {
            n_vocab: 128,
            top_k: 2,
            records: vec![
                PosRecord {
                    target: 5,
                    argmax: 5,
                    nll: 0.25,
                    top: vec![(5, -0.1), (9, -2.5)],
                },
                PosRecord {
                    target: 7,
                    argmax: 8,
                    nll: 1.5,
                    top: vec![(8, -0.5), (7, -1.5)],
                },
            ],
            routing,
        };
        let path = temp_dump_path("roundtrip");
        dump.write_to(&path).unwrap();
        let loaded = EvalDump::read_from(&path).unwrap();
        assert_eq!(loaded, dump);

        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();
        let err = EvalDump::read_from(&path);
        assert!(err.is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn compare_identical_dumps() {
        let mut routing = BTreeMap::new();
        routing.insert(0, vec![vec![1u16, 2], vec![3u16, 4], vec![5u16]]);
        routing.insert(1, vec![vec![9u16], vec![1u16, 6]]);
        let dump = EvalDump {
            n_vocab: 32,
            top_k: 2,
            records: vec![
                PosRecord {
                    target: 1,
                    argmax: 1,
                    nll: 0.4,
                    top: vec![(1, -0.4), (2, -1.1)],
                },
                PosRecord {
                    target: 2,
                    argmax: 3,
                    nll: 1.2,
                    top: vec![(3, -0.9), (2, -1.2)],
                },
                PosRecord {
                    target: 4,
                    argmax: 4,
                    nll: 0.7,
                    top: vec![(4, -0.5), (5, -2.0)],
                },
            ],
            routing,
        };
        let report = compare(&dump, &dump, &[0.0, 0.0, 0.0]);
        assert_eq!(report.n_pos, 3);
        assert_eq!(report.delta_ppl_pct, 0.0);
        assert_eq!(report.top1_agree, 1.0);
        assert_eq!(report.mean_kl, 0.0);
        assert_eq!(report.max_kl, 0.0);
        assert_eq!(report.routing_mean_jaccard, 1.0);
        assert_eq!(report.routing_exact_match, 1.0);
        assert_eq!(report.routing_pairs, 5);
    }
}
