mod bench;
mod cache;
mod cuda_moe;
mod engine;
mod eval;
mod gguf;
mod io;
mod moe_compute;
mod oxf;
mod profile;
mod quant;
mod server;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(name = "oxide-flash", version, about = "GGUF inspection and io_uring MoE streaming benchmark")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect GGUF metadata and MoE tensor layout
    Inspect {
        /// Path to the GGUF model file
        model: PathBuf,
    },
    /// Benchmark NVMe streaming of routed MoE experts
    Bench {
        /// Path to the GGUF model file
        model: PathBuf,
        /// Number of trailing layers to stream
        #[arg(long, default_value_t = 21)]
        layers: usize,
        /// Expert cache size in MiB
        #[arg(long, default_value_t = 256)]
        cache_mb: usize,
        /// Number of simulated tokens
        #[arg(long, default_value_t = 20)]
        steps: usize,
        /// Cache-aware router logit nudge
        #[arg(long, default_value_t = 0.15)]
        beta: f32,
    },
    /// Run real MoE inference through the ik_llama.cpp bridge
    Run {
        /// Path to the GGUF model file
        model: PathBuf,
        /// Prompt to evaluate
        #[arg(
            long,
            default_value = "Explain how an NVMe SSD works in 3 concise bullet points."
        )]
        prompt: String,
        /// Maximum number of tokens to generate
        #[arg(long, default_value_t = 64)]
        max_tokens: i32,
        /// Number of trailing layers whose experts stay on CPU
        #[arg(long, default_value_t = 21)]
        cpu_layers: u32,
        /// Expert cache size in MiB
        #[arg(long, default_value_t = 256)]
        cache_mb: usize,
        /// Cache-aware router logit nudge
        #[arg(long, default_value_t = 0.0)]
        beta: f32,
        /// Scale-invariant relative router nudge (fraction of k-th expert probability, works across any expert count)
        #[arg(long, default_value_t = 0.0)]
        beta_rel: f32,
        /// Number of CPU threads
        #[arg(long, default_value_t = 6)]
        threads: i32,
        /// Context size
        #[arg(long, default_value_t = 1024)]
        n_ctx: i32,
        /// Stream experts from SSD via mmap (use_mmap + defer_experts)
        #[arg(long, default_value_t = false)]
        ssd_stream: bool,
        /// Explicitly MADV_DONTNEED LRU-evicted expert pages (requires --ssd-stream)
        #[arg(long, default_value_t = false)]
        madvise_evict: bool,
        /// Prefetch layer L+1 experts with MADV_WILLNEED (requires --ssd-stream)
        #[arg(long, default_value_t = false)]
        prefetch: bool,
        /// Print expert co-activation profile summary
        #[arg(long, default_value_t = false)]
        profile: bool,
        /// Save the co-activation profile (permutations + traces) to PATH
        #[arg(long, value_name = "PATH")]
        save_profile: Option<PathBuf>,
        /// Stream overflow MoE layers directly from a packed .oxf file using pure-Rust AVX2+FMA compute
        #[arg(long, value_name = "PATH")]
        oxf: Option<PathBuf>,
        /// Automatically pack/detect a .oxf file for MoE models
        #[arg(long, default_value_t = false)]
        auto_pack: bool,
        /// Cache-Aware Elastic Top-K: drop SSD-miss tail experts with normalized weight below this threshold (0 = off)
        #[arg(long, default_value_t = 0.0)]
        drop_miss_weight: f32,
        /// Tier-1 GPU VRAM expert cache budget in MiB or 'auto' (0 = pure-Rust CPU AVX2)
        #[arg(long, default_value = "0")]
        vram_cache_mb: engine::VramCacheBudget,
        /// Pre-warm Tier-1 VRAM and Tier-2 RAM caches at startup using a co-activation profile (.prof)
        #[arg(long, value_name = "PATH")]
        prewarm_profile: Option<PathBuf>,
        /// Native MTP speculative drafting depth (0 = off, 1..4 = draft N tokens via NextN layer)
        #[arg(long, default_value_t = 0)]
        mtp_drafts: i32,
        /// Zero-VRAM prompt-lookup (n-gram) speculative drafting depth (0 = off, 1..8)
        #[arg(long, default_value_t = 0)]
        prompt_lookup: i32,
        /// Optional tiny draft GGUF model for lossless speculative decoding (e.g. Qwen3-0.6B)
        #[arg(long, value_name = "PATH")]
        draft_model: Option<PathBuf>,
        /// Max tokens drafted per speculative step when --draft-model is set (1..12)
        #[arg(long, default_value_t = 5)]
        draft_max: i32,
        /// Path to a GGUF LoRA adapter to apply with scale 1.0
        #[arg(long, value_name = "PATH")]
        lora: Option<PathBuf>,
        /// KV cache quantization type (f16, q8_0, q4_0, q4_1, q5_0, q5_1, iq4_nl)
        #[arg(long, default_value = "f16")]
        kv_type: String,
        /// Load a previously saved KV + DeltaNet session file (.oxs) before generating
        #[arg(long, value_name = "PATH")]
        load_session: Option<PathBuf>,
        /// Save KV + DeltaNet session state to a file (.oxs) after generating
        #[arg(long, value_name = "PATH")]
        save_session: Option<PathBuf>,
    },
    /// Teacher-forced quality gate (KL / PPL / routing agreement) against a baseline dump
    Eval {
        /// Path to the GGUF model file
        model: PathBuf,
        /// Path to the text file to evaluate
        #[arg(long, value_name = "PATH")]
        text_file: PathBuf,
        /// Maximum number of tokens to evaluate
        #[arg(long, default_value_t = 512)]
        max_tokens: i32,
        /// Decode batch size
        #[arg(long, default_value_t = 32)]
        batch: i32,
        /// Number of top logprobs stored per position
        #[arg(long, default_value_t = 32)]
        top_k: u32,
        /// Write evaluation dump (.oxev) to PATH
        #[arg(long, value_name = "PATH")]
        out: Option<PathBuf>,
        /// Baseline evaluation dump (.oxev) to compare against
        #[arg(long, value_name = "PATH")]
        baseline: Option<PathBuf>,
        /// Fail if mean KL divergence exceeds this threshold
        #[arg(long)]
        max_mean_kl: Option<f64>,
        /// Fail if top-1 agreement falls below this threshold
        #[arg(long)]
        min_top1: Option<f64>,
        /// Print a final line of JSON with comparison metrics
        #[arg(long, default_value_t = false)]
        json: bool,
        /// Number of trailing layers whose experts stay on CPU
        #[arg(long, default_value_t = 21)]
        cpu_layers: u32,
        /// Expert cache size in MiB
        #[arg(long, default_value_t = 256)]
        cache_mb: usize,
        /// Cache-aware router logit nudge
        #[arg(long, default_value_t = 0.0)]
        beta: f32,
        /// Scale-invariant relative router nudge (fraction of k-th expert probability, works across any expert count)
        #[arg(long, default_value_t = 0.0)]
        beta_rel: f32,
        /// Number of CPU threads
        #[arg(long, default_value_t = 6)]
        threads: i32,
        /// Context size (0 = max_tokens + 16)
        #[arg(long, default_value_t = 0)]
        n_ctx: i32,
        /// Stream overflow MoE layers directly from a packed .oxf file using pure-Rust AVX2+FMA compute
        #[arg(long, value_name = "PATH")]
        oxf: Option<PathBuf>,
        /// Automatically pack/detect a .oxf file for MoE models
        #[arg(long, default_value_t = false)]
        auto_pack: bool,
        /// Cache-Aware Elastic Top-K: drop SSD-miss tail experts with normalized weight below this threshold (0 = off)
        #[arg(long, default_value_t = 0.0)]
        drop_miss_weight: f32,
        /// Tier-1 GPU VRAM expert cache budget in MiB or 'auto' (0 = pure-Rust CPU AVX2)
        #[arg(long, default_value = "0")]
        vram_cache_mb: engine::VramCacheBudget,
        /// Pre-warm Tier-1 VRAM and Tier-2 RAM caches at startup using a co-activation profile (.prof)
        #[arg(long, value_name = "PATH")]
        prewarm_profile: Option<PathBuf>,
        /// Path to a GGUF LoRA adapter to apply with scale 1.0
        #[arg(long, value_name = "PATH")]
        lora: Option<PathBuf>,
        /// KV cache quantization type (f16, q8_0, q4_0, q4_1, q5_0, q5_1, iq4_nl)
        #[arg(long, default_value = "f16")]
        kv_type: String,
    },
    /// Serve an OpenAI-compatible HTTP API and embedded web chat UI
    Serve {
        /// Path to the GGUF model file
        model: PathBuf,
        /// Bind address
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Bind port
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Stream overflow MoE layers directly from a packed .oxf file using pure-Rust AVX2+FMA compute
        #[arg(long, value_name = "PATH")]
        oxf: Option<PathBuf>,
        /// Disable automatic .oxf packing/detection for MoE models
        #[arg(long, default_value_t = false)]
        no_auto_pack: bool,
        /// Disable automatic saving of a live expert frequency profile (.prof) on serve shutdown
        #[arg(long, default_value_t = false)]
        no_auto_profile: bool,
        /// Path to a GGUF LoRA adapter to apply with scale 1.0
        #[arg(long, value_name = "PATH")]
        lora: Option<PathBuf>,
        /// Pre-warm Tier-1 VRAM and Tier-2 RAM caches at startup using a co-activation profile (.prof)
        #[arg(long, value_name = "PATH")]
        prewarm_profile: Option<PathBuf>,
        /// Tier-1 GPU VRAM expert cache budget in MiB or 'auto' (0 = pure-Rust CPU AVX2)
        #[arg(long, default_value = "0")]
        vram_cache_mb: engine::VramCacheBudget,
        /// Expert cache size in MiB
        #[arg(long, default_value_t = 256)]
        cache_mb: usize,
        /// Cache-aware router logit nudge
        #[arg(long, default_value_t = 0.0)]
        beta: f32,
        /// Scale-invariant relative router nudge (fraction of k-th expert probability, works across any expert count)
        #[arg(long, default_value_t = 0.0)]
        beta_rel: f32,
        /// Cache-Aware Elastic Top-K: drop SSD-miss tail experts with normalized weight below this threshold (0 = off)
        #[arg(long, default_value_t = 0.0)]
        drop_miss_weight: f32,
        /// Number of CPU threads
        #[arg(long, default_value_t = 6)]
        threads: i32,
        /// Context size
        #[arg(long, default_value_t = 4096)]
        n_ctx: i32,
        /// Number of trailing layers whose experts stay on CPU
        #[arg(long, default_value_t = 21)]
        cpu_layers: u32,
        /// KV cache quantization type (f16, q8_0, q4_0, q4_1, q5_0, q5_1, iq4_nl)
        #[arg(long, default_value = "f16")]
        kv_type: String,
        /// Native MTP speculative drafting depth (0 = off, 1..4 = draft N tokens via NextN layer)
        #[arg(long, default_value_t = 0)]
        mtp_drafts: i32,
        /// Zero-VRAM prompt-lookup (n-gram) speculative drafting depth (0 = off, 1..8)
        #[arg(long, default_value_t = 0)]
        prompt_lookup: i32,
        /// Optional tiny draft GGUF model for lossless speculative decoding (e.g. Qwen3-0.6B)
        #[arg(long, value_name = "PATH")]
        draft_model: Option<PathBuf>,
        /// Max tokens drafted per speculative step when --draft-model is set (1..12)
        #[arg(long, default_value_t = 5)]
        draft_max: i32,
        /// Directory for NVMe KV + DeltaNet session checkpoints (/v1/sessions/* endpoints)
        #[arg(long, value_name = "DIR")]
        session_dir: Option<PathBuf>,
    },
    /// Pack routed experts into a page-aligned .oxf file
    Pack {
        /// Path to the GGUF model file
        model: PathBuf,
        /// Output .oxf path
        #[arg(long)]
        out: PathBuf,
        /// Optional co-activation profile (.prof) used to order experts
        #[arg(long)]
        profile_file: Option<PathBuf>,
        /// Number of trailing layers to pack
        #[arg(long, default_value_t = 21)]
        layers: usize,
        /// Requantize cold experts to this type (iq3_s, q3_k, q2_k, iq2_s)
        #[arg(long, value_name = "TYPE")]
        cold_quant: Option<oxf::ColdQuant>,
        /// Cumulative router mass fraction kept native per profiled layer
        #[arg(long, default_value_t = 0.80)]
        hot_mass_frac: f64,
        /// Keep this many leading model layers entirely native
        #[arg(long, default_value_t = 4)]
        native_first_layers: u32,
        /// Also requantize ffn_down projections of cold experts
        #[arg(long, default_value_t = false)]
        quantize_down: bool,
    },
    /// Head-to-head GGUF vs packed .oxf io_uring O_DIRECT benchmark
    BenchOxf {
        /// Path to the GGUF model file
        model: PathBuf,
        /// Path to the packed .oxf file
        oxf: PathBuf,
        /// Optional co-activation profile (.prof) with real replay traces
        #[arg(long)]
        profile_file: Option<PathBuf>,
        /// Expert cache size in MiB
        #[arg(long, default_value_t = 256)]
        cache_mb: usize,
        /// Number of simulated tokens
        #[arg(long, default_value_t = 40)]
        steps: usize,
        /// Cache-aware router logit nudge
        #[arg(long, default_value_t = 0.015)]
        beta: f32,
    },
    /// Pure-Rust bit-exact SwiGLU MoE forward benchmark over packed .oxf experts
    BenchMoe {
        /// Path to the GGUF model file
        model: PathBuf,
        /// Path to the packed .oxf file
        oxf: PathBuf,
        /// Optional co-activation profile (.prof) with real replay traces
        #[arg(long)]
        profile_file: Option<PathBuf>,
        /// Expert cache size in MiB
        #[arg(long, default_value_t = 256)]
        cache_mb: usize,
        /// Number of tokens to benchmark
        #[arg(long, default_value_t = 20)]
        steps: usize,
        /// Number of compute worker threads
        #[arg(long, default_value_t = 6)]
        threads: usize,
        /// Cache-aware router logit nudge (synthetic workload)
        #[arg(long, default_value_t = 0.015)]
        beta: f32,
        /// Disable pipelined double-buffered I/O (serial A/B baseline)
        #[arg(long, default_value_t = false)]
        no_pipeline: bool,
    },
}

fn inspect(path: &PathBuf) -> Result<()> {
    let model = gguf::load(path).with_context(|| format!("failed to load {}", path.display()))?;
    let info = &model.info;
    const MIB: f64 = 1024.0 * 1024.0;

    println!("GGUF file: {}", path.display());
    println!("  version: {}", info.version);
    println!("  architecture: {}", info.arch);
    println!("  metadata entries: {}", info.metadata_count);
    println!(
        "  file size: {} bytes ({:.2} MiB)",
        info.file_size,
        info.file_size as f64 / MIB
    );
    println!(
        "  data offset: {} bytes (alignment {})",
        info.data_offset, info.alignment
    );
    println!("  layer count (block_count): {}", info.block_count);
    println!("  embedding length: {}", info.embedding_length);
    println!(
        "  expert count: {}, experts used per token: {}",
        info.expert_count, info.expert_used_count
    );
    println!("  tensor count: {}", info.tensor_count);
    if info.split_count > 1 {
        println!(
            "  shards: {} loaded / {} declared",
            model.shard_paths.len(),
            info.split_count
        );
    }
    if let Some(value) = model.metadata.get("general.name") {
        if let Some(name) = value.as_str_for_display() {
            println!("  general.name: {name}");
        }
    }
    if let Some(t) = model.tensors.first() {
        println!(
            "  first tensor: {} ({:?}, ttype {}, {} bytes)",
            t.name, t.dims, t.ttype, t.byte_size
        );
    }
    println!(
        "  embed bytes: {} ({:.2} MiB)",
        info.embed_bytes,
        info.embed_bytes as f64 / MIB
    );
    println!(
        "  shared bytes: {} ({:.2} MiB)",
        info.shared_bytes,
        info.shared_bytes as f64 / MIB
    );
    println!(
        "  routed expert bytes: {} ({:.2} MiB)",
        info.routed_expert_bytes,
        info.routed_expert_bytes as f64 / MIB
    );
    println!("  expert-indexed layers: {}", model.experts.layer_count());

    match model.experts.expert_slices(0, 0) {
        Some(s) => {
            println!("  sample layer 0 expert 0 slices:");
            println!("    gate: offset {}, len {} bytes", s.gate.offset, s.gate.len);
            println!("    up:   offset {}, len {} bytes", s.up.offset, s.up.len);
            println!(
                "    down: offset {}, len {} bytes",
                s.down.offset, s.down.len
            );
            println!("    total: {} bytes", s.total_len());
        }
        None => println!("  sample layer 0 expert 0 slices: not available"),
    }

    Ok(())
}

fn default_oxf_path(model: &Path) -> PathBuf {
    let file_name = model
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.gguf");
    let mut stem = file_name.to_string();
    if stem.to_ascii_lowercase().ends_with(".gguf") {
        stem.truncate(stem.len() - 5);
    }
    if let Some(idx) = stem.rfind("-00001-of-") {
        let suffix = &stem[idx + "-00001-of-".len()..];
        if !suffix.is_empty() && suffix.chars().all(|c| c.is_ascii_digit()) {
            stem.truncate(idx);
        }
    }
    model.with_file_name(format!("{stem}.oxf"))
}

fn resolve_prewarm_profile(
    model: &Path,
    oxf: Option<&Path>,
    explicit: Option<PathBuf>,
) -> Option<PathBuf> {
    if explicit.is_some() {
        return explicit;
    }
    if let Some(oxf_path) = oxf {
        let candidate = oxf_path.with_extension("prof");
        if candidate.is_file() {
            println!(
                "oxide-flash: auto-detected prewarm profile at {}",
                candidate.display()
            );
            return Some(candidate);
        }
    }
    let model_candidate = default_oxf_path(model).with_extension("prof");
    if model_candidate.is_file() {
        println!(
            "oxide-flash: auto-detected prewarm profile at {}",
            model_candidate.display()
        );
        return Some(model_candidate);
    }
    None
}

fn resolve_or_auto_pack_oxf(
    model: &Path,
    explicit_oxf: Option<PathBuf>,
    allow_auto_pack: bool,
) -> Result<Option<PathBuf>> {
    if let Some(p) = explicit_oxf {
        return Ok(Some(p));
    }
    if !allow_auto_pack {
        return Ok(None);
    }
    let gguf_model =
        gguf::load(model).with_context(|| format!("failed to load {}", model.display()))?;
    if gguf_model.info.expert_count == 0 {
        return Ok(None);
    }
    let candidate = default_oxf_path(model);
    if candidate.is_file() {
        println!(
            "oxide-flash: auto-detected packed .oxf at {}",
            candidate.display()
        );
        return Ok(Some(candidate));
    }
    println!(
        "oxide-flash: auto-packing all MoE layers into {} (pass --no-auto-pack to skip)...",
        candidate.display()
    );
    let layers = gguf_model.info.block_count as usize;
    let _stats = oxf::pack_oxf(&gguf_model, model, &candidate, layers, None)?;
    Ok(Some(candidate))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Inspect { model } => inspect(&model),
        Commands::Bench {
            model,
            layers,
            cache_mb,
            steps,
            beta,
        } => {
            let gguf_model = gguf::load(&model)
                .with_context(|| format!("failed to load {}", model.display()))?;
            bench::run_bench(&gguf_model, &model, layers, cache_mb, steps, beta)
        }
        Commands::Run {
            model,
            prompt,
            max_tokens,
            cpu_layers,
            cache_mb,
            beta,
            beta_rel,
            threads,
            n_ctx,
            ssd_stream,
            madvise_evict,
            prefetch,
            profile,
            save_profile,
            oxf,
            auto_pack,
            drop_miss_weight,
            vram_cache_mb,
            prewarm_profile,
            mtp_drafts,
            prompt_lookup,
            draft_model,
            draft_max,
            lora,
            kv_type,
            load_session,
            save_session,
        } => {
            let oxf = resolve_or_auto_pack_oxf(&model, oxf, auto_pack)?;
            let params = engine::InferenceParams {
                prompt,
                max_tokens,
                cpu_layers,
                cache_mb,
                beta,
                beta_rel,
                threads,
                n_ctx,
                ssd_stream,
                madvise_evict,
                prefetch,
                profile,
                save_profile,
                oxf,
                drop_miss_weight,
                vram_cache_mb,
                prewarm_profile,
                mtp_drafts,
                prompt_lookup,
                draft_model,
                draft_max,
                lora,
                kv_type,
                load_session,
                save_session,
            };
            engine::run_inference(&model, &params)
        }
        Commands::Eval {
            model,
            text_file,
            max_tokens,
            batch,
            top_k,
            out,
            baseline,
            max_mean_kl,
            min_top1,
            json,
            cpu_layers,
            cache_mb,
            beta,
            beta_rel,
            threads,
            n_ctx,
            oxf,
            auto_pack,
            drop_miss_weight,
            vram_cache_mb,
            prewarm_profile,
            lora,
            kv_type,
        } => {
            let oxf = resolve_or_auto_pack_oxf(&model, oxf, auto_pack)?;
            let params = eval::EvalParams {
                text_file,
                max_tokens,
                batch,
                top_k,
                out,
                baseline,
                max_mean_kl,
                min_top1,
                json,
                cpu_layers,
                cache_mb,
                beta,
                beta_rel,
                threads,
                n_ctx,
                oxf,
                drop_miss_weight,
                vram_cache_mb,
                prewarm_profile,
                lora,
                kv_type,
            };
            let code = eval::run_eval(&model, &params)?;
            if code != 0 {
                std::process::exit(code);
            }
            Ok(())
        }
        Commands::Serve {
            model,
            host,
            port,
            oxf,
            no_auto_pack,
            no_auto_profile,
            lora,
            prewarm_profile,
            vram_cache_mb,
            cache_mb,
            beta,
            beta_rel,
            drop_miss_weight,
            threads,
            n_ctx,
            cpu_layers,
            kv_type,
            mtp_drafts,
            prompt_lookup,
            draft_model,
            draft_max,
            session_dir,
        } => {
            let oxf = resolve_or_auto_pack_oxf(&model, oxf, !no_auto_pack)?;
            let prewarm_profile = resolve_prewarm_profile(&model, oxf.as_deref(), prewarm_profile);
            let save_profile = if !no_auto_profile && prewarm_profile.is_none() {
                oxf.as_ref().map(|path| path.with_extension("prof"))
            } else {
                None
            };
            let run_params = engine::RunParams {
                cpu_layers,
                cache_mb,
                beta,
                beta_rel,
                threads,
                n_ctx,
                ssd_stream: false,
                madvise_evict: false,
                prefetch: false,
                profile: false,
                save_profile,
                oxf,
                drop_miss_weight,
                vram_cache_mb,
                prewarm_profile,
                mtp_drafts,
                prompt_lookup,
                draft_model,
                draft_max,
                lora,
                kv_type,
            };
            server::serve(&model, &run_params, &host, port, session_dir)
        }
        Commands::Pack {
            model,
            out,
            profile_file,
            layers,
            cold_quant,
            hot_mass_frac,
            native_first_layers,
            quantize_down,
        } => pack(
            &model,
            &out,
            profile_file.as_deref(),
            layers,
            cold_quant,
            hot_mass_frac,
            native_first_layers,
            quantize_down,
        ),
        Commands::BenchOxf {
            model,
            oxf,
            profile_file,
            cache_mb,
            steps,
            beta,
        } => {
            let gguf_model = gguf::load(&model)
                .with_context(|| format!("failed to load {}", model.display()))?;
            bench::run_bench_oxf(
                &gguf_model,
                &model,
                &oxf,
                profile_file.as_deref(),
                cache_mb,
                steps,
                beta,
            )
        }
        Commands::BenchMoe {
            model,
            oxf,
            profile_file,
            cache_mb,
            steps,
            threads,
            beta,
            no_pipeline,
        } => {
            let gguf_model = gguf::load(&model)
                .with_context(|| format!("failed to load {}", model.display()))?;
            moe_compute::run_bench_moe(
                &gguf_model,
                &oxf,
                profile_file.as_deref(),
                cache_mb,
                steps,
                threads,
                beta,
                !no_pipeline,
            )
        }
    }
}

fn pack(
    model_path: &PathBuf,
    out_path: &PathBuf,
    profile_path: Option<&std::path::Path>,
    layers: usize,
    cold_quant: Option<oxf::ColdQuant>,
    hot_mass_frac: f64,
    native_first_layers: u32,
    quantize_down: bool,
) -> Result<()> {
    let model = gguf::load(model_path)
        .with_context(|| format!("failed to load {}", model_path.display()))?;
    let saved = match profile_path {
        Some(path) => Some(
            profile::load_profile(path)
                .with_context(|| format!("failed to load profile {}", path.display()))?,
        ),
        None => None,
    };
    let policy = oxf::PackPolicy {
        cold_quant,
        hot_mass_frac,
        native_first_layers,
        quantize_down,
    };
    let stats =
        oxf::pack_oxf_with_policy(&model, model_path, out_path, layers, saved.as_ref(), &policy)?;
    println!("oxide-flash pack");
    println!("  model: {}", model_path.display());
    println!("  out:   {}", out_path.display());
    println!(
        "  layers: {}..{} ({} layers), experts packed: {}",
        stats.first_layer,
        stats.first_layer + stats.num_layers,
        stats.num_layers,
        stats.experts
    );
    println!(
        "  bytes written: {} ({:.2} MiB) in {:.3} s ({:.1} MB/s)",
        stats.bytes_written,
        stats.bytes_written as f64 / (1024.0 * 1024.0),
        stats.elapsed.as_secs_f64(),
        stats.mb_per_sec
    );
    if let Some(path) = profile_path {
        println!("  profile: {}", path.display());
    }
    if let Some(report) = &stats.report {
        println!("{}", report.format_summary());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::default_oxf_path;
    use std::path::PathBuf;

    #[test]
    fn default_oxf_path_normal_gguf() {
        assert_eq!(
            default_oxf_path(&PathBuf::from("/models/foo.gguf")),
            PathBuf::from("/models/foo.oxf")
        );
    }

    #[test]
    fn default_oxf_path_split_gguf() {
        assert_eq!(
            default_oxf_path(&PathBuf::from(
                "/models/Qwen3-30B-A3B-00001-of-00002.gguf"
            )),
            PathBuf::from("/models/Qwen3-30B-A3B.oxf")
        );
    }

    #[test]
    fn default_oxf_path_uppercase_extension() {
        assert_eq!(
            default_oxf_path(&PathBuf::from("/models/Foo.GGUF")),
            PathBuf::from("/models/Foo.oxf")
        );
    }
}
