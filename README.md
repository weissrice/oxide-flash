# oxide-flash

[![CI](https://github.com/weissrice/oxide-flash/actions/workflows/ci.yml/badge.svg)](https://github.com/weissrice/oxide-flash/actions/workflows/ci.yml)

**Run 16B–35B+ Mixture-of-Experts LLMs at 128K–256K context on a 6 GB VRAM / 8 GB RAM Linux laptop or an Apple Silicon Mac by streaming experts straight from NVMe.**

oxide-flash keeps attention, shared weights, KV cache, and hot experts in RAM/VRAM while streaming only the cold routed experts from a packed `.oxf` file — `io_uring` + `O_DIRECT` on Linux, `F_NOCACHE` + `pread` on macOS. No OS page cache thrash, no dense-model VRAM requirements.

## What's New in v0.9.0

- **Profile-Guided Mixed-Precision `.oxf` v2 (`pack --cold-quant`)** — keep hot experts (selected by cumulative router probability mass via Profile v2) and leading layers at native precision while offline-requantizing cold expert `gate`/`up` matrices (`--cold-quant q2_k|iq2_s|q3_k|iq3_s`, keeping `ffn_down` native by default):
  - Backward-compatible with `.oxf` v1 (28-byte slots); v2 adds 32-byte slots with per-expert quantization metadata, strict validation, and a detailed packing report.
  - Per-expert mixed-precision dispatch across both custom CUDA DP4A kernels (single-token and 32-token batched, with union shared-memory table loading and zero-alloc launch scratch) and the AVX2 CPU thread pool (RowParallel + ExpertParallel), preserving the uniform fast path on native layers.
- **Same-Layer I/O + Compute Overlap** — submits async `io_uring` `O_DIRECT` reads for missing cold experts first, then executes already-resident VRAM/RAM experts concurrently while NVMe DMA is in flight.
  - Verified on `Qwen3.6-35B-A3B` (`--beta 0`, 160 tok, prewarmed): decode **`9.6 → 10.5 tok/s` (`+9.4%`)**, exposed I/O stall **`7,461 → 4,901 ms` (`-34.3%`)**, I/O overlap **`43.1% → 59.3%`** with zero quality impact.
- **Teacher-Forced Quality Gate (`oxide-flash eval`) & Deterministic GPU Cache** — measure exact perplexity, top-K KL divergence (`mean`/`median`/`p99`/`max`), top-1 agreement, and per-layer routing Jaccard/exact-set match against a baseline `.oxev` dump (with deterministic `(layer, expert)` prewarm/eviction tie-breaking achieving `0.00000` KL across identical runs).
- **Verified `Qwen3.6-35B-A3B` A/B (`UD-IQ4_XS`, 40 layers, `--vram-cache-mb 2200 --cache-mb 256`, 160 tok greedy):**

  | Variant | Prefill | Decode | I/O Stall | Disk (`.oxf`) | `eval` (256 tok vs Native) |
  | --- | --- | --- | --- | --- | --- |
  | Native v1 (`--beta 0`) | 12.3 tok/s | 9.8 tok/s | 5,893 ms | 14.12 GiB | baseline (`PPL 9.54`) |
  | Mixed v2 `Q2_K` (`--beta 0`, 80% hot mass) | **15.7 tok/s (+27.6%)** | **10.9 tok/s (+11.2%)** | **3,776 ms (-35.9%)** | **12.64 GiB (-10.5%)** | `PPL 10.71` (`+12.3%`, `KL 0.0458`, `top-1 87.5%`) |
  | Native v1 (`--beta-rel 0.25 --drop-miss-weight 0.03`) | 14.0 tok/s | 10.8 tok/s | 4,288 ms | 14.12 GiB | — |
  | Mixed v2 `Q2_K` (`--beta-rel 0.25 --drop-miss-weight 0.03`) | **15.1 tok/s (+7.9%)** | **12.5 tok/s (+15.7%)** | **2,988 ms (-30.3%)** | **12.64 GiB (-10.5%)** | — |

  Note: `Q2_K` cold requantization from an already-quantized 3/4-bit GGUF trades `+12.3%` PPL for `+11–16%` decode speed and `-10.5%` disk; use `--cold-quant iq3_s` / `q3_k` or higher `--hot-mass-frac` (e.g. `0.85–0.90`) for tighter quality preservation.

## What's New in v0.8.2

- **NVMe KV + Gated DeltaNet Session Checkpointing** — persist and restore full attention KV + recurrent DeltaNet state directly on NVMe so resuming or switching long chats skips re-prefilling:
  - CLI (`run`): `--save-session <PATH>` and `--load-session <PATH>` with pure-append prefix reuse.
  - HTTP (`serve --session-dir <DIR>`): `GET /v1/sessions`, `POST /v1/sessions/save`, `POST /v1/sessions/load`, and `DELETE /v1/sessions/<name>` (strict sanitized session names).
  - Verified on `Tenet-16B` (`q4_0` KV, 1,803-token buried-fact prompt): saved `72.7 MiB` in `56.6 ms`, restored in `60.3 ms`, cutting prefill from `12.39 s` → `1.16 s` incl. load (**10.7× faster resume**) with exact recall.
- **Adaptive `--draft-model` Auto-Disable** — when `--draft-model` is enabled and rolling 8-round draft acceptance drops below `30%`, drafting automatically disables for the rest of the turn while keeping `draft_last_tokens` synchronized for multi-turn `serve` sessions. Cut worst-case prose slowdowns in half (`Tenet-16B`: `16.2 → 27.4 tok/s`, `Qwen4-35B`: `8.7 → 13.5 tok/s`).

## What's New in v0.8.1 — correctness fix (please upgrade)

- **Fixed lossy speculative decoding.** On a rejected draft, `--draft-model` (greedy and sampled) and sampled `--prompt-lookup` restored the target's recurrent/KV state one step too far, which left the *rejected* token in the model's state. Output quietly got worse (and in v0.7.0 it could turn into garbage). Rollback now restores exactly `[cur, accepted drafts]` and replays when the checkpoint needs it.
- **Retracted the v0.7.0 draft-model speedups.** The +19% / +25% numbers below were measured on corrupted output. Re-measured with the fix (RTX 4050, 200 tok):

  | Model | Prompt | No draft | `--draft-model` |
  | --- | --- | --- | --- |
  | Tenet-16B | code | **31.1 tok/s** | 23.5 tok/s |
  | Tenet-16B | prose | **32.7 tok/s** | 16.2 tok/s |
  | Qwen4-35B | code | 15.1 tok/s | **16.4 tok/s** |
  | Qwen4-35B | prose | **18.3 tok/s** | 8.7 tok/s |

  Honest acceptance is 12–40%, so `--draft-model` is usually a net loss right now. Leave it off unless you've measured a win on your workload.

## What's New in v0.8.0

- **Zero-Replay Draft-Model Speculative Rollback** — `oxide_draft_generate` now tracks the exact prefix length decoded into `draft_ctx`, letting `oxide_draft_restore_and_sync` skip checkpoint restore and full token replay whenever the target accepts `k_draft` or `k_draft - 1` tokens (discarding the checkpoint and appending at most 1 token instead of replaying `1 + n_acc` tokens on every round).
- **Leaner Draft Checkpoint Memory (`GPU_FALLBACK`)** — `draft_ctx` now initializes recurrent-state checkpoints with `LLAMA_SPEC_CKPT_GPU_FALLBACK` (single shadow copy, ~19 MiB) instead of allocating unused multi-step `PER_STEP` buffers, freeing extra VRAM on 6 GB GPUs.

## What's New in v0.7.0

- **True Lossless Draft-Model Speculative Decoding (`--draft-model <PATH> --draft-max <N>`)** — pair any target MoE with a tiny GPU-resident draft GGUF (e.g. `Qwen3.5-0.8B-Q4_K_M`, ~530 MB) to draft 4–6 tokens and verify them in a single batched MoE forward pass, amortizing NVMe misses across multiple tokens with greedy and sampled rejection verification (**lossless only as of v0.8.1**) (including full Gated DeltaNet recurrent-state checkpoint rollback on both target and draft models).
  - ~~Verified +19% / +25% speedups~~ — **retracted in v0.8.1**: these were measured on corrupted output caused by a rollback bug. See v0.8.1 above.
- **Parallel `io_uring` `ReadFixed` + `Read` Batching** — VRAM-promoted misses and host-RAM misses in the same MoE layer now submit in a single parallel `io_uring` burst instead of blocking sequentially (~17% lower `.oxf` I/O stall time).
- **Dynamic Draft VRAM Auto-Budgeting** — `--vram-cache-mb auto` loads the draft model first and dynamically scales checkpoint headroom with `--draft-max` so 6 GB GPUs never OOM.

## What's New in v0.6.0

- **Lossless speculative decoding everywhere** — `--prompt-lookup N` now works at `temperature > 0` via rejection sampling that preserves the target distribution exactly, and `--seed` makes sampled output deterministic and reproducible.
- **Complete OpenAI API surface** — `stop` sequences, `POST /v1/completions`, `tools` / `tool_calls`, and `GET /metrics` JSON telemetry.
- **Zero-config `serve`** — auto-calibrating `.prof` pre-warming on startup plus graceful `SIGINT` / `SIGTERM` shutdown that saves the live `.prof` before exiting.
- **Three prebuilt tarballs** — `x86_64-linux-cuda`, `x86_64-linux-cpu`, and `aarch64-macos-metal`.

## Verified Benchmarks

Hardware: AMD Ryzen 5 7535HS, 7.0 GiB usable RAM, NVIDIA RTX 4050 Laptop 6 GB VRAM, Gen4 NVMe, CachyOS Linux.

| Model | Quantization / sizes | Context | Speed | VRAM expert hit rate | Host RAM |
| --- | --- | --- | --- | --- | --- |
| Qwen4-35B-A3B | AD-IQ3_S, 31.1 GB GGUF / 16.4 GB `.oxf` | 128K, `q4_0` KV | **20.9 tok/s** | 83.7% | ~2.1 GiB |
| Tenet-Qwen3.6-16B-A3B | IQ3_M, 7.06 GiB GGUF / 5.85 GiB `.oxf` | 256K native, `q4_0` KV | **29.5 tok/s** | 88.4% | ~1.9 GiB |
| Tenet-Qwen3.6-16B-A3B | IQ3_M | 4K, warm cache | **up to 48.4 tok/s** | — | — |

## How It Works

- **Page-aligned `.oxf` packed expert format** — 4 KiB aligned contiguous gate/up/down slabs per expert, with optional activation-profile clustering to place co-activated experts next to each other on disk.
- **Pure-Rust `io_uring` + `O_DIRECT` + `ReadFixed` zero-copy NVMe streaming on Linux; `F_NOCACHE` + `pread` on macOS** — registers CUDA pinned staging buffers with `io_uring_register_buffers` (with automatic `ulimit -l` fallback) so cold experts DMA straight from NVMe into CUDA pinned memory with zero OS page cache thrash.
- **Dual-stream CUDA H2D/compute overlap** — a 2-slot pinned staging ring keeps host→device transfers running on `copy_stream` while DP4A MoE kernels compute on `stream`.
- **Shallow-favoring router-weighted 3-tier TinyLFU cache** — weights VRAM admission priority by normalized router importance × shallow-layer bias with `--vram-cache-mb auto` sizing.
- **Zero-training next-layer router lookahead prefetching** — uses layer $L$'s hidden state and layer $L+1$'s tiny router weights to prefetch layer $L+1$'s cold experts asynchronously with zero quality loss.
- **Zero-VRAM prompt-lookup speculative decoding (`--prompt-lookup N`)** — lossless n-gram drafting + batched target verification using 0 MB extra VRAM (ideal for coding/editing/long-context).
- **32-token expert-grouped batched prefill + custom multi-arch CUDA DP4A MoE kernels** — `sm_75`–`sm_120` plus PTX, 0 register spills across all 11 formats; pure-Rust **AVX2 (x86_64)** and **complete 11/11 ARM NEON (Apple Silicon / aarch64)** CPU kernels.
- **Elastic Top-K (`--drop-miss-weight`) & scale-invariant cache-aware routing (`--beta-rel`)** — trades a small amount of routing quality for fewer cold NVMe misses.
- **Quantized KV cache (`--kv-type q4_0`, `q8_0`, `f16`, and more) & pure-append DeltaNet/KV prefix reuse** — multi-turn chats reuse the entire cached prefix with zero rollback on hybrid SSM/DeltaNet models (Qwen3.6/Qwen4) and standard Transformers.
- **Zero-bloat OpenAI-compatible HTTP/SSE server** — `oxide-flash serve` includes automatic GGUF chat template detection (ChatML, Qwen3/4 `<think>`, Llama 3, DeepSeek, Mistral, Gemma), auto-detected `.prof` pre-warming, live `GET /metrics` JSON telemetry, and an embedded web UI.
- **OpenAI tool calling** — `tools` / `tool_calls` support for coding agents (OpenCode, Cline, Cursor, etc.) via `/v1/chat/completions`.

## Supported Quant Formats

oxide-flash supports 11 GGUF MoE expert quant formats:

- `Q2_K`
- `Q3_K`
- `Q4_K`
- `Q5_K`
- `Q6_K`
- `Q8_0`
- `IQ2_S`
- `IQ3_XXS`
- `IQ3_S`
- `IQ4_NL`
- `IQ4_XS`

Both the CUDA DP4A kernels and the pure-Rust AVX2 / ARM NEON CPU paths support all 11 formats above (including mixed per-expert precision in `.oxf` v2).

## Requirements

- Linux with kernel 5.10+ (`io_uring` + `O_DIRECT`) **or** macOS on Apple Silicon (`F_NOCACHE` + `pread`, with GGML Metal acceleration)
- NVIDIA GPU (Turing `sm_75`+ recommended) for CUDA acceleration (optional, Linux only)
- CUDA Toolkit (optional; only for Linux CUDA builds)
- Rust toolchain
- CMake
- NVMe SSD

## Quickstart

```bash
# 1. Clone and build the pinned, patched ik_llama.cpp dependency
git clone https://github.com/weissrice/oxide-flash.git
cd oxide-flash
./scripts/setup-ik-llama.sh

# 2. Build oxide-flash (set OXIDE_CUDA_ARCHS to your GPU for faster builds)
cargo build --release
# Optional speedup, e.g. RTX 4050 (sm_89):
# OXIDE_CUDA_ARCHS=89 cargo build --release

# 3. Pack routed experts into a page-aligned .oxf file
#    --layers is the number of trailing layers to pack, clamped to block_count;
#    use a value >= block_count (check `inspect`) to pack all MoE layers.
./target/release/oxide-flash pack model.gguf --out model-all.oxf --layers 64

# 4. Serve an OpenAI-compatible API + web UI
./target/release/oxide-flash serve model.gguf --oxf model-all.oxf \
  --vram-cache-mb auto --cache-mb 256 --kv-type q4_0 --n-ctx 32768
# Or use the portable wrapper with the same defaults:
# ./serve.sh model.gguf --oxf model-all.oxf

# 5. Open http://127.0.0.1:8080/ or point any OpenAI-compatible client at /v1/chat/completions
```

The portable `serve.sh` resolves its own directory, uses `OXIDE_BIN` to override the binary path, defaults to port `${OXIDE_PORT:-8080}`, auto-adds `--vram-cache-mb auto --cache-mb 256 --kv-type q4_0`, and delegates to `serve.local.sh` for local presets when present.

## Zero-friction `.oxf` auto-pack

For MoE models, oxide-flash can create or reuse a packed `.oxf` automatically:

- `serve` auto-detects/packs a sibling `.oxf` by default (disable with `--no-auto-pack`).
- `run` can auto-detect/pack with `--auto-pack`.
- You can always pass an explicit `--oxf <PATH>` to use a specific packed file.

## OpenAI Tool Calling

`oxide-flash serve` exposes an OpenAI-compatible `/v1/chat/completions` endpoint with support for `tools` and `tool_calls`, so it can be used with coding agents such as OpenCode, Cline, Cursor, and other OpenAI-compatible clients.

## Prebuilt Release Tarballs

Tagged releases include ready-to-run tarballs for three targets:

- `oxide-flash-vX.Y.Z-x86_64-linux-cuda.tar.gz` — Linux, CUDA (`sm_75`–`sm_90` + PTX) + AVX2 MoE path
- `oxide-flash-vX.Y.Z-x86_64-linux-cpu.tar.gz` — Linux, CPU/AVX2 MoE path
- `oxide-flash-vX.Y.Z-aarch64-macos-metal.tar.gz` — Apple Silicon, Metal + CPU

Each tarball contains the `oxide-flash` binary, `lib/` with the matching `libllama` and `libggml` shared libraries, `serve.sh`, `README.md`, and `LICENSE`. Extract it and point the dynamic loader at the bundled libraries:

```bash
tar -xzf oxide-flash-vX.Y.Z-aarch64-macos-metal.tar.gz
cd oxide-flash-vX.Y.Z-aarch64-macos-metal
export DYLD_LIBRARY_PATH="$PWD/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"  # macOS
# export LD_LIBRARY_PATH="$PWD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"      # Linux
./oxide-flash serve model.gguf --oxf model-all.oxf
```

The macOS build uses `F_NOCACHE` instead of `O_DIRECT` and builds ik_llama.cpp with `GGML_METAL=ON`; CUDA is only used on Linux. The `x86_64-linux-cuda` tarball expects the CUDA runtime under `/usr/local/cuda/lib64` (a standard CUDA Toolkit install); the `x86_64-linux-cpu` tarball has no CUDA dependency.

## CPU-only Linux Builds

On machines without `nvcc` (or when you want a CPU-only build), you can skip CUDA compilation:

```bash
OXIDE_DISABLE_CUDA=1 cargo test --release
OXIDE_DISABLE_CUDA=1 cargo build --release
```

If `nvcc` is absent, the build also skips CUDA compilation automatically. CPU-only builds use the pure-Rust AVX2 MoE path; requesting a VRAM cache (`--vram-cache-mb` > 0 / `auto`) without CUDA compiled in returns a clear error.

## CLI Subcommands

All flags are long-form; run `oxide-flash <subcommand> --help` for the authoritative list.

| Subcommand | Arguments and flags (defaults) | Purpose |
| --- | --- | --- |
| `inspect` | `<model.gguf>` | Inspect GGUF metadata, tensor layout, and routed expert slices |
| `bench` | `<model.gguf> [--layers 21] [--cache-mb 256] [--steps 20] [--beta 0.15]` | Benchmark NVMe streaming of routed MoE experts |
| `run` | `<model.gguf> [--prompt <TEXT>] [--max-tokens 64] [--cpu-layers 21] [--cache-mb 256] [--beta 0.0] [--beta-rel 0.0] [--threads 6] [--n-ctx 1024] [--ssd-stream] [--madvise-evict] [--prefetch] [--profile] [--save-profile <PATH>] [--oxf <PATH>] [--auto-pack] [--drop-miss-weight 0.0] [--vram-cache-mb 0] [--prewarm-profile <PATH>] [--mtp-drafts 0] [--lora <PATH>] [--kv-type f16] [--load-session <PATH>] [--save-session <PATH>]` | Real inference through the ik_llama.cpp bridge |
| `serve` | `<model.gguf> [--host 127.0.0.1] [--port 8080] [--oxf <PATH>] [--no-auto-pack] [--lora <PATH>] [--prewarm-profile <PATH>] [--vram-cache-mb 0] [--cache-mb 256] [--beta 0.0] [--beta-rel 0.0] [--drop-miss-weight 0.0] [--threads 6] [--n-ctx 4096] [--cpu-layers 21] [--kv-type f16] [--mtp-drafts 0] [--session-dir <DIR>]` | OpenAI-compatible HTTP/SSE server + embedded web UI |
| `pack` | `<model.gguf> --out <PATH> [--profile-file <PATH>] [--layers 21]` | Pack trailing routed experts into a page-aligned `.oxf` |
| `bench-oxf` | `<model.gguf> <model.oxf> [--profile-file <PATH>] [--cache-mb 256] [--steps 40] [--beta 0.015]` | Head-to-head GGUF vs `.oxf` `io_uring` `O_DIRECT` benchmark |
| `bench-moe` | `<model.gguf> <model.oxf> [--profile-file <PATH>] [--cache-mb 256] [--steps 20] [--threads 6] [--beta 0.015] [--no-pipeline]` | Bit-exact pure-Rust SwiGLU MoE forward benchmark over `.oxf` |

Notes:

- `--vram-cache-mb` accepts a MiB budget or `auto`; `0` selects pure-Rust CPU AVX2 execution.
- `--kv-type` accepts `f16`, `q8_0`, `q4_0`, `q4_1`, `q5_0`, `q5_1`, or `iq4_nl`.
- `--madvise-evict` and `--prefetch` require `--ssd-stream`.
- `--mtp-drafts` takes `0` (off) or `1`–`4` native NextN speculative draft tokens (available on `run` and `serve`).
- `pack --layers N` packs the last `N` layers (clamped to the model's `block_count`); the `.oxf` header records the first MoE layer actually packed.

## Built With

oxide-flash is built on top of a minimal patched `ik_llama.cpp` (an 8-file external MoE hook) for GGUF loading, tokenization, sampling, and the llama inference bridge. It was engineered collaboratively with AI coding assistants (Antigravity + OpenCode); every kernel and optimization was verified against `ggml` bit-exact parity tests and live hardware benchmarks.

## Limitations & Roadmap

- **v0.9 supports Linux (`io_uring`, CUDA/AVX2) and macOS (`F_NOCACHE`, Apple Silicon Metal/CPU) for MoE models.** Windows is not yet supported.
- Dense model offload is not yet supported; the streaming path targets routed MoE experts.
- Roadmap: additional quantization formats and broader GPU/toolkit coverage.

## License & Third-Party Notices

`oxide-flash` is licensed under the **MIT License** — see [LICENSE](LICENSE).

Distributed binaries and release archives also bundle compiled shared libraries from a pinned, patched checkout of [`ik_llama.cpp`](https://github.com/ikawrakow/ik_llama.cpp) (MIT License; derived from `llama.cpp` and `ggml`, including embedded MIT-licensed `llamafile` SGEMM and YaRN RoPE components) and statically link open-source Rust crates (`MIT`, `MIT OR Apache-2.0`, `Unlicense OR MIT`). Full attribution, copyright notices, patch scope, and verbatim upstream license texts are maintained in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [`LICENSES/`](LICENSES/) and are automatically packaged and verified in every release archive.
