# oxide-flash

[![CI](https://github.com/weissrice/oxide-flash/actions/workflows/ci.yml/badge.svg)](https://github.com/weissrice/oxide-flash/actions/workflows/ci.yml)

**Run 16B–35B+ Mixture-of-Experts LLMs at 128K–256K context on a 6 GB VRAM / 8 GB RAM Linux laptop or an Apple Silicon Mac by streaming cold experts straight from NVMe.**

oxide-flash keeps attention, shared weights, KV cache, and hot experts in VRAM/RAM while streaming only cold routed experts from a 4 KiB page-aligned `.oxf` file — `io_uring` + `O_DIRECT` on Linux, `F_NOCACHE` + `pread` on macOS. No OS page-cache thrash, no dense-model VRAM requirements.

## Current State

- **GPU-direct CUDA execution (`external_moe_cuda`)** — executes routed MoE layers directly on `ik_llama`'s CUDA stream (cutting 41 graph splits to 1 while preserving all CUDA graphs) with custom DP4A kernels (`sm_75`–`sm_120` + PTX) and dual-stream async H2D/compute overlap.
- **Size-class VRAM slabs & 3-tier TinyLFU cache** — mixed-precision VRAM slabs (~99.9% payload utilization), Profile v2 router-mass pre-warming (`--prewarm-profile`), O(1) hit-histogram + dense L1 eviction, and `--vram-cache-mb auto`.
- **Profile-guided mixed-precision `.oxf` v2 (`pack --cold-quant`)** — keeps hot experts and `ffn_down` native while offline-requantizing cold `gate`/`up` matrices (`q2_k`, `iq2_s`, `q3_k`, `iq3_s`), with co-activation clustering and full `.oxf` v1 backward compatibility.
- **Same-layer I/O + compute overlap & `io_uring` fast path** — overlaps async `O_DIRECT` NVMe reads (`ReadFixed` + `setup_no_sqarray` + registered fd) with resident GPU/CPU expert execution and overlapped INT8 AVX2 next-layer router lookahead prefetching.
- **Lock-free AVX2 & ARM NEON CPU pool** — mutex-free Dekker spin/sleep worker pool with 2-row unrolled AVX2 `Q2_K`/`IQ4_XS` kernels, 16-wide AVX2 `Q8_K` quantization on x86_64, and 11/11 ARM NEON kernels on Apple Silicon.
- **Quality gate & routing controls** — teacher-forced `oxide-flash eval` (perplexity, top-K KL divergence, top-1 & routing Jaccard), elastic top-K (`--drop-miss-weight`), and scale-invariant cache-aware routing (`--beta-rel`).
- **Sessions, speculative decoding & OpenAI server** — NVMe KV + Gated DeltaNet session checkpointing (`--save-session` / `--load-session` and `/v1/sessions`), lossless `--prompt-lookup` and `--draft-model` (with adaptive auto-disable), quantized KV cache (`f16`, `q8_0`, `q4_0`, `q4_1`, `q5_0`, `q5_1`, `iq4_nl`), zero-friction `.oxf` auto-pack, and an OpenAI-compatible HTTP/SSE server (`/v1/chat/completions` with `tools`/`tool_calls`, `/v1/completions`, `/metrics`, embedded web UI).

## Verified Benchmarks

Hardware: AMD Ryzen 5 7535HS (6C/12T), 7.0 GiB usable RAM, NVIDIA RTX 4050 Laptop (6 GB VRAM), Gen4 NVMe, CachyOS Linux.

| Model | Format / Config | Context / KV | Decode Speed | VRAM Hit | Host RAM |
| --- | --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B | `UD-IQ4_XS` + `.oxf` v2 mixed `Q2_K` (`--vram-cache-mb 2500 --beta-rel 0.25 --drop-miss-weight 0.08`, 160 tok cold NVMe prompt) | `q8_0` KV | **21.3–21.8 tok/s** *(19.8–20.0 thermal-soaked)* | 79.6% | ~2.0 GiB |
| Qwen4-35B-A3B | `AD-IQ3_S`, 31.1 GB GGUF / 16.4 GB `.oxf` | 128K, `q4_0` KV | **20.9 tok/s** | 83.7% | ~2.1 GiB |
| Tenet-Qwen3.6-16B-A3B | `IQ3_M`, 7.06 GiB GGUF / 5.85 GiB `.oxf` | 256K, `q4_0` KV | **29.5 tok/s** *(up to 48.4 warm)* | 88.4% | ~1.9 GiB |

## Supported Quant Formats

All 11 GGUF MoE expert formats are supported across CUDA DP4A, x86_64 AVX2, and Apple Silicon ARM NEON (including mixed per-expert precision in `.oxf` v2):

`Q2_K` · `Q3_K` · `Q4_K` · `Q5_K` · `Q6_K` · `Q8_0` · `IQ2_S` · `IQ3_XXS` · `IQ3_S` · `IQ4_NL` · `IQ4_XS`

## Quickstart

Requirements: Linux 5.10+ (`io_uring`, optional NVIDIA `sm_75`+ CUDA Toolkit) or Apple Silicon macOS (Metal), Rust toolchain, CMake, NVMe SSD.

```bash
# 1. Clone and build the pinned, patched ik_llama.cpp dependency
git clone https://github.com/weissrice/oxide-flash.git
cd oxide-flash
./scripts/setup-ik-llama.sh

# 2. Build oxide-flash (set OXIDE_CUDA_ARCHS for faster local CUDA builds, or OXIDE_DISABLE_CUDA=1 for CPU-only)
OXIDE_CUDA_ARCHS=89 cargo build --release

# 3. Pack routed experts into a page-aligned .oxf file (optional: `serve` auto-packs by default)
./target/release/oxide-flash pack model.gguf --out model-all.oxf --layers 64

# 4. Serve the OpenAI-compatible API + web UI at http://127.0.0.1:8080/
./target/release/oxide-flash serve model.gguf --oxf model-all.oxf \
  --vram-cache-mb auto --cache-mb 256 --kv-type q4_0 --n-ctx 32768
# Or use ./serve.sh model.gguf --oxf model-all.oxf
```

**Prebuilt releases:** Tagged releases ship tarballs for `x86_64-linux-cuda`, `x86_64-linux-cpu`, and `aarch64-macos-metal` containing `oxide-flash`, bundled `lib/` (`libllama` + `libggml`), `serve.sh`, `README.md`, `LICENSE`, `THIRD_PARTY_NOTICES.md`, and `LICENSES/`. Set `LD_LIBRARY_PATH="$PWD/lib"` (Linux) or `DYLD_LIBRARY_PATH="$PWD/lib"` (macOS) before running.

## CLI Subcommands

Run `oxide-flash <subcommand> --help` for the full flag reference.

| Subcommand | Purpose |
| --- | --- |
| `serve` | OpenAI-compatible HTTP/SSE server (`/v1/chat/completions`, `/v1/completions`, `/v1/sessions`, `/metrics`) + embedded web UI; auto-packs `.oxf` and pre-warms/saves `.prof` by default |
| `run` | Single-shot CLI inference through the `ik_llama.cpp` bridge (supports `--oxf`, `--auto-pack`, `--vram-cache-mb`, `--prewarm-profile`, `--beta-rel`, `--drop-miss-weight`, `--save-session`/`--load-session`, `--prompt-lookup`, `--draft-model`) |
| `pack` | Pack routed MoE experts into a 4 KiB-aligned `.oxf` v1/v2 file (supports `--profile-file` clustering and `--cold-quant` mixed precision) |
| `eval` | Teacher-forced quality gate measuring perplexity, top-K KL divergence, top-1 agreement, and routing Jaccard against a baseline `.oxev` dump |
| `inspect` | Inspect GGUF metadata, tensor layout, and routed expert slices |
| `bench` / `bench-oxf` / `bench-moe` | NVMe streaming, GGUF-vs-`.oxf`, and pure-Rust SwiGLU MoE microbenchmarks |

## Built With & Scope

Built on a minimal patched [`ik_llama.cpp`](https://github.com/ikawrakow/ik_llama.cpp) (`patches/ik_llama.patch`) for GGUF loading, tokenization, sampling, and graph execution. Targets routed MoE models on Linux (CUDA/AVX2) and macOS (Apple Silicon Metal/NEON); Windows and dense-model streaming offload are not yet supported.

## License & Third-Party Notices

`oxide-flash` is licensed under the **MIT License** — see [LICENSE](LICENSE).

Distributed binaries and release archives also bundle compiled shared libraries from a pinned, patched checkout of [`ik_llama.cpp`](https://github.com/ikawrakow/ik_llama.cpp) (MIT License; derived from `llama.cpp` and `ggml`, including embedded MIT-licensed `llamafile` SGEMM and YaRN RoPE components) and statically link open-source Rust crates (`MIT`, `MIT OR Apache-2.0`, `Unlicense OR MIT`). Full attribution, copyright notices, patch scope, and verbatim upstream license texts are maintained in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [`LICENSES/`](LICENSES/) and are automatically packaged and verified in every release archive.
