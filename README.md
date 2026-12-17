# oxide-flash

**Run 16B–35B+ Mixture-of-Experts LLMs at 128K–256K context on a 6 GB VRAM / 8 GB RAM Linux laptop by streaming experts straight from NVMe.**

oxide-flash keeps attention, shared weights, KV cache, and hot experts in RAM/VRAM while streaming only the cold routed experts from a packed `.oxf` file with `io_uring` + `O_DIRECT`. No OS page cache thrash, no dense-model VRAM requirements.

## Verified Benchmarks

Hardware: AMD Ryzen 5 7535HS, 7.0 GiB usable RAM, NVIDIA RTX 4050 Laptop 6 GB VRAM, Gen4 NVMe, CachyOS Linux.

| Model | Quantization / sizes | Context | Speed | VRAM expert hit rate | Host RAM |
| --- | --- | --- | --- | --- | --- |
| Qwen4-35B-A3B | AD-IQ3_S, 31.1 GB GGUF / 16.4 GB `.oxf` | 128K, `q4_0` KV | **20.9 tok/s** | 83.7% | ~2.1 GiB |
| Tenet-Qwen3.6-16B-A3B | IQ3_M, 7.06 GiB GGUF / 5.85 GiB `.oxf` | 256K native, `q4_0` KV | **29.5 tok/s** | 88.4% | ~1.9 GiB |
| Tenet-Qwen3.6-16B-A3B | IQ3_M | 4K, warm cache | **up to 48.4 tok/s** | — | — |

## How It Works

- **Page-aligned `.oxf` packed expert format** — 4 KiB aligned contiguous gate/up/down slabs per expert, with optional activation-profile clustering to place co-activated experts next to each other on disk.
- **Pure-Rust `io_uring` + `O_DIRECT` async NVMe streaming** — bypasses the OS page cache and pipelines reads with compute.
- **Exclusive 3-tier NVMe → RAM → VRAM TinyLFU cache** — decaying persistent expert frequencies with `--vram-cache-mb auto` sizing.
- **Custom multi-arch CUDA DP4A MoE kernels** — `sm_75`–`sm_120` plus PTX, 0 register spills; AVX2 CPU fallback supports Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, IQ3_S, and IQ4_XS.
- **Elastic Top-K (`--drop-miss-weight`) & scale-invariant cache-aware routing (`--beta-rel`)** — trades a small amount of routing quality for fewer cold NVMe misses.
- **Quantized KV cache (`--kv-type q4_0`, `q8_0`, `f16`, and more) & multi-turn KV prefix reuse** — long-context inference that fits constrained VRAM/RAM.
- **Zero-bloat OpenAI-compatible HTTP/SSE server** — `oxide-flash serve` includes automatic GGUF chat template detection (ChatML, Qwen3/4 `<think>`, Llama 3, DeepSeek, Mistral, Gemma) and an embedded web UI.

## Requirements

- Linux with kernel 5.10+ (`io_uring`)
- NVIDIA GPU (Turing `sm_75`+ recommended)
- CUDA Toolkit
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

## CLI Subcommands

All flags are long-form; run `oxide-flash <subcommand> --help` for the authoritative list.

| Subcommand | Arguments and flags (defaults) | Purpose |
| --- | --- | --- |
| `inspect` | `<model.gguf>` | Inspect GGUF metadata, tensor layout, and routed expert slices |
| `bench` | `<model.gguf> [--layers 21] [--cache-mb 256] [--steps 20] [--beta 0.15]` | Benchmark NVMe streaming of routed MoE experts |
| `run` | `<model.gguf> [--prompt <TEXT>] [--max-tokens 64] [--cpu-layers 21] [--cache-mb 256] [--beta 0.0] [--beta-rel 0.0] [--threads 6] [--n-ctx 1024] [--ssd-stream] [--madvise-evict] [--prefetch] [--profile] [--save-profile <PATH>] [--oxf <PATH>] [--drop-miss-weight 0.0] [--vram-cache-mb 0] [--prewarm-profile <PATH>] [--mtp-drafts 0] [--lora <PATH>] [--kv-type f16]` | Real inference through the ik_llama.cpp bridge |
| `serve` | `<model.gguf> [--host 127.0.0.1] [--port 8080] [--oxf <PATH>] [--lora <PATH>] [--prewarm-profile <PATH>] [--vram-cache-mb 0] [--cache-mb 256] [--beta 0.0] [--beta-rel 0.0] [--drop-miss-weight 0.0] [--threads 6] [--n-ctx 4096] [--cpu-layers 21] [--kv-type f16]` | OpenAI-compatible HTTP/SSE server + embedded web UI |
| `pack` | `<model.gguf> --out <PATH> [--profile-file <PATH>] [--layers 21]` | Pack trailing routed experts into a page-aligned `.oxf` |
| `bench-oxf` | `<model.gguf> <model.oxf> [--profile-file <PATH>] [--cache-mb 256] [--steps 40] [--beta 0.015]` | Head-to-head GGUF vs `.oxf` `io_uring` `O_DIRECT` benchmark |
| `bench-moe` | `<model.gguf> <model.oxf> [--profile-file <PATH>] [--cache-mb 256] [--steps 20] [--threads 6] [--beta 0.015] [--no-pipeline]` | Bit-exact pure-Rust SwiGLU MoE forward benchmark over `.oxf` |

Notes:

- `--vram-cache-mb` accepts a MiB budget or `auto`; `0` selects pure-Rust CPU AVX2 execution.
- `--kv-type` accepts `f16`, `q8_0`, `q4_0`, `q4_1`, `q5_0`, `q5_1`, or `iq4_nl`.
- `--madvise-evict` and `--prefetch` require `--ssd-stream`.
- `--mtp-drafts` takes `0` (off) or `1`–`4` native NextN speculative draft tokens.
- `pack --layers N` packs the last `N` layers (clamped to the model's `block_count`); the `.oxf` header records the first MoE layer actually packed.

## Built With

oxide-flash is built on top of a minimal patched `ik_llama.cpp` (an 8-file external MoE hook) for GGUF loading, tokenization, sampling, and the llama inference bridge. It was engineered collaboratively with AI coding assistants (Antigravity + OpenCode); every kernel and optimization was verified against `ggml` bit-exact parity tests and live hardware benchmarks.

## Limitations & Roadmap

- **v0.1 is Linux + MoE models only.**
- macOS and Windows are not yet supported.
- Dense model offload is not yet supported; the streaming path targets routed MoE experts.
- Roadmap: additional quantization formats, broader GPU/toolkit coverage, and non-Linux backends.
