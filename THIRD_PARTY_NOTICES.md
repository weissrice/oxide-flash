# Third-Party Notices and License Compliance

`oxide-flash` itself is licensed under the **MIT License** (see [`LICENSE`](LICENSE)).

Distributed release archives and compiled binaries of `oxide-flash` also bundle or statically link third-party open-source components. Their copyright notices, license terms, and redistribution conditions are preserved below and in the accompanying [`LICENSES/`](LICENSES/) directory.

---

## 1. Bundled Native Libraries (`libllama`, `libggml`)

Release archives bundle shared libraries (`libllama.so` / `libggml.so` on Linux; `libllama.dylib` / `libggml.dylib` on macOS) compiled from a pinned, patched checkout of **`ik_llama.cpp`** (derived from `llama.cpp` and `ggml`).

- **Upstream repository:** https://github.com/ikawrakow/ik_llama.cpp
- **Pinned commit:** `3fb19c50e710f386fbdb60655015375c509ac39b`
- **License:** MIT License — full verbatim upstream license text in [`LICENSES/IK_LLAMA_CPP-MIT.txt`](LICENSES/IK_LLAMA_CPP-MIT.txt)
- **Upstream copyright notices:**
  - `Copyright (c) 2023-2024 The ggml authors` (and `2023-2025` in source headers)
  - `Copyright (c) 2023-2024 The llama.cpp authors` (and `2023-2025` in source headers)
  - `Copyright (c) 2024-2025 The ik_llama.cpp authors` / `Copyright (C) 2024-2025 Iwan Kawrakow`

### Embedded Third-Party Notices Compiled into `libggml`

The compiled `libggml` library includes the following embedded third-party components whose notices are preserved here:

1. **llamafile SGEMM (`ggml/src/llamafile/sgemm.cpp`)**
   - **License:** MIT License — full verbatim notice in [`LICENSES/LLAMAFILE-MIT.txt`](LICENSES/LLAMAFILE-MIT.txt)
   - **Copyright:** `Copyright 2024 Mozilla Foundation`
2. **YaRN RoPE (`ggml/src/ggml.c`, `ggml/src/ggml-metal.metal`, `ggml/src/ggml-cuda/rope.cu`)**
   - **License:** MIT License (see [`LICENSES/MIT.txt`](LICENSES/MIT.txt))
   - **Copyright:** `Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng.`

### Modifications Introduced by `oxide-flash`

`oxide-flash` applies [`patches/ik_llama.patch`](patches/ik_llama.patch) on top of the pinned `ik_llama.cpp` commit. It modifies 8 files (`include/llama.h`, `src/llama-build-context.cpp`, `src/llama-context.h`, `src/llama-cparams.h`, `src/llama-load-tensors.cpp`, `src/llama-model-loader.cpp`, `src/llama-model-loader.h`, `src/llama.cpp`) to expose external MoE dispatch callbacks, SSD-streaming tensor loading hooks, and KV/DeltaNet session checkpointing hooks. These modifications are licensed under the MIT License (`Copyright (c) 2026 Weiss Rice`) while preserving all upstream MIT notices.

### Upstream Components NOT Compiled or Redistributed

`scripts/setup-ik-llama.sh` builds `ik_llama.cpp` with `-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF` and without SYCL or CANN backends. Consequently, unused upstream directories (`ggml/src/ggml-sycl` under `Apache-2.0 WITH LLVM-exception`, `ggml/src/ggml-cann`, `examples/server/sqlite_modern_cpp`, `gguf-py/`) are **not** compiled into or redistributed in `oxide-flash` release archives.

---

## 2. Runtime Rust Dependencies (Statically Linked into `oxide-flash`)

The following crates from `Cargo.lock` are normal (runtime) dependencies linked into the `oxide-flash` binary. Every runtime crate is available under MIT (or dual-licensed with Apache-2.0 / Unlicense). Full license texts are provided in [`LICENSES/MIT.txt`](LICENSES/MIT.txt), [`LICENSES/APACHE-2.0.txt`](LICENSES/APACHE-2.0.txt), and [`LICENSES/UNLICENSE.txt`](LICENSES/UNLICENSE.txt).

| Crate | Version | SPDX License | Target Scope | Upstream Copyright Notice (Verified from Crate Source) | Repository |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `anstream` | `1.0.1` | `MIT OR Apache-2.0` | All | `Copyright (c) Individual contributors` | https://github.com/rust-cli/anstyle |
| `anstyle` | `1.0.15` | `MIT OR Apache-2.0` | All | `Copyright (c) Individual contributors` | https://github.com/rust-cli/anstyle |
| `anstyle-parse` | `1.0.1` | `MIT OR Apache-2.0` | All | `Copyright (c) Individual contributors` | https://github.com/rust-cli/anstyle |
| `anstyle-query` | `1.1.6` | `MIT OR Apache-2.0` | All | `Copyright (c) Individual contributors` | https://github.com/rust-cli/anstyle |
| `anstyle-wincon` | `3.0.12` | `MIT OR Apache-2.0` | Windows only* | `Copyright (c) Individual contributors` | https://github.com/rust-cli/anstyle |
| `anyhow` | `1.0.105` | `MIT OR Apache-2.0` | All | *(No copyright line in upstream `LICENSE-MIT`)* | https://github.com/dtolnay/anyhow |
| `bitflags` | `2.13.2` | `MIT OR Apache-2.0` | All | `Copyright (c) 2014 The Rust Project Developers` | https://github.com/bitflags/bitflags |
| `cfg-if` | `1.0.5` | `MIT OR Apache-2.0` | All | `Copyright (c) 2014 Alex Crichton` | https://github.com/rust-lang/cfg-if |
| `clap` | `4.6.10` | `MIT OR Apache-2.0` | All | `Copyright (c) Individual contributors` | https://github.com/clap-rs/clap |
| `clap_builder` | `4.6.10` | `MIT OR Apache-2.0` | All | `Copyright (c) Individual contributors` | https://github.com/clap-rs/clap |
| `clap_lex` | `1.1.2` | `MIT OR Apache-2.0` | All | `Copyright (c) Individual contributors` | https://github.com/clap-rs/clap |
| `colorchoice` | `1.0.6` | `MIT OR Apache-2.0` | All | `Copyright (c) Individual contributors` | https://github.com/rust-cli/anstyle |
| `io-uring` | `0.7.17` | `MIT OR Apache-2.0` | Linux only | `Copyright (c) 2019 quininer@live.com` | https://github.com/tokio-rs/io-uring |
| `is_terminal_polyfill` | `1.70.2` | `MIT OR Apache-2.0` | All | `Copyright (c) Individual contributors` | https://github.com/polyfill-rs/is_terminal_polyfill |
| `itoa` | `1.0.19` | `MIT OR Apache-2.0` | All | *(No copyright line in upstream `LICENSE-MIT`)* | https://github.com/dtolnay/itoa |
| `libc` | `0.2.191` | `MIT OR Apache-2.0` | All | `Copyright (c) The Rust Project Developers` | https://github.com/rust-lang/libc |
| `memchr` | `2.8.4` | `Unlicense OR MIT` | All | `Copyright (c) 2015 Andrew Gallant` (MIT) / Public Domain (Unlicense) | https://github.com/BurntSushi/memchr |
| `once_cell_polyfill` | `1.70.2` | `MIT OR Apache-2.0` | All | `Copyright (c) Individual contributors` | https://github.com/polyfill-rs/once_cell_polyfill |
| `serde` | `1.0.230` | `MIT OR Apache-2.0` | All | *(No copyright line in upstream `LICENSE-MIT`)* | https://github.com/serde-rs/serde |
| `serde_core` | `1.0.230` | `MIT OR Apache-2.0` | All | *(No copyright line in upstream `LICENSE-MIT`)* | https://github.com/serde-rs/serde |
| `serde_json` | `1.0.157` | `MIT OR Apache-2.0` | All | *(No copyright line in upstream `LICENSE-MIT`)* | https://github.com/serde-rs/json |
| `strsim` | `0.11.1` | `MIT` | All | `Copyright (c) 2015 Danny Guo`, `Copyright (c) 2016 Titus Wormer`, `Copyright (c) 2018 Akash Kurdekar` | https://github.com/rapidfuzz/strsim-rs |
| `utf8parse` | `0.2.2` | `Apache-2.0 OR MIT` | All | `Copyright (c) 2016 Joe Wilm` | https://github.com/alacritty/vte |
| `windows-link` | `0.101.0` | `MIT OR Apache-2.0` | Windows only* | `Copyright (c) Microsoft Corporation.` | https://github.com/microsoft/windows-rs |
| `windows-sys` | `0.101.0` | `MIT OR Apache-2.0` | Windows only* | `Copyright (c) Microsoft Corporation.` | https://github.com/microsoft/windows-rs |
| `zmij` | `1.0.23` | `MIT` | All | *(No copyright line in upstream `LICENSE-MIT`)* | https://github.com/dtolnay/zmij |

*\*Present in `Cargo.lock` for Windows targets; not compiled into Linux or macOS release binaries.*

---

## 3. Build-Time-Only & Dynamically Linked System Dependencies (Not Redistributed)

### Compile-Time-Only Rust Dependencies (`Cargo.lock`)

The following crates run **only during compilation** (proc-macros and `build.rs` helpers) and are **not** linked into or redistributed with the `oxide-flash` binary:

| Crate | Version | Role | SPDX License |
| :--- | :--- | :--- | :--- |
| `cc` | `1.14.0` | Build dependency (`build.rs`) | `MIT OR Apache-2.0` |
| `clap_derive` | `4.6.9` | Proc-macro (compile-time) | `MIT OR Apache-2.0` |
| `find-msvc-tools` | `0.1.18` | Build dependency (`cc`) | `MIT OR Apache-2.0` |
| `heck` | `0.5.0` | Proc-macro helper (`clap_derive`) | `MIT OR Apache-2.0` |
| `proc-macro2` | `1.0.107` | Proc-macro helper | `MIT OR Apache-2.0` |
| `quote` | `1.0.47` | Proc-macro helper | `MIT OR Apache-2.0` |
| `serde_derive` | `1.0.230` | Proc-macro (compile-time) | `MIT OR Apache-2.0` |
| `shlex` | `2.0.1` | Build dependency (`cc`) | `MIT OR Apache-2.0` |
| `syn` | `3.0.10` | Proc-macro helper | `MIT OR Apache-2.0` |
| `unicode-ident` | `1.0.27` | Proc-macro helper (`syn`) | `(MIT OR Apache-2.0) AND Unicode-3.0` |

### System & GPU Runtime Libraries (Not Bundled)

Release archives do **not** bundle OS or GPU vendor runtime libraries. They dynamically link against libraries already installed on the user's system:
- **Linux CPU:** system C/C++/OpenMP runtime (`libc`, `libm`, `libstdc++`, `libgcc_s`, `libgomp`).
- **Linux CUDA:** user-installed NVIDIA CUDA Toolkit runtime (`libcudart`, `libcublas`, `libcublasLt`, `libcuda`), subject to the NVIDIA CUDA Toolkit End User License Agreement (EULA).
- **macOS Metal:** Apple system frameworks (`Metal`, `Foundation`, `Accelerate`, `libc++`, `libSystem`).

---

## 4. Frontend Assets and Other Repository Resources

- **`assets/chat.html`** (embedded in `oxide-flash` for `oxide-flash serve`): Original self-contained vanilla HTML/CSS/JavaScript under the MIT License (`oxide-flash`). Contains zero third-party JavaScript, CSS, icon, or font libraries and zero external CDN dependencies.
- **`eval/corpus.txt`** (repository evaluation fixture, not embedded in binaries): Original synthetic prose under the MIT License (`oxide-flash`).
- **`serve.sh`**, **`README.md`**, **`scripts/`**: Original `oxide-flash` files under the MIT License.
