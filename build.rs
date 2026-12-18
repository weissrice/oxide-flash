use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Architectures we are willing to compile for, newest CUDA toolkits permitting.
const DESIRED_ARCHS: [&str; 6] = ["75", "80", "86", "89", "90", "120"];
/// Conservative fallback when `nvcc --list-gpu-arch` cannot be queried.
const FALLBACK_ARCHS: [&str; 4] = ["75", "80", "86", "89"];

fn manifest_dir() -> PathBuf {
    PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set"))
}

/// Target operating system provided by Cargo. The host OS is irrelevant when
/// cross-compiling, so always use `CARGO_CFG_TARGET_OS`.
fn target_os() -> String {
    env::var("CARGO_CFG_TARGET_OS").unwrap_or_else(|_| "linux".to_string())
}

/// Locate `libllama.so` / `libllama.dylib`, accepting versioned names such as
/// `libllama.so.1` or `libllama.1.dylib` as well.
fn find_library(dir: &Path, stem: &str, extension: &str) -> Option<PathBuf> {
    let exact = dir.join(format!("{stem}.{extension}"));
    if exact.is_file() {
        return Some(exact);
    }
    let prefix = format!("{stem}.");
    fs::read_dir(dir).ok()?.filter_map(Result::ok).find_map(|entry| {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let path = entry.path();
        if name.starts_with(&prefix) && name.contains(extension) && path.is_file() {
            Some(path)
        } else {
            None
        }
    })
}

/// Locate the ik_llama.cpp checkout.
///
/// Order:
///   1. `IK_LLAMA_ROOT` environment variable
///   2. `<manifest>/third_party/ik_llama.cpp`
///   3. `<manifest>/../ik_llama.cpp` (sibling checkout)
fn resolve_ik_llama_root() -> PathBuf {
    let manifest = manifest_dir();
    let mut attempted = Vec::new();

    if let Some(value) = env::var_os("IK_LLAMA_ROOT") {
        let value = PathBuf::from(value);
        if !value.as_os_str().is_empty() {
            attempted.push(format!("IK_LLAMA_ROOT={}", value.display()));
            if value.is_dir() {
                return value;
            }
        }
    }

    let vendored = manifest.join("third_party").join("ik_llama.cpp");
    attempted.push(vendored.display().to_string());
    if vendored.is_dir() {
        return vendored;
    }

    let sibling = manifest
        .parent()
        .map(|parent| parent.join("ik_llama.cpp"))
        .unwrap_or_else(|| PathBuf::from("../ik_llama.cpp"));
    attempted.push(sibling.display().to_string());
    if sibling.is_dir() {
        return sibling;
    }

    panic!(
        "ik_llama.cpp not found. Tried:\n  {}\n\n\
         Run ./scripts/setup-ik-llama.sh to clone and build it, or set IK_LLAMA_ROOT \
         to an existing ik_llama.cpp checkout.",
        attempted.join("\n  ")
    );
}

fn has_nvcc(root: &Path) -> bool {
    root.join("bin").join("nvcc").is_file()
}

/// Locate the CUDA toolkit root.
///
/// Order:
///   1. `CUDA_HOME`
///   2. `CUDA_PATH`
///   3. parent of the `nvcc` found in `PATH` (i.e. `<root>/bin/nvcc`)
///   4. `/usr/local/cuda`
///   5. `/opt/cuda`
fn resolve_cuda_root() -> Option<PathBuf> {
    for var in ["CUDA_HOME", "CUDA_PATH"] {
        if let Some(value) = env::var_os(var) {
            let candidate = PathBuf::from(value);
            if !candidate.as_os_str().is_empty() && has_nvcc(&candidate) {
                return Some(candidate);
            }
        }
    }

    if let Some(path) = env::var_os("PATH") {
        for dir in env::split_paths(&path) {
            if dir.join("nvcc").is_file() {
                let root = dir
                    .parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| dir.clone());
                return Some(root);
            }
        }
    }

    for candidate in ["/usr/local/cuda", "/opt/cuda"] {
        let root = PathBuf::from(candidate);
        if has_nvcc(&root) {
            return Some(root);
        }
    }

    None
}

/// Turn a line from `nvcc --list-gpu-arch` into a bare architecture number.
fn parse_arch_token(line: &str) -> Option<String> {
    let token = line.trim();
    let token = token
        .strip_prefix("compute_")
        .or_else(|| token.strip_prefix("sm_"))
        .unwrap_or(token);
    if !token.is_empty() && token.chars().all(|c| c.is_ascii_digit()) {
        Some(token.to_string())
    } else {
        None
    }
}

fn query_gpu_archs(nvcc: &Path) -> Option<Vec<String>> {
    let output = Command::new(nvcc).arg("--list-gpu-arch").output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let archs: Vec<String> = text.lines().filter_map(parse_arch_token).collect();
    if archs.is_empty() {
        None
    } else {
        Some(archs)
    }
}

fn highest_arch(archs: &[String]) -> String {
    archs
        .iter()
        .max_by_key(|arch| arch.parse::<u32>().unwrap_or(0))
        .cloned()
        .unwrap_or_else(|| "89".to_string())
}

fn normalize_arch(raw: &str) -> Option<String> {
    let token = raw.trim();
    let token = token
        .strip_prefix("compute_")
        .or_else(|| token.strip_prefix("sm_"))
        .unwrap_or(token);
    if !token.is_empty() && token.chars().all(|c| c.is_ascii_digit()) {
        Some(token.to_string())
    } else {
        None
    }
}

/// Build the `-gencode` flags for `nvcc`.
fn gencode_args(nvcc: &Path) -> Vec<String> {
    if let Ok(spec) = env::var("OXIDE_CUDA_ARCHS") {
        let archs: Vec<String> = spec
            .split(',')
            .filter_map(normalize_arch)
            .collect();
        if !archs.is_empty() {
            let mut args: Vec<String> = archs
                .iter()
                .map(|arch| format!("-gencode=arch=compute_{arch},code=sm_{arch}"))
                .collect();
            let max = highest_arch(&archs);
            args.push(format!("-gencode=arch=compute_{max},code=compute_{max}"));
            return args;
        }
    }

    let supported = query_gpu_archs(nvcc).unwrap_or_else(|| {
        FALLBACK_ARCHS
            .iter()
            .map(|arch| arch.to_string())
            .collect()
    });

    let matched: Vec<String> = DESIRED_ARCHS
        .iter()
        .filter(|desired| supported.iter().any(|arch| arch == *desired))
        .map(|arch| arch.to_string())
        .collect();

    let matched = if matched.is_empty() {
        FALLBACK_ARCHS
            .iter()
            .map(|arch| arch.to_string())
            .collect()
    } else {
        matched
    };

    let mut args: Vec<String> = matched
        .iter()
        .map(|arch| format!("-gencode=arch=compute_{arch},code=sm_{arch}"))
        .collect();
    let max = highest_arch(&matched);
    args.push(format!("-gencode=arch=compute_{max},code=compute_{max}"));
    args
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(oxide_cuda)");
    println!("cargo:rerun-if-env-changed=IK_LLAMA_ROOT");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=OXIDE_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=OXIDE_DISABLE_CUDA");

    let is_macos = target_os() == "macos";
    let ik_root = resolve_ik_llama_root();
    let include_dir = ik_root.join("include");
    let ggml_include_dir = ik_root.join("ggml").join("include");
    let llama_lib_dir = ik_root.join("build").join("src");
    let ggml_lib_dir = ik_root.join("build").join("ggml").join("src");

    let (lib_stem, lib_ext) = if is_macos {
        ("libllama", "dylib")
    } else {
        ("libllama", "so")
    };
    let libllama = find_library(&llama_lib_dir, lib_stem, lib_ext).unwrap_or_else(|| {
        panic!(
            "found ik_llama.cpp at {} but {}.{} is missing.\n\
             Build it with ./scripts/setup-ik-llama.sh, or set IK_LLAMA_ROOT \
             to a checkout that has been built (build/src/{}.{}).",
            ik_root.display(),
            lib_stem,
            lib_ext,
            lib_stem,
            lib_ext
        )
    });
    println!("cargo:rerun-if-changed={}", libllama.display());

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .flag_if_supported("-std=c++17")
        .include(&include_dir)
        .include(&ggml_include_dir)
        .file(Path::new("csrc/bridge.cpp"));

    if let Err(err) = build.try_compile("oxide_bridge") {
        panic!("failed to compile C++ bridge: {err}");
    }

    // Compile fused CUDA MoE kernel (csrc/cuda_moe.cu) when nvcc is available.
    let disable_cuda = env::var("OXIDE_DISABLE_CUDA")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    // macOS uses Metal via GGML; there is no CUDA toolchain to look up.
    if !disable_cuda && !is_macos {
        if let Some(cuda_root) = resolve_cuda_root() {
            let nvcc = cuda_root.join("bin").join("nvcc");
            let out_dir = env::var("OUT_DIR").expect("OUT_DIR not set");
            let obj_path = format!("{out_dir}/cuda_moe.o");
            let lib_path = format!("{out_dir}/liboxide_cuda_moe.a");

            let mut command = Command::new(&nvcc);
            command.args(["-O3", "-std=c++17"]);
            for arg in gencode_args(&nvcc) {
                command.arg(arg);
            }
            command.args([
                "--compiler-options",
                "-fPIC",
                "-c",
                "csrc/cuda_moe.cu",
                "-o",
                &obj_path,
            ]);

            let status = command.status().expect("failed to invoke nvcc");
            assert!(status.success(), "nvcc failed to compile csrc/cuda_moe.cu");

            let ar_status = Command::new("ar")
                .args(["rcs", &lib_path, &obj_path])
                .status()
                .expect("failed to invoke ar");
            assert!(ar_status.success(), "ar failed to archive liboxide_cuda_moe.a");

            // Prefer lib64; some distributions only ship lib.
            let cuda_lib_dir = {
                let lib64 = cuda_root.join("lib64");
                let lib = cuda_root.join("lib");
                if lib64.is_dir() {
                    lib64
                } else if lib.is_dir() {
                    lib
                } else {
                    lib64
                }
            };

            println!("cargo:rustc-link-search=native={out_dir}");
            println!("cargo:rustc-link-lib=static=oxide_cuda_moe");
            println!("cargo:rustc-link-search=native={}", cuda_lib_dir.display());
            println!("cargo:rustc-link-lib=dylib=cudart");
            println!(
                "cargo:rustc-link-arg=-Wl,-rpath,{}",
                cuda_lib_dir.display()
            );
            println!("cargo:rerun-if-changed=csrc/cuda_moe.cu");
            println!("cargo:rustc-cfg=oxide_cuda");
        }
    }

    println!(
        "cargo:rustc-link-search=native={}",
        llama_lib_dir.display()
    );
    println!(
        "cargo:rustc-link-search=native={}",
        ggml_lib_dir.display()
    );
    println!("cargo:rustc-link-lib=dylib=llama");
    println!("cargo:rustc-link-lib=dylib=ggml");
    let cpp_runtime = if is_macos { "c++" } else { "stdc++" };
    println!("cargo:rustc-link-lib=dylib={cpp_runtime}");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", llama_lib_dir.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", ggml_lib_dir.display());
    println!("cargo:rerun-if-changed=csrc/bridge.cpp");
}
