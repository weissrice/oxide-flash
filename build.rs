use std::env;
use std::path::Path;
use std::process::Command;

const IK_LLAMA_ROOT: &str = "/home/weiss/AI/ik_llama.cpp";
const CUDA_ROOT: &str = "/opt/cuda";

fn main() {
    let include_dir = format!("{IK_LLAMA_ROOT}/include");
    let ggml_include_dir = format!("{IK_LLAMA_ROOT}/ggml/include");
    let llama_lib_dir = format!("{IK_LLAMA_ROOT}/build/src");
    let ggml_lib_dir = format!("{IK_LLAMA_ROOT}/build/ggml/src");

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
    let nvcc = format!("{CUDA_ROOT}/bin/nvcc");
    if Path::new(&nvcc).exists() {
        let out_dir = env::var("OUT_DIR").expect("OUT_DIR not set");
        let obj_path = format!("{out_dir}/cuda_moe.o");
        let lib_path = format!("{out_dir}/liboxide_cuda_moe.a");

        let status = Command::new(&nvcc)
            .args([
                "-O3",
                "-std=c++17",
                "-arch=sm_89",
                "--compiler-options",
                "-fPIC",
                "-c",
                "csrc/cuda_moe.cu",
                "-o",
                &obj_path,
            ])
            .status()
            .expect("failed to invoke nvcc");
        assert!(status.success(), "nvcc failed to compile csrc/cuda_moe.cu");

        let ar_status = Command::new("ar")
            .args(["rcs", &lib_path, &obj_path])
            .status()
            .expect("failed to invoke ar");
        assert!(ar_status.success(), "ar failed to archive liboxide_cuda_moe.a");

        println!("cargo:rustc-link-search=native={out_dir}");
        println!("cargo:rustc-link-lib=static=oxide_cuda_moe");
        println!("cargo:rustc-link-search=native={CUDA_ROOT}/lib64");
        println!("cargo:rustc-link-lib=dylib=cudart");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{CUDA_ROOT}/lib64");
        println!("cargo:rerun-if-changed=csrc/cuda_moe.cu");
    }

    println!("cargo:rustc-link-search=native={llama_lib_dir}");
    println!("cargo:rustc-link-search=native={ggml_lib_dir}");
    println!("cargo:rustc-link-lib=dylib=llama");
    println!("cargo:rustc-link-lib=dylib=ggml");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{llama_lib_dir}");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{ggml_lib_dir}");
    println!("cargo:rerun-if-changed=csrc/bridge.cpp");
}
