use std::path::Path;

const IK_LLAMA_ROOT: &str = "/home/weiss/AI/ik_llama.cpp";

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

    println!("cargo:rustc-link-search=native={llama_lib_dir}");
    println!("cargo:rustc-link-search=native={ggml_lib_dir}");
    println!("cargo:rustc-link-lib=dylib=llama");
    println!("cargo:rustc-link-lib=dylib=ggml");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{llama_lib_dir}");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{ggml_lib_dir}");
    println!("cargo:rerun-if-changed=csrc/bridge.cpp");
}
