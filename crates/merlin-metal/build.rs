use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let shader_dir = PathBuf::from("shaders");
    println!("cargo:rerun-if-changed=shaders");

    let mut shader_files: Vec<PathBuf> = fs::read_dir(&shader_dir)
        .expect("failed to read shaders/ directory")
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext == "metal"))
        .collect();
    shader_files.sort();
    assert!(
        !shader_files.is_empty(),
        "no .metal shader files found in shaders/"
    );

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let mut air_paths = Vec::with_capacity(shader_files.len());

    for shader_path in &shader_files {
        println!("cargo:rerun-if-changed={}", shader_path.display());
        let stem = shader_path
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("invalid shader file name");
        let air_path = out_dir.join(format!("{stem}.air"));

        let mut metal_cmd = Command::new("xcrun");
        metal_cmd.args(["-sdk", "macosx", "metal", "-O3", "-std=metal3.2"]);
        // Preserve IEEE NaN/Inf semantics for sampling, fused lm_head reductions,
        // quantized codecs/reductions, and Cauchy-Schwarz BF8+M4 comparisons.
        if stem == "sample"
            || stem == "mlp_head"
            || stem == "bf12"
            || stem == "quant"
            || stem == "inkling2"
        {
            metal_cmd.arg("-fno-fast-math");
        }
        let status = metal_cmd
            .arg("-c")
            .arg(shader_path)
            .arg("-o")
            .arg(&air_path)
            .status()
            .expect("failed to invoke `xcrun metal` (is Xcode / Metal toolchain installed?)");
        assert!(
            status.success(),
            "Metal shader compilation failed for {}",
            shader_path.display()
        );
        air_paths.push(air_path);
    }

    let metallib_path = out_dir.join("merlin.metallib");
    let mut cmd = Command::new("xcrun");
    cmd.args(["-sdk", "macosx", "metallib"]);
    for air in &air_paths {
        cmd.arg(air);
    }
    cmd.arg("-o").arg(&metallib_path);
    let status = cmd.status().expect("failed to invoke `xcrun metallib`");
    assert!(status.success(), "Metal metallib linking failed");
}
