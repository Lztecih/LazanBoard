//! Compiles the small Objective-C files that talk to the GPU and the Neural Engine.
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let out = std::env::var("OUT_DIR").unwrap();
    let objs = ["gpu", "rows", "ane", "native"].map(|f| (format!("src/{f}.m"), format!("{out}/{f}.o")));
    let lib = format!("{out}/libaoigpu.a");
    let ok = |c: &mut Command| assert!(c.status().expect("cannot run compiler").success());
    for (src, obj) in &objs {
        println!("cargo:rerun-if-changed={src}");
        ok(Command::new("clang").args(["-O2", "-fobjc-arc", "-Wall", "-c", src, "-o", obj]));
    }
    let _ = std::fs::remove_file(&lib);
    ok(Command::new("ar").args(["crs", &lib]).args(objs.iter().map(|x| &x.1)));
    println!("cargo:rustc-link-search=native={out}");
    println!("cargo:rustc-link-lib=static=aoigpu");
    for f in ["Foundation", "Metal", "MetalPerformanceShaders", "MetalPerformanceShadersGraph", "CoreML", "CoreVideo"] {
        println!("cargo:rustc-link-lib=framework={f}");
    }
}
