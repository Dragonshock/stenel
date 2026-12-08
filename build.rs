use std::path::{Path, PathBuf};

const SHERPA_STATIC_LIBS: &[&str] = &[
    "sherpa-onnx-c-api",
    "sherpa-onnx-core",
    "kaldi-native-fbank-core",
    "kissfft-float",
    "sherpa-onnx-kaldifst-core",
    "sherpa-onnx-fstfar",
    "sherpa-onnx-fst",
    "kaldi-decoder-core",
    "kaldi-native-io-core",
    "kaldi-hmm-gmm-core",
    "ssentencepiece_core",
    "utf8proc",
    "onnxruntime",
];

fn has_all_archives(lib_dir: &Path) -> bool {
    SHERPA_STATIC_LIBS
        .iter()
        .all(|lib| lib_dir.join(format!("lib{lib}.a")).is_file())
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=SHERPA_ONNX_VENDOR_DIR");

    let manifest_dir =
        PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set"));

    let local_vendor_dir = manifest_dir.join("vendor").join("sherpa-onnx");
    let local_lib_dir = local_vendor_dir.join("lib");
    println!("cargo:rerun-if-changed={}", local_lib_dir.display());

    // Local development fallback: ../v1/helper/vendor/sherpa-onnx (relative to repo root).
    let sibling_v1_vendor_dir = manifest_dir.parent().map(|code_root| {
        code_root
            .join("v1")
            .join("helper")
            .join("vendor")
            .join("sherpa-onnx")
    });

    // Resolution order:
    // 1. SHERPA_ONNX_VENDOR_DIR
    // 2. <repo>/vendor/sherpa-onnx
    // 3. ../v1/helper/vendor/sherpa-onnx
    let vendor_dir = if let Some(override_dir) = std::env::var_os("SHERPA_ONNX_VENDOR_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
    {
        override_dir
    } else if has_all_archives(&local_lib_dir) {
        local_vendor_dir
    } else if let Some(ref v1_dir) = sibling_v1_vendor_dir {
        let v1_lib_dir = v1_dir.join("lib");
        if has_all_archives(&v1_lib_dir) {
            v1_dir.clone()
        } else {
            local_vendor_dir
        }
    } else {
        local_vendor_dir
    };

    let vendor_lib_dir = vendor_dir.join("lib");
    println!("cargo:rerun-if-changed={}", vendor_lib_dir.display());

    for lib in SHERPA_STATIC_LIBS {
        let archive = vendor_lib_dir.join(format!("lib{lib}.a"));
        assert!(
            archive.is_file(),
            "missing sherpa-onnx static archive {}; run scripts/fetch-sherpa-onnx.sh or set SHERPA_ONNX_VENDOR_DIR",
            archive.display()
        );
    }

    println!("cargo:rustc-link-search=native={}", vendor_lib_dir.display());
    // Use `static:-bundle` so cargo tests / Rust binaries link the vendored archives
    // directly while `libemacs_speech_core.a` (staticlib) avoids duplicating ~100 MB
    // of third-party archives already linked by the Swift app bundle build script.
    for lib in SHERPA_STATIC_LIBS {
        println!("cargo:rustc-link-lib=static:-bundle={lib}");
    }
    println!("cargo:rustc-link-lib=dylib=c++");
    println!("cargo:rustc-link-lib=framework=Foundation");
}
