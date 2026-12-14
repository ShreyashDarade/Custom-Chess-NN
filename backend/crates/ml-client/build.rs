//! Compiles `proto/chess/ml/v1/ml_service.proto` with tonic + prost, using a vendored protoc.

use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR")?);
    // Inside the repo the proto lives at ../../../proto; a Docker build may copy it next to the crate.
    let candidates = [manifest.join("../../../proto"), manifest.join("proto")];
    let proto_root = candidates
        .iter()
        .find(|p| p.join("chess/ml/v1/ml_service.proto").exists())
        .cloned()
        .ok_or("cannot find proto/chess/ml/v1/ml_service.proto")?;
    let proto_file = proto_root.join("chess/ml/v1/ml_service.proto");
    println!("cargo:rerun-if-changed={}", proto_file.display());

    if std::env::var_os("PROTOC").is_none() {
        let protoc = protoc_bin_vendored::protoc_bin_path()?;
        // SAFETY: build scripts are single-threaded; nothing else reads the environment concurrently.
        unsafe { std::env::set_var("PROTOC", protoc) };
    }

    tonic_prost_build::configure()
        .build_client(true)
        .build_server(true)
        .type_attribute(
            ".",
            "#[derive(serde::Serialize, serde::Deserialize)] #[serde(default)]",
        )
        .compile_protos(&[proto_file], &[proto_root])?;
    Ok(())
}
