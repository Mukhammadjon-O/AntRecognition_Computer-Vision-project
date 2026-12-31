use crate::data::{digest, Sample};
use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;
use std::process::Command;

const WEIGHTS: &str = "https://huggingface.co/lmz/candle-resnet/resolve/cd40f1af03f724a924d924e47cdc83da13aae32d/resnet18.safetensors";
const ENCODER_HASH: &str = "694f673df6520a3158624e8a89af086f59923ee4cd7436fe5bc3bc71d295ad81";

fn fetch(url: &str, path: &Path, sha256: &str) -> Result<()> {
    if path.exists() {
        ensure!(
            digest(path)? == sha256,
            "Checksum mismatch at {}. Move the file aside before retrying.",
            path.display()
        );
        return Ok(());
    }
    let output = Command::new("curl")
        .args([
            "-q",
            "-fsSL",
            "--proto",
            "=https",
            "--retry",
            "3",
            "--connect-timeout",
            "30",
            // Give up on a stalled download, not on a slow one.
            "--speed-limit",
            "1000",
            "--speed-time",
            "60",
            url,
        ])
        .output()
        .context("Install curl to download the data or encoder")?;
    ensure!(
        output.status.success(),
        "Download failed for {url}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    ensure!(
        format!("{:x}", Sha256::digest(&output.stdout)) == sha256,
        "Unexpected content at {url}"
    );
    // Rename a complete file into place, so a full disk cannot leave half of one.
    let partial = path.with_extension("part");
    fs::write(&partial, &output.stdout)
        .and_then(|()| fs::rename(&partial, path))
        .inspect_err(|_| {
            let _ = fs::remove_file(&partial);
        })
        .with_context(|| format!("Cannot save {}", path.display()))
}

pub fn setup(training: bool) -> Result<()> {
    let model = Path::new("models/first");
    ensure!(
        model.join("head.safetensors").is_file(),
        "Run setup from the project root with models/first present"
    );
    fetch(WEIGHTS, &model.join("encoder.safetensors"), ENCODER_HASH)?;
    eprintln!("Verified the 512x512 encoder.");
    if training {
        let data = Path::new("data");
        let mut reader = csv::Reader::from_path(data.join("first.csv"))?;
        fs::create_dir_all(data.join("originals"))?;
        for (i, record) in reader.deserialize().enumerate() {
            let row: Sample = record?;
            let id = &row.specimen_id;
            ensure!(
                !id.is_empty()
                    && id
                        .bytes()
                        .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_'),
                "Invalid AntWeb specimen ID"
            );
            let source = format!("https://static.antweb.org/images/{id}/{id}_p_1_high.jpg");
            ensure!(
                row.source == source && row.path == Path::new(&format!("originals/{id}.jpg")),
                "Unexpected source or path for {id}"
            );
            fetch(&source, &data.join(row.path), &row.sha256)?;
            if (i + 1) % 25 == 0 {
                eprintln!("Verified {} original images.", i + 1);
            }
        }
    }
    Ok(())
}
