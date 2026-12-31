use anyhow::{bail, ensure, Context, Result};
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Sample {
    pub path: PathBuf,
    pub species: String,
    pub specimen_id: String,
    #[serde(default)]
    pub split: String,
    #[serde(default)]
    pub sha256: String,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub license: String,
    #[serde(default)]
    pub credit: String,
    #[serde(default)]
    pub specimen_url: String,
    #[serde(default)]
    pub gbif_url: String,
}

pub fn digest(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("Cannot open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 65536];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

pub fn read_manifest(path: &Path) -> Result<Vec<Sample>> {
    let base = path.parent().unwrap_or(Path::new("."));
    let mut reader = csv::Reader::from_path(path)?;
    let mut samples = Vec::new();
    for record in reader.deserialize() {
        let mut sample: Sample = record?;
        // A stray space must not create a second species, or hide that two
        // photos show the same specimen.
        for field in [
            &mut sample.species,
            &mut sample.specimen_id,
            &mut sample.split,
            &mut sample.sha256,
        ] {
            *field = field.trim().to_owned();
        }
        if sample.path.is_relative() {
            sample.path = base.join(&sample.path);
        }
        sample.path = fs::canonicalize(&sample.path)
            .with_context(|| format!("Image missing: {}", sample.path.display()))?;
        ensure!(
            !sample.species.is_empty() && !sample.specimen_id.is_empty(),
            "species and specimen_id must be nonempty"
        );
        samples.push(sample);
    }
    ensure!(!samples.is_empty(), "Manifest has no images");
    Ok(samples)
}

pub fn audit(samples: &mut [Sample], require_splits: bool) -> Result<Vec<String>> {
    let mut specimens = HashMap::new();
    let mut paths = BTreeSet::new();
    let mut hashes = HashMap::new();
    let mut pixels = HashMap::new();
    let mut counts = BTreeMap::<(String, String), usize>::new();
    let mut classes = BTreeSet::new();
    for sample in samples.iter_mut() {
        ensure!(
            paths.insert(sample.path.clone()),
            "Repeated image path: {}",
            sample.path.display()
        );
        if require_splits {
            ensure!(
                matches!(sample.split.as_str(), "train" | "val" | "test"),
                "Invalid split for {}",
                sample.path.display()
            );
        }
        let identity = (sample.species.clone(), sample.split.clone());
        if let Some(previous) = specimens.insert(sample.specimen_id.clone(), identity.clone()) {
            ensure!(
                previous == identity,
                "Specimen {} has conflicting species or leaks across splits",
                sample.specimen_id
            );
        }
        let hash = digest(&sample.path)?;
        ensure!(
            sample.sha256.is_empty() || sample.sha256.eq_ignore_ascii_case(&hash),
            "Image changed after preparation: {}",
            sample.path.display()
        );
        ensure!(
            hashes.insert(hash.clone(), sample.path.clone()).is_none(),
            "Duplicate image bytes: {}",
            sample.path.display()
        );
        let image = crate::features::decode(&sample.path)?;
        let mut hasher = Sha256::new();
        hasher.update(image.width().to_le_bytes());
        hasher.update(image.height().to_le_bytes());
        hasher.update(image.as_raw());
        let pixel_hash = format!("{:x}", hasher.finalize());
        ensure!(
            pixels.insert(pixel_hash, sample.path.clone()).is_none(),
            "Duplicate decoded pixels: {}",
            sample.path.display()
        );
        sample.sha256 = hash;
        classes.insert(sample.species.clone());
        *counts
            .entry((sample.species.clone(), sample.split.clone()))
            .or_default() += 1;
    }
    ensure!(classes.len() >= 2, "At least two species are required");
    if require_splits {
        for class in &classes {
            for split in ["train", "val", "test"] {
                ensure!(
                    counts.contains_key(&(class.clone(), split.to_owned())),
                    "Species {class} has no images in {split}"
                );
            }
        }
    }
    Ok(classes.into_iter().collect())
}

pub fn assign_splits(samples: &mut [Sample], seed: u64) -> Result<()> {
    ensure!(
        samples.iter().all(|s| s.split.is_empty()),
        "prepare expects empty splits; use cache to audit an existing split manifest"
    );
    audit(samples, false)?;
    let mut groups = BTreeMap::<String, BTreeSet<String>>::new();
    for sample in samples.iter() {
        groups
            .entry(sample.species.clone())
            .or_default()
            .insert(sample.specimen_id.clone());
    }
    let mut rng = StdRng::seed_from_u64(seed);
    let mut assigned = HashMap::new();
    for (species, specimens) in groups {
        let mut specimens: Vec<_> = specimens.into_iter().collect();
        let n = specimens.len();
        if n < 3 {
            bail!(
                "Species {species} needs at least three independent specimens for train/val/test"
            );
        }
        specimens.shuffle(&mut rng);
        let val = ((n as f64 * 0.15).round() as usize).max(1);
        let test = ((n as f64 * 0.15).round() as usize).max(1);
        for (i, specimen) in specimens.into_iter().enumerate() {
            let split = if i < val {
                "val"
            } else if i < val + test {
                "test"
            } else {
                "train"
            };
            assigned.insert(specimen, split.to_owned());
        }
    }
    for sample in samples {
        sample.split = assigned[&sample.specimen_id].clone();
    }
    Ok(())
}

pub fn prepare(input: &Path, output: &Path, seed: u64) -> Result<()> {
    ensure!(
        !output.exists(),
        "Output already exists: {}",
        output.display()
    );
    let mut samples = read_manifest(input)?;
    assign_splits(&mut samples, seed)?;
    let write = || -> Result<()> {
        let mut writer = csv::Writer::from_path(output)?;
        for sample in samples {
            writer.serialize(sample)?;
        }
        writer.flush()?;
        Ok(())
    };
    write().inspect_err(|_| {
        // Half a manifest would look like a complete one and block a retry.
        let _ = fs::remove_file(output);
    })
}

pub fn in_new_directory<T>(path: &Path, work: impl FnOnce() -> Result<T>) -> Result<T> {
    fs::create_dir(path)
        .with_context(|| format!("Choose a new output directory: {}", path.display()))?;
    work().inspect_err(|_| {
        if let Err(error) = fs::remove_dir_all(path) {
            eprintln!(
                "Could not remove unfinished output {}: {error}",
                path.display()
            );
        }
    })
}

pub fn export_test(manifest: &Path, output: &Path) -> Result<()> {
    let mut samples = read_manifest(manifest)?;
    audit(&mut samples, true)?;
    in_new_directory(output, || {
        let mut writer = csv::Writer::from_path(output.join("labels.csv"))?;
        let mut test: Vec<_> = samples.into_iter().filter(|r| r.split == "test").collect();
        test.shuffle(&mut StdRng::seed_from_u64(42));
        for (i, mut row) in test.into_iter().enumerate() {
            let name = format!("ant_{:03}.png", i + 1);
            let path = output.join(&name);
            crate::features::letterbox(&row.path)?.save(&path)?;
            row.path = name.into();
            row.sha256 = digest(&path)?;
            writer.serialize(row)?;
        }
        writer.flush()?;
        Ok(())
    })
}
