use ant_cv::data::{self, Sample};
use ant_cv::features::{self, CacheMetadata, FeatureRow, FeatureStore, DIM, PIPELINE, SIZE};
use ant_cv::learning::{self, TrainConfig};
use ant_cv::metrics;
use image::{Rgb, RgbImage};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

fn samples(root: &Path) -> Vec<Sample> {
    let mut result = Vec::new();
    for class in 0..2 {
        for specimen in 0..5 {
            for view in 0..2 {
                let path = root.join(format!("{class}_{specimen}_{view}.png"));
                let image = RgbImage::from_fn(80 + specimen, 40 + view, |x, y| {
                    Rgb([
                        (x + class * 80 + specimen * 5) as u8,
                        (y + view * 50) as u8,
                        (class * 100 + specimen * 20 + view) as u8,
                    ])
                });
                image.save(&path).unwrap();
                result.push(Sample {
                    path,
                    species: format!("Genus species{class}"),
                    specimen_id: format!("specimen-{class}-{specimen}"),
                    split: String::new(),
                    sha256: String::new(),
                    source: String::new(),
                    license: String::new(),
                    credit: String::new(),
                    specimen_url: String::new(),
                    gbif_url: String::new(),
                });
            }
        }
    }
    result
}

#[test]
fn specimen_splits_are_reproducible_and_disjoint() {
    let temp = tempfile::tempdir().unwrap();
    let mut first = samples(temp.path());
    let mut second = first.clone();
    data::assign_splits(&mut first, 42).unwrap();
    data::assign_splits(&mut second, 42).unwrap();
    assert_eq!(
        first.iter().map(|s| &s.split).collect::<Vec<_>>(),
        second.iter().map(|s| &s.split).collect::<Vec<_>>()
    );
    let mut specimens = HashMap::new();
    for sample in &first {
        if let Some(old) = specimens.insert(&sample.specimen_id, &sample.split) {
            assert_eq!(old, &sample.split);
        }
    }
    for species in ["Genus species0", "Genus species1"] {
        let splits: HashSet<_> = first
            .iter()
            .filter(|s| s.species == species)
            .map(|s| s.split.as_str())
            .collect();
        assert_eq!(splits, HashSet::from(["train", "val", "test"]));
    }
    data::audit(&mut first, true).unwrap();
}

#[test]
fn leakage_duplicates_and_changed_images_are_rejected() {
    let temp = tempfile::tempdir().unwrap();
    let mut data = samples(temp.path());
    data::assign_splits(&mut data, 42).unwrap();
    let mut leaked = data.clone();
    leaked[0].split = if leaked[1].split == "train" {
        "val"
    } else {
        "train"
    }
    .into();
    assert!(data::audit(&mut leaked, true).is_err());
    let duplicate = temp.path().join("duplicate.png");
    fs::copy(&data[0].path, &duplicate).unwrap();
    let mut repeated = data.clone();
    repeated[1].path = duplicate;
    repeated[1].sha256.clear();
    assert!(data::audit(&mut repeated, true).is_err());
    std::fs::OpenOptions::new()
        .append(true)
        .open(&repeated[1].path)
        .unwrap()
        .write_all(b"different-file-same-pixels")
        .unwrap();
    assert!(data::audit(&mut repeated, true).is_err());
    data[0].sha256 = "incorrect".into();
    assert!(data::audit(&mut data, true).is_err());
}

#[test]
fn stray_spaces_and_uppercase_hashes_in_a_manifest_are_harmless() {
    let temp = tempfile::tempdir().unwrap();
    let mut rows = samples(temp.path());
    rows[0].species += " ";
    rows[0].specimen_id += " ";
    rows[0].sha256 = data::digest(&rows[0].path).unwrap().to_uppercase();
    let manifest = temp.path().join("raw.csv");
    let mut writer = csv::Writer::from_path(&manifest).unwrap();
    for row in &rows {
        writer.serialize(row).unwrap();
    }
    writer.flush().unwrap();
    let mut read = data::read_manifest(&manifest).unwrap();
    assert_eq!(read[0].specimen_id, read[1].specimen_id);
    data::assign_splits(&mut read, 42).unwrap();
    assert_eq!(read[0].split, read[1].split);
    assert_eq!(data::audit(&mut read, true).unwrap().len(), 2);
}

#[test]
fn a_damaged_photo_is_named_in_the_error() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("broken.png");
    RgbImage::from_fn(64, 64, |x, y| Rgb([x as u8, y as u8, (x * y) as u8]))
        .save(&path)
        .unwrap();
    let bytes = fs::read(&path).unwrap();
    fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();
    let error = features::decode(&path).unwrap_err();
    assert!(error.to_string().contains("broken.png"));
}

#[test]
fn transparent_photos_are_refused_but_opaque_alpha_is_fine() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("cutout.png");
    let mut image = image::RgbaImage::from_pixel(16, 16, image::Rgba([90, 60, 30, 255]));
    image.save(&path).unwrap();
    assert_eq!(
        features::decode(&path).unwrap().get_pixel(0, 0),
        &Rgb([90, 60, 30])
    );
    image.put_pixel(0, 0, image::Rgba([0, 0, 0, 0]));
    image.save(&path).unwrap();
    let error = format!("{:#}", features::decode(&path).unwrap_err());
    assert!(error.contains("transparent"), "{error}");
}

#[cfg(target_os = "linux")]
#[test]
fn failed_prepare_leaves_no_manifest() {
    use std::os::unix::ffi::OsStrExt;
    let temp = tempfile::tempdir().unwrap();
    // A folder name that is not UTF-8 cannot be written to the manifest.
    let folder = temp.path().join(std::ffi::OsStr::from_bytes(b"photos\xff"));
    fs::create_dir(&folder).unwrap();
    let mut text = String::from("path,species,specimen_id\n");
    for row in samples(&folder) {
        let name = row.path.file_name().unwrap().to_str().unwrap();
        text += &format!("{name},{},{}\n", row.species, row.specimen_id);
    }
    fs::write(folder.join("raw.csv"), text).unwrap();
    let output = temp.path().join("manifest.csv");
    assert!(data::prepare(&folder.join("raw.csv"), &output, 42).is_err());
    assert!(!output.exists());
}

#[test]
fn preprocessing_preserves_geometry_and_flips_consistently() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("wide.png");
    RgbImage::from_fn(80, 40, |x, _| {
        if x < 40 {
            Rgb([255, 0, 0])
        } else {
            Rgb([0, 0, 255])
        }
    })
    .save(&path)
    .unwrap();
    let a = features::preprocess(&path, false).unwrap();
    let b = features::preprocess(&path, true).unwrap();
    assert_eq!(a.len(), 3 * SIZE * SIZE);
    assert!(a.iter().all(|v| v.is_finite()));
    for c in 0..3 {
        for y in 0..SIZE {
            for x in 0..SIZE {
                assert_eq!(
                    a[c * SIZE * SIZE + y * SIZE + x],
                    b[c * SIZE * SIZE + y * SIZE + SIZE - 1 - x]
                );
            }
        }
    }
    assert!((a[0] - (124. / 255. - 0.485) / 0.229).abs() < 1e-6);
}

#[test]
fn metrics_match_known_confusion_matrix_and_handle_large_logits() {
    let m = metrics::from_logits(
        &[0, 0, 1, 1],
        &[vec![2., 0.], vec![0., 2.], vec![0., 2.], vec![0., 2.]],
        2,
    )
    .unwrap();
    assert_eq!(m.confusion_matrix, vec![vec![1, 1], vec![0, 2]]);
    assert_eq!(m.accuracy, 0.75);
    assert_eq!(m.balanced_accuracy, 0.75);
    assert!((m.macro_f1 - (2. / 3. + 4. / 5.) / 2.).abs() < 1e-9);
    assert_eq!(metrics::argmax(&[1., 1.]), 0);
    let p = metrics::probabilities(&[10000., 9999.]).unwrap();
    assert!((p.iter().sum::<f32>() - 1.).abs() < 1e-6);
    let extreme =
        metrics::from_logits(&[0, 1], &[vec![10000., -10000.], vec![10000., -10000.]], 2).unwrap();
    assert!((extreme.loss - 10000.).abs() < 1e-6);
    assert!(metrics::probabilities(&[f32::NAN, 0.]).is_err());
}

#[test]
fn ten_class_head_trains_reloads_and_detects_corrupted_cache() {
    let temp = tempfile::tempdir().unwrap();
    let cache = temp.path().join("cache");
    fs::create_dir(&cache).unwrap();
    fs::write(cache.join("encoder.safetensors"), b"synthetic-test-encoder").unwrap();
    let classes: Vec<_> = (0..10).map(|i| format!("Genus species{i}")).collect();
    let mut rows = Vec::new();
    let mut file = File::create(cache.join("features.bin")).unwrap();
    for split in ["train", "val", "test"] {
        for (label, species) in classes.iter().enumerate() {
            let mut feature = vec![0f32; DIM];
            feature[label] = 4.;
            for value in feature {
                file.write_all(&value.to_le_bytes()).unwrap();
            }
            rows.push(FeatureRow {
                label,
                flipped: false,
                sample: Sample {
                    path: format!("{split}-{label}.png").into(),
                    species: species.clone(),
                    specimen_id: format!("{split}-{label}"),
                    split: split.into(),
                    sha256: String::new(),
                    source: String::new(),
                    license: String::new(),
                    credit: String::new(),
                    specimen_url: String::new(),
                    gbif_url: String::new(),
                },
            });
        }
    }
    drop(file);
    let metadata = CacheMetadata {
        version: features::FORMAT_VERSION.into(),
        architecture: "resnet18-imagenet-frozen".into(),
        preprocessing: PIPELINE.into(),
        dimension: DIM,
        image_size: SIZE,
        encoder_sha256: data::digest(&cache.join("encoder.safetensors")).unwrap(),
        features_sha256: data::digest(&cache.join("features.bin")).unwrap(),
        classes,
        rows,
    };
    fs::write(
        cache.join("cache.json"),
        serde_json::to_vec(&metadata).unwrap(),
    )
    .unwrap();
    let output = temp.path().join("run");
    let config = TrainConfig {
        epochs: 8,
        batch: 7,
        learning_rate: 0.05,
        patience: 4,
        seed: 42,
    };
    learning::train(&cache, &output, config.clone()).unwrap();
    let evaluation = learning::evaluate(&cache, &output, "test", 7).unwrap();
    assert_eq!(evaluation.samples, 10);
    assert_eq!(evaluation.accuracy, 1.);
    assert_eq!(evaluation.macro_f1, 1.);
    assert!(learning::load_metadata(&output).unwrap().selected_epoch > 0);
    assert!(learning::train(&cache, &output, config).is_err());
    fs::write(output.join("head.safetensors"), b"corrupt").unwrap();
    assert!(learning::load_metadata(&output).is_err());
    let mut corrupted = fs::read(cache.join("features.bin")).unwrap();
    corrupted[0] ^= 1;
    fs::write(cache.join("features.bin"), corrupted).unwrap();
    assert!(FeatureStore::open(&cache).is_err());
    fs::write(cache.join("features.bin"), b"truncated").unwrap();
    assert!(FeatureStore::open(&cache).is_err());
}

#[test]
fn failed_output_is_removed_and_existing_output_is_kept() {
    let temp = tempfile::tempdir().unwrap();
    let output = temp.path().join("out");
    let failed: anyhow::Result<()> = data::in_new_directory(&output, || {
        fs::write(output.join("partial.bin"), b"half")?;
        anyhow::bail!("interrupted")
    });
    assert!(failed.is_err());
    assert!(!output.exists());

    fs::create_dir(&output).unwrap();
    fs::write(output.join("keep.txt"), b"mine").unwrap();
    assert!(data::in_new_directory(&output, || Ok(())).is_err());
    assert!(output.join("keep.txt").exists());
}

#[test]
#[ignore]
fn pretrained_encoder_pipeline() {
    let weights = std::env::var("ANT_CV_TEST_ENCODER")
        .expect("Set ANT_CV_TEST_ENCODER to resnet18.safetensors");
    let temp = tempfile::tempdir().unwrap();
    let mut samples = samples(temp.path());
    samples.retain(|s| {
        s.specimen_id.ends_with("-0")
            || s.specimen_id.ends_with("-1")
            || s.specimen_id.ends_with("-2")
    });
    samples.retain(|s| {
        !s.path
            .file_stem()
            .unwrap()
            .to_str()
            .unwrap()
            .ends_with("_1")
    });
    data::assign_splits(&mut samples, 42).unwrap();
    let manifest = temp.path().join("manifest.csv");
    let mut writer = csv::Writer::from_path(&manifest).unwrap();
    for sample in &samples {
        writer.serialize(sample).unwrap();
    }
    writer.flush().unwrap();
    let cache = temp.path().join("cache");
    features::build_cache(&manifest, Path::new(&weights), &cache, 2, "cpu", true).unwrap();
    let store = FeatureStore::open(&cache).unwrap();
    assert_eq!(store.metadata.rows.len(), 8);
    assert!(store
        .metadata
        .rows
        .iter()
        .filter(|r| r.flipped)
        .all(|r| r.sample.split == "train"));
    let output = temp.path().join("run");
    learning::train(
        &cache,
        &output,
        TrainConfig {
            epochs: 2,
            batch: 3,
            learning_rate: 0.001,
            patience: 2,
            seed: 42,
        },
    )
    .unwrap();
    let m = learning::evaluate(&cache, &output, "test", 3).unwrap();
    assert_eq!(m.samples, 2);
    let folder = temp.path().join("test-images");
    data::export_test(&manifest, &folder).unwrap();
    let report = learning::test_images(&output, &folder, "cpu").unwrap();
    assert_eq!(report.metrics.confusion_matrix, m.confusion_matrix);
    assert_eq!(report.predictions.len(), 2);
    let result = learning::predict(&output, &samples[0].path, "cpu", 5, 1.).unwrap();
    assert_eq!(result.candidates.len(), 2);
    assert!((result.candidates.iter().map(|c| c.score).sum::<f32>() - 1.).abs() < 1e-6);
    assert!(!result.accepted);
    assert!(result.scientific_name.is_none());
}

#[test]
fn exported_test_images_match_original_inputs_and_keep_credits() {
    assert_eq!(SIZE, 512);
    let temp = tempfile::tempdir().unwrap();
    let mut samples = samples(temp.path());
    data::assign_splits(&mut samples, 42).unwrap();
    let manifest = temp.path().join("manifest.csv");
    let mut writer = csv::Writer::from_path(&manifest).unwrap();
    for row in &mut samples {
        row.credit = format!("source for {}", row.specimen_id);
        writer.serialize(row).unwrap();
    }
    writer.flush().unwrap();
    let output = temp.path().join("export");
    data::export_test(&manifest, &output).unwrap();
    assert!(data::export_test(&manifest, &output).is_err());
    let mut rows = data::read_manifest(&output.join("labels.csv")).unwrap();
    assert_eq!(
        rows.len(),
        samples.iter().filter(|r| r.split == "test").count()
    );
    data::audit(&mut rows, false).unwrap();
    for row in rows {
        assert_eq!(row.split, "test");
        assert_eq!(image::image_dimensions(&row.path).unwrap(), (512, 512));
        assert_eq!(row.credit, format!("source for {}", row.specimen_id));
        let exported = features::preprocess(&row.path, false).unwrap();
        assert!(samples.iter().any(|s| s.specimen_id == row.specimen_id
            && s.species == row.species
            && s.split == "test"
            && features::preprocess(&s.path, false).unwrap() == exported));
    }
}
