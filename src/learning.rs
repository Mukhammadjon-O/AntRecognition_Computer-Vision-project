use crate::data;
use crate::features::{self, CacheMetadata, FeatureStore, DIM, PIPELINE, SIZE};
use crate::metrics::{self, Metrics};
use crate::names;
use anyhow::{ensure, Result};
use candle_core::{DType, Device, Module, Var};
use candle_nn::{Linear, Optimizer, ParamsAdamW, VarBuilder};
use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct TrainConfig {
    pub epochs: usize,
    pub batch: usize,
    pub learning_rate: f64,
    pub patience: usize,
    pub seed: u64,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct ModelMetadata {
    pub version: String,
    pub architecture: String,
    pub preprocessing: String,
    pub dimension: usize,
    pub image_size: usize,
    pub encoder_sha256: String,
    pub head_sha256: String,
    pub classes: Vec<String>,
    pub selected_epoch: usize,
    pub validation: Metrics,
    pub training: TrainConfig,
}

#[derive(Serialize)]
struct Epoch {
    epoch: usize,
    train_loss: f64,
    validation: Metrics,
}

fn evaluate_head(
    store: &mut FeatureStore,
    head: &Linear,
    split: &str,
    batch: usize,
) -> Result<Metrics> {
    let indices = store.indices(split);
    let mut labels = Vec::new();
    let mut logits = Vec::new();
    for chunk in indices.chunks(batch) {
        let (x, y) = store.batch(chunk)?;
        labels.extend(y.to_vec1::<u32>()?.into_iter().map(|v| v as usize));
        logits.extend(head.forward(&x)?.to_vec2::<f32>()?);
    }
    metrics::from_logits(&labels, &logits, store.metadata.classes.len())
}

pub fn train(cache: &Path, output: &Path, config: TrainConfig) -> Result<()> {
    ensure!(
        config.epochs > 0 && config.patience > 0,
        "epochs and patience must be positive"
    );
    ensure!(
        (1..=1024).contains(&config.batch),
        "Head batch must be between 1 and 1024"
    );
    ensure!(
        config.learning_rate.is_finite() && config.learning_rate > 0.,
        "Learning rate must be finite and positive"
    );
    let mut store = FeatureStore::open(cache)?;
    ensure!(
        data::digest(&cache.join("encoder.safetensors"))? == store.metadata.encoder_sha256,
        "Encoder checksum mismatch"
    );
    let mut indices = store.indices("train");
    ensure!(!indices.is_empty(), "Training split is empty");
    let classes = store.metadata.classes.len();
    for split in ["train", "val", "test"] {
        for c in 0..classes {
            ensure!(
                store
                    .metadata
                    .rows
                    .iter()
                    .any(|r| r.label == c && r.sample.split == split),
                "Class {} missing in {split}",
                store.metadata.classes[c]
            );
        }
    }
    data::in_new_directory(output, || {
        fs::copy(
            cache.join("encoder.safetensors"),
            output.join("encoder.safetensors"),
        )?;
        fs::write(
            output.join("config.json"),
            serde_json::to_vec_pretty(&config)?,
        )?;
        let mut rng = StdRng::seed_from_u64(config.seed);
        let weights: Vec<f32> = (0..classes * DIM)
            .map(|_| rng.gen_range(-0.01f32..0.01))
            .collect();
        let weight = Var::from_vec(weights, (classes, DIM), &Device::Cpu)?;
        let bias = Var::zeros(classes, DType::F32, &Device::Cpu)?;
        let head = Linear::new(weight.as_tensor().clone(), Some(bias.as_tensor().clone()));
        let mut optimizer = candle_nn::AdamW::new(
            vec![weight.clone(), bias.clone()],
            ParamsAdamW {
                lr: config.learning_rate,
                weight_decay: 1e-4,
                ..Default::default()
            },
        )?;
        let mut best_f1 = -1.;
        let mut best_loss = f64::INFINITY;
        let mut stale = 0;
        let mut history = Vec::new();
        for epoch in 1..=config.epochs {
            indices.shuffle(&mut rng);
            let mut total_loss = 0.;
            for chunk in indices.chunks(config.batch) {
                let (x, labels) = store.batch(chunk)?;
                let loss = candle_nn::loss::cross_entropy(&head.forward(&x)?, &labels)?;
                let value = loss.to_scalar::<f32>()? as f64;
                ensure!(value.is_finite(), "Training diverged; reduce learning rate");
                total_loss += value * chunk.len() as f64;
                optimizer.backward_step(&loss)?;
            }
            let validation = evaluate_head(&mut store, &head, "val", config.batch)?;
            eprintln!(
                "epoch={epoch} train_loss={:.5} val_loss={:.5} macro_f1={:.5}",
                total_loss / indices.len() as f64,
                validation.loss,
                validation.macro_f1
            );
            let improved = validation.macro_f1 > best_f1
                || (validation.macro_f1 == best_f1 && validation.loss < best_loss);
            if improved {
                best_f1 = validation.macro_f1;
                best_loss = validation.loss;
                stale = 0;
                let tensors = HashMap::from([
                    ("weight".to_owned(), weight.as_tensor().detach()),
                    ("bias".to_owned(), bias.as_tensor().detach()),
                ]);
                candle_core::safetensors::save(&tensors, output.join("head.safetensors"))?;
                let metadata = ModelMetadata {
                    version: features::FORMAT_VERSION.into(),
                    architecture: store.metadata.architecture.clone(),
                    preprocessing: PIPELINE.into(),
                    dimension: DIM,
                    image_size: SIZE,
                    encoder_sha256: store.metadata.encoder_sha256.clone(),
                    head_sha256: data::digest(&output.join("head.safetensors"))?,
                    classes: store.metadata.classes.clone(),
                    selected_epoch: epoch,
                    validation: validation.clone(),
                    training: config.clone(),
                };
                fs::write(
                    output.join("model.json"),
                    serde_json::to_vec_pretty(&metadata)?,
                )?;
            } else {
                stale += 1;
            }
            history.push(Epoch {
                epoch,
                train_loss: total_loss / indices.len() as f64,
                validation,
            });
            fs::write(
                output.join("history.json"),
                serde_json::to_vec_pretty(&history)?,
            )?;
            if stale >= config.patience {
                break;
            }
        }
        Ok(())
    })
}

pub fn load_metadata(path: &Path) -> Result<ModelMetadata> {
    let metadata: ModelMetadata = serde_json::from_slice(&fs::read(path.join("model.json"))?)?;
    ensure!(
        metadata.version == features::FORMAT_VERSION
            && metadata.architecture == "resnet18-imagenet-frozen"
            && metadata.preprocessing == PIPELINE
            && metadata.dimension == DIM
            && metadata.image_size == SIZE,
        "Incompatible model"
    );
    ensure!(
        metadata.classes.len() >= 2 && metadata.classes.windows(2).all(|w| w[0] < w[1]),
        "Invalid model classes"
    );
    ensure!(
        data::digest(&path.join("head.safetensors"))? == metadata.head_sha256,
        "Classifier checksum mismatch"
    );
    Ok(metadata)
}

fn load_head(path: &Path, classes: usize) -> Result<Linear> {
    let vb = VarBuilder::from_buffered_safetensors(
        fs::read(path.join("head.safetensors"))?,
        DType::F32,
        &Device::Cpu,
    )?;
    Ok(candle_nn::linear(DIM, classes, vb)?)
}

fn check_compatibility(cache: &CacheMetadata, model: &ModelMetadata) -> Result<()> {
    ensure!(
        cache.classes == model.classes && cache.encoder_sha256 == model.encoder_sha256,
        "Cache uses different classes or encoder weights"
    );
    Ok(())
}

pub fn evaluate(cache: &Path, model: &Path, split: &str, batch: usize) -> Result<Metrics> {
    ensure!(
        matches!(split, "val" | "test"),
        "Evaluation split must be val or test"
    );
    ensure!((1..=1024).contains(&batch), "Invalid evaluation batch");
    let mut store = FeatureStore::open(cache)?;
    let metadata = load_metadata(model)?;
    check_compatibility(&store.metadata, &metadata)?;
    let head = load_head(model, metadata.classes.len())?;
    evaluate_head(&mut store, &head, split, batch)
}

#[derive(Serialize)]
pub struct Candidate {
    pub scientific_name: String,
    pub english_name: Option<String>,
    pub score: f32,
}

#[derive(Serialize)]
pub struct Prediction {
    pub accepted: bool,
    pub scientific_name: Option<String>,
    pub english_name: Option<String>,
    pub score: f32,
    pub threshold: f32,
    pub candidates: Vec<Candidate>,
}

pub fn predict(
    model_dir: &Path,
    image: &Path,
    device_name: &str,
    top_k: usize,
    threshold: f32,
) -> Result<Prediction> {
    ensure!(top_k > 0, "top-k must be positive");
    ensure!(
        threshold.is_finite() && (0.0..=1.0).contains(&threshold),
        "Threshold must be between 0 and 1"
    );
    let classifier = Classifier::open(model_dir, device_name)?;
    let metadata = &classifier.metadata;
    let logits = classifier.logits(image)?;
    let scores = metrics::probabilities(&logits)?;
    let mut order: Vec<_> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    let best = order[0];
    let accepted = scores[best] >= threshold;
    Ok(Prediction {
        accepted,
        scientific_name: accepted.then(|| metadata.classes[best].clone()),
        english_name: names::english(&metadata.classes[best]).filter(|_| accepted),
        score: scores[best],
        threshold,
        candidates: order
            .into_iter()
            .take(top_k)
            .map(|i| Candidate {
                scientific_name: metadata.classes[i].clone(),
                english_name: names::english(&metadata.classes[i]),
                score: scores[i],
            })
            .collect(),
    })
}

struct Classifier {
    metadata: ModelMetadata,
    device: Device,
    encoder: candle_nn::Func<'static>,
    head: Linear,
}

impl Classifier {
    fn open(path: &Path, device_name: &str) -> Result<Self> {
        let metadata = load_metadata(path)?;
        let weights = path.join("encoder.safetensors");
        ensure!(
            data::digest(&weights)? == metadata.encoder_sha256,
            "Encoder checksum mismatch"
        );
        let device = features::device(device_name)?;
        let encoder = features::encoder(&weights, &device)?;
        let head = load_head(path, metadata.classes.len())?;
        Ok(Self {
            metadata,
            device,
            encoder,
            head,
        })
    }

    fn logits(&self, image: &Path) -> Result<Vec<f32>> {
        let feature = features::extract(&self.encoder, &[(image, false)], &self.device)?;
        let input = candle_core::Tensor::from_vec(
            feature.into_iter().flatten().collect::<Vec<_>>(),
            (1, DIM),
            &Device::Cpu,
        )?;
        Ok(self.head.forward(&input)?.flatten_all()?.to_vec1::<f32>()?)
    }
}

#[derive(Serialize)]
pub struct TestResult {
    pub classes: Vec<String>,
    pub metrics: Metrics,
    pub predictions: Vec<TestPrediction>,
}

#[derive(Serialize)]
pub struct TestPrediction {
    pub image: String,
    pub expected: String,
    pub predicted: String,
    pub score: f32,
}

pub fn test_images(model_dir: &Path, images: &Path, device_name: &str) -> Result<TestResult> {
    let mut samples = data::read_manifest(&images.join("labels.csv"))?;
    ensure!(
        samples.iter().all(|r| r.split == "test"),
        "Expected only test rows"
    );
    let classes = data::audit(&mut samples, false)?;
    let classifier = Classifier::open(model_dir, device_name)?;
    ensure!(
        classes == classifier.metadata.classes,
        "Test classes differ from model"
    );
    let mut labels = Vec::new();
    let mut logits = Vec::new();
    let mut predictions = Vec::new();
    for sample in samples {
        let row = classifier.logits(&sample.path)?;
        let top = metrics::argmax(&row);
        labels.push(
            classes
                .binary_search(&sample.species)
                .expect("audited class"),
        );
        predictions.push(TestPrediction {
            image: sample
                .path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
            expected: sample.species,
            predicted: classes[top].clone(),
            score: metrics::probabilities(&row)?[top],
        });
        logits.push(row);
    }
    let metrics = metrics::from_logits(&labels, &logits, classes.len())?;
    Ok(TestResult {
        classes,
        metrics,
        predictions,
    })
}
