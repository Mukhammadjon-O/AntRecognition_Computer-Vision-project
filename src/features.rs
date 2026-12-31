use crate::data::{self, Sample};
use anyhow::{ensure, Context, Result};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{Func, VarBuilder};
use image::{imageops, ImageDecoder, ImageReader, Limits, Rgb, RgbImage};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const DIM: usize = 512;
pub const SIZE: usize = 512;
/// Version of the cache and model file format. Change it only when old files can
/// no longer be read; it is independent of the crate version.
pub const FORMAT_VERSION: &str = "0.3.0";
pub const PIPELINE: &str = "rgb-exif-letterbox512-triangle-imagenet-v2";

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct FeatureRow {
    pub sample: Sample,
    pub label: usize,
    pub flipped: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CacheMetadata {
    pub version: String,
    pub architecture: String,
    pub preprocessing: String,
    pub dimension: usize,
    pub image_size: usize,
    pub encoder_sha256: String,
    pub features_sha256: String,
    pub classes: Vec<String>,
    pub rows: Vec<FeatureRow>,
}

pub fn decode(path: &Path) -> Result<RgbImage> {
    // Every error names the photo: a dataset has too many to search by hand.
    decode_file(path).with_context(|| format!("Cannot decode {}", path.display()))
}

fn decode_file(path: &Path) -> Result<RgbImage> {
    let mut limits = Limits::default();
    limits.max_image_width = Some(8192);
    limits.max_image_height = Some(8192);
    limits.max_alloc = Some(128 * 1024 * 1024);
    let mut reader = ImageReader::open(path)?.with_guessed_format()?;
    reader.limits(limits);
    let mut decoder = reader.into_decoder()?;
    let orientation = decoder.orientation()?;
    let mut image = image::DynamicImage::from_decoder(decoder)?;
    // Dropping the transparency would show the model colours nobody can see.
    ensure!(
        !image.color().has_alpha() || image.to_rgba8().pixels().all(|p| p[3] == 255),
        "The photo has transparent areas. Save it on a plain background first"
    );
    image.apply_orientation(orientation);
    Ok(image.to_rgb8())
}

pub fn letterbox(path: &Path) -> Result<RgbImage> {
    let image = decode(path)?;
    if image.dimensions() == (SIZE as u32, SIZE as u32) {
        return Ok(image);
    }
    let scale = SIZE as f64 / image.width().max(image.height()) as f64;
    let width = ((image.width() as f64 * scale).round() as u32).clamp(1, SIZE as u32);
    let height = ((image.height() as f64 * scale).round() as u32).clamp(1, SIZE as u32);
    let resized = imageops::resize(&image, width, height, imageops::FilterType::Triangle);
    let mut square = RgbImage::from_pixel(SIZE as u32, SIZE as u32, Rgb([124, 116, 104]));
    imageops::replace(
        &mut square,
        &resized,
        ((SIZE as u32 - width) / 2) as i64,
        ((SIZE as u32 - height) / 2) as i64,
    );
    Ok(square)
}

pub fn preprocess(path: &Path, flipped: bool) -> Result<Vec<f32>> {
    let mut square = letterbox(path)?;
    if flipped {
        imageops::flip_horizontal_in_place(&mut square);
    }
    let mean = [0.485f32, 0.456, 0.406];
    let std = [0.229f32, 0.224, 0.225];
    let mut values = vec![0.; 3 * SIZE * SIZE];
    for (i, pixel) in square.pixels().enumerate() {
        for c in 0..3 {
            values[c * SIZE * SIZE + i] = (pixel[c] as f32 / 255. - mean[c]) / std[c];
        }
    }
    Ok(values)
}

pub fn device(name: &str) -> Result<Device> {
    match name {
        "cpu" => Ok(Device::Cpu),
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                Device::new_cuda(0).context("CUDA initialization failed; verify driver and toolkit")
            }
            #[cfg(not(feature = "cuda"))]
            anyhow::bail!("This build has no GPU support; rebuild with --features cuda")
        }
        _ => anyhow::bail!("Device must be cpu or cuda"),
    }
}

pub fn encoder(path: &Path, device: &Device) -> Result<Func<'static>> {
    let bytes = fs::read(path).with_context(|| format!("Missing encoder: {}", path.display()))?;
    let vb = VarBuilder::from_buffered_safetensors(bytes, DType::F32, device)?;
    Ok(candle_transformers::models::resnet::resnet18_no_final_layer(vb)?)
}

pub fn extract(model: &Func<'_>, rows: &[(&Path, bool)], device: &Device) -> Result<Vec<Vec<f32>>> {
    let mut pixels = Vec::with_capacity(rows.len() * 3 * SIZE * SIZE);
    for (path, flipped) in rows {
        pixels.extend(preprocess(path, *flipped)?);
    }
    let input = Tensor::from_vec(pixels, (rows.len(), 3, SIZE, SIZE), device)?;
    let values = model
        .forward(&input)?
        .detach()
        .to_device(&Device::Cpu)?
        .to_vec2::<f32>()?;
    ensure!(
        values
            .iter()
            .all(|v| v.len() == DIM && v.iter().all(|x| x.is_finite())),
        "Encoder produced invalid features"
    );
    Ok(values)
}

pub fn build_cache(
    manifest: &Path,
    weights: &Path,
    output: &Path,
    batch: usize,
    device_name: &str,
    augment: bool,
) -> Result<()> {
    ensure!(
        (1..=8).contains(&batch),
        "Encoder batch must be between 1 and 8; use 1 or 2 on 4 GB VRAM"
    );
    let mut samples = data::read_manifest(manifest)?;
    let classes = data::audit(&mut samples, true)?;
    let encoder_sha256 = data::digest(weights)?;
    let device = device(device_name)?;
    let model = encoder(weights, &device)?;
    data::in_new_directory(output, || {
        let mut rows = Vec::new();
        for sample in samples {
            let label = classes
                .binary_search(&sample.species)
                .expect("audited class");
            if augment && sample.split == "train" {
                rows.push(FeatureRow {
                    sample: sample.clone(),
                    label,
                    flipped: true,
                });
            }
            rows.push(FeatureRow {
                sample,
                label,
                flipped: false,
            });
        }
        let feature_path = output.join("features.bin");
        let mut file = BufWriter::new(File::create(&feature_path)?);
        for (i, chunk) in rows.chunks(batch).enumerate() {
            let inputs: Vec<_> = chunk
                .iter()
                .map(|r| (r.sample.path.as_path(), r.flipped))
                .collect();
            for feature in extract(&model, &inputs, &device)? {
                for value in feature {
                    file.write_all(&value.to_le_bytes())?;
                }
            }
            if i % 5 == 0 || (i + 1) * batch >= rows.len() {
                eprintln!(
                    "cached {}/{}",
                    ((i + 1) * batch).min(rows.len()),
                    rows.len()
                );
            }
        }
        file.flush()?;
        fs::copy(weights, output.join("encoder.safetensors"))?;
        let metadata = CacheMetadata {
            version: FORMAT_VERSION.into(),
            architecture: "resnet18-imagenet-frozen".into(),
            preprocessing: PIPELINE.into(),
            dimension: DIM,
            image_size: SIZE,
            encoder_sha256,
            features_sha256: data::digest(&feature_path)?,
            classes,
            rows,
        };
        fs::write(
            output.join("cache.json"),
            serde_json::to_vec_pretty(&metadata)?,
        )?;
        Ok(())
    })
}

pub struct FeatureStore {
    pub metadata: CacheMetadata,
    file: File,
}

impl FeatureStore {
    pub fn open(path: &Path) -> Result<Self> {
        let metadata: CacheMetadata = serde_json::from_slice(&fs::read(path.join("cache.json"))?)?;
        ensure!(
            metadata.version == FORMAT_VERSION
                && metadata.architecture == "resnet18-imagenet-frozen"
                && metadata.preprocessing == PIPELINE
                && metadata.dimension == DIM
                && metadata.image_size == SIZE,
            "Incompatible feature cache"
        );
        ensure!(
            metadata.classes.len() >= 2 && metadata.classes.windows(2).all(|w| w[0] < w[1]),
            "Invalid class mapping"
        );
        ensure!(!metadata.rows.is_empty(), "Empty feature cache");
        for row in &metadata.rows {
            ensure!(
                row.label < metadata.classes.len()
                    && row.sample.species == metadata.classes[row.label],
                "Invalid cached label"
            );
            ensure!(
                matches!(row.sample.split.as_str(), "train" | "val" | "test"),
                "Invalid cached split"
            );
            ensure!(
                !row.flipped || row.sample.split == "train",
                "Augmentation outside train"
            );
        }
        let feature_path = path.join("features.bin");
        let file = File::open(&feature_path)?;
        ensure!(
            file.metadata()?.len() == metadata.rows.len() as u64 * DIM as u64 * 4,
            "Truncated or oversized feature file"
        );
        ensure!(
            data::digest(&feature_path)? == metadata.features_sha256,
            "Feature checksum mismatch"
        );
        Ok(Self { metadata, file })
    }

    pub fn indices(&self, split: &str) -> Vec<usize> {
        self.metadata
            .rows
            .iter()
            .enumerate()
            .filter_map(|(i, r)| (r.sample.split == split).then_some(i))
            .collect()
    }

    pub fn batch(&mut self, indices: &[usize]) -> Result<(Tensor, Tensor)> {
        let mut values = Vec::with_capacity(indices.len() * DIM);
        let mut labels = Vec::with_capacity(indices.len());
        let mut bytes = [0u8; DIM * 4];
        for &i in indices {
            ensure!(i < self.metadata.rows.len(), "Feature index out of bounds");
            self.file.seek(SeekFrom::Start((i * DIM * 4) as u64))?;
            self.file.read_exact(&mut bytes)?;
            for part in bytes.chunks_exact(4) {
                let value = f32::from_le_bytes(part.try_into()?);
                ensure!(value.is_finite(), "Nonfinite feature");
                values.push(value);
            }
            labels.push(self.metadata.rows[i].label as u32);
        }
        Ok((
            Tensor::from_vec(values, (indices.len(), DIM), &Device::Cpu)?,
            Tensor::from_vec(labels, indices.len(), &Device::Cpu)?,
        ))
    }
}
