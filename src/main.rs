use ant_cv::{data, features, learning};
use anyhow::{ensure, Result};
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "ant-cv",
    version,
    about = "Train and run an ant species classifier"
)]
struct Args {
    /// CPU threads to use, from 1 to 64.
    #[arg(long, global = true, default_value_t = 4)]
    threads: usize,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Fetch and verify the first model encoder, optionally also the training images.
    Setup {
        /// Also download the 300 original photos of the first model.
        #[arg(long)]
        training: bool,
    },
    /// Check a CSV of photos and split its specimens into train, val and test.
    Prepare {
        /// CSV with the columns path, species and specimen_id.
        #[arg(long)]
        input: PathBuf,
        /// New CSV to write.
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Export only held-out images as portable lossless 512x512 PNGs and labels.csv.
    ExportTest {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    /// Score an exported test folder directly, without a feature cache.
    Test {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        images: PathBuf,
        #[arg(long, default_value = "cpu", value_parser = ["cpu", "cuda"])]
        device: String,
    },
    /// Run every photo through the frozen encoder and save the features.
    Cache {
        /// CSV with a split column, as written by prepare.
        #[arg(long)]
        manifest: PathBuf,
        /// ResNet-18 encoder in safetensors format.
        #[arg(long)]
        weights: PathBuf,
        /// New folder for the features.
        #[arg(long)]
        output: PathBuf,
        /// Photos per encoder pass, from 1 to 8.
        #[arg(long, default_value_t = 2)]
        batch: usize,
        #[arg(long, default_value = "cpu", value_parser = ["cpu", "cuda"])]
        device: String,
        /// Do not add a mirrored copy of each training photo.
        #[arg(long)]
        no_augment: bool,
    },
    /// Train the linear classifier on saved features.
    Train {
        #[arg(long)]
        cache: PathBuf,
        /// New folder for the model.
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 40)]
        epochs: usize,
        #[arg(long, default_value_t = 32)]
        batch: usize,
        #[arg(long, default_value_t = 0.001)]
        learning_rate: f64,
        /// Stop after this many epochs without a better validation result.
        #[arg(long, default_value_t = 7)]
        patience: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Score a model on the val or test part of a feature cache.
    Evaluate {
        #[arg(long)]
        cache: PathBuf,
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "test", value_parser = ["val", "test"])]
        split: String,
        #[arg(long, default_value_t = 32)]
        batch: usize,
    },
    /// Name the species in one photo.
    Predict {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        image: PathBuf,
        #[arg(long, default_value = "cpu", value_parser = ["cpu", "cuda"])]
        device: String,
        #[arg(long, default_value_t = 5)]
        top_k: usize,
        /// Lowest score, from 0 to 1, that counts as an answer.
        #[arg(long, default_value_t = 0.6)]
        threshold: f32,
    },
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        (1..=64).contains(&args.threads),
        "threads must be between 1 and 64"
    );
    std::env::set_var("RAYON_NUM_THREADS", args.threads.to_string());
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build_global()?;
    match args.command {
        Command::Setup { training } => ant_cv::setup::setup(training),
        Command::Prepare {
            input,
            output,
            seed,
        } => data::prepare(&input, &output, seed),
        Command::ExportTest { manifest, output } => data::export_test(&manifest, &output),
        Command::Test {
            model,
            images,
            device,
        } => {
            let result = learning::test_images(&model, &images, &device)?;
            println!("{}", serde_json::to_string_pretty(&result)?);
            Ok(())
        }
        Command::Cache {
            manifest,
            weights,
            output,
            batch,
            device,
            no_augment,
        } => features::build_cache(&manifest, &weights, &output, batch, &device, !no_augment),
        Command::Train {
            cache,
            output,
            epochs,
            batch,
            learning_rate,
            patience,
            seed,
        } => learning::train(
            &cache,
            &output,
            learning::TrainConfig {
                epochs,
                batch,
                learning_rate,
                patience,
                seed,
            },
        ),
        Command::Evaluate {
            cache,
            model,
            split,
            batch,
        } => {
            println!(
                "{}",
                serde_json::to_string_pretty(&learning::evaluate(&cache, &model, &split, batch)?)?
            );
            Ok(())
        }
        Command::Predict {
            model,
            image,
            device,
            top_k,
            threshold,
        } => {
            println!(
                "{}",
                serde_json::to_string_pretty(&learning::predict(
                    &model, &image, &device, top_k, threshold
                )?)?
            );
            Ok(())
        }
    }
}
