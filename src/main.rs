use ant_cv::{data, features, learning};
use anyhow::{ensure, Result};
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "ant-cv", version)]
struct Args {
    #[arg(long, global = true, default_value_t = 4)]
    threads: usize,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Fetch and verify the first model encoder, optionally also the training images.
    Setup {
        #[arg(long)]
        training: bool,
    },
    Prepare {
        #[arg(long)]
        input: PathBuf,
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
    Cache {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        weights: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 2)]
        batch: usize,
        #[arg(long, default_value = "cpu", value_parser = ["cpu", "cuda"])]
        device: String,
        #[arg(long)]
        no_augment: bool,
    },
    Train {
        #[arg(long)]
        cache: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 40)]
        epochs: usize,
        #[arg(long, default_value_t = 32)]
        batch: usize,
        #[arg(long, default_value_t = 0.001)]
        learning_rate: f64,
        #[arg(long, default_value_t = 7)]
        patience: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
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
    Predict {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        image: PathBuf,
        #[arg(long, default_value = "cpu", value_parser = ["cpu", "cuda"])]
        device: String,
        #[arg(long, default_value_t = 5)]
        top_k: usize,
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
