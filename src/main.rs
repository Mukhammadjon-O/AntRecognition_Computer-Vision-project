use ant_cv::{data, features, inaturalist, learning};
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
    #[command(about = "Download a starter dataset from iNaturalist")]
    Dataset {
        #[arg(long, default_value = "data/species.csv")]
        catalog: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 60)]
        per_species: usize,
        #[arg(long)]
        min_per_species: Option<usize>,
    },
    Prepare {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 42)]
        seed: u64,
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
        #[arg(long)]
        taxonomy: Option<PathBuf>,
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
        Command::Dataset {
            catalog,
            output,
            per_species,
            min_per_species,
        } => inaturalist::download(
            &catalog,
            &output,
            per_species,
            min_per_species.unwrap_or(per_species),
        ),
        Command::Prepare {
            input,
            output,
            seed,
        } => data::prepare(&input, &output, seed),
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
            taxonomy,
            epochs,
            batch,
            learning_rate,
            patience,
            seed,
        } => learning::train_with_taxonomy(
            &cache,
            &output,
            learning::TrainConfig {
                epochs,
                batch,
                learning_rate,
                patience,
                seed,
            },
            taxonomy.as_deref(),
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
