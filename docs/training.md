# Training

Back to the [project overview](../README.md). Installation is in [setup.md](setup.md).

## Reproducing the first model

The [fixed split](../data/first.csv) has 30 independent specimens per species: 20 for training, 5 for choosing the epoch and 5 for testing. The photos come from [AntWeb](https://doi.org/10.15468/wqmjjt). The CSV gives the source, author and licence of every photo. Horizontal flips are added to the training set only.

```sh
cargo run --release --locked -- setup --training
cargo run --release --locked -- --threads 6 cache --manifest data/first.csv --weights models/first/encoder.safetensors --output cache-first --batch 2
cargo run --release --locked -- train --cache cache-first --output runs-first --epochs 100 --patience 18 --learning-rate 0.003 --batch 32 --seed 42
cargo run --release --locked -- evaluate --cache cache-first --model runs-first --split test
cargo run --release --locked -- export-test --manifest data/first.csv --output test-copy
```

`--training` downloads 300 original JPEGs to `data/originals` and verifies their checksums. The download stops with an error if a file has changed on the server. Output folders must be new. `export-test` takes the test rows only and saves the same pixels the model receives before normalisation. You do not need the original JPEGs to run the trained model.

## How it works

1. Read a CSV of photos with species labels and specimen identifiers.
2. Split the specimens of each species into about 70% train, 15% validation and 15% test, with seed 42.
3. Check file integrity, repeated photos, identical decoded pixels and specimens that appear in more than one split.
4. Apply EXIF orientation, convert to RGB, fit the image into 512 × 512 with padding (no cropping or stretching) and normalise with ImageNet statistics.
5. Run each photo through a frozen **ImageNet ResNet-18** without its last layer and save 512 features per photo to disk. A mirrored copy is added for training images only.
6. Train a linear layer (512 → number of species) with cross-entropy and AdamW on the CPU. Training data is shuffled every epoch. The checkpoint with the best validation macro-F1 is kept, with lower validation loss breaking ties.
7. Stop early when validation stops improving. The first run used a patience of 18 and at most 100 epochs; the CLI defaults are 7 and 40. The test set plays no part in choosing the checkpoint.
8. For a new photo, repeat the preprocessing and feature extraction, load the best head and print the top-5 softmax scores as JSON.

This classifies one ant that is already isolated in the frame. The photos must be detailed enough to tell species apart: sharp macro shots, preferably of the same caste and from similar angles. Photos with several insects need the ant to be cut out first and saved on a plain background, not a transparent one.

## Laptop settings

| Setting | Value | Purpose |
|---|---:|---|
| Encoder | ResNet-18, frozen, FP32 | Pretrained features without a training graph for the large network |
| Image size | 512 × 512 | Proportional resize with padding |
| Encoder batch | 2 | Cautious default for 4 GB of VRAM |
| Head batch | 32 | The CPU processes features, not photos |
| CPU threads | 4 | Limit for the shared Rayon thread pool |
| Cargo jobs | 2 | Fewer compilers running at once |
| Image decoding | Sequential | No queue of decoded photos in RAM |
| Features | On disk, FP32 | 2048 bytes per record, read batch by batch |
| Train augmentation | One horizontal flip | One extra encoder pass, only when the cache is built |
| Head optimiser | AdamW, lr 0.001, decay 0.0001 | Only the small linear head is trained |
| Seed | 42 | Repeatable split, initialisation and training order |

With 10 species the head has 5130 trainable parameters. For 10,000 source photos, 7000 of them in train, the cache with mirrored copies takes about 33.2 MiB plus JSON metadata. The encoder takes about 45 MiB and is copied into the cache and model folders so that results are portable and work offline.

RAM holds the current batch of photos, the encoder weights and the manifest and cache metadata, which grows with the dataset. Photos and features are never all loaded at once. Photos may have up to 8192 pixels per side; decoding one that large takes about 200 MB, or more with an alpha channel or 16-bit colour. If you run out of VRAM, use an encoder batch of 1.

Saving features avoids repeating encoder passes in later epochs. The trade-off is that this version does not fine-tune the convolutional layers. ResNet-18 was chosen as a ready, verifiable Rust encoder with compatible pretrained weights. Its accuracy gain and running time on this laptop have not been measured.

## Your own data

Create `data/raw.csv` following [data/raw.example.csv](../data/raw.example.csv). Paths in the CSV are relative to the CSV itself. Fill in real specimen IDs, source links and photo licences. See [data/README.md](../data/README.md).

Data is not downloaded automatically. Several photos of one specimen must share a `specimen_id`, and the ID must be unique across the whole manifest, for example by prefixing the source. If the exact specimen is unknown, group photos by shooting series to reduce leakage.

The technical minimum is three independent specimens per species, one for each split. That is not enough to judge quality. A practical first target is about 100 independent specimens per species with varied backgrounds and shooting conditions.

```powershell
.\target\release\ant-cv.exe prepare --input data/raw.csv --output data/manifest.csv
.\target\release\ant-cv.exe cache --manifest data/manifest.csv --weights weights/resnet18.safetensors --output cache --device cuda --batch 2
```

Replace `--device cuda` with `--device cpu` for a CPU build. If you have already split the data yourself, pass `cache` a manifest with the columns `path,species,specimen_id,split`, where `split` is `train`, `val` or `test`. `prepare` only accepts data without splits. Every species must appear in every split.

`prepare` records absolute paths and SHA-256 hashes of the source files. After moving data to another computer, prepare the manifest again. `cache` rechecks the hashes so that silently changed photos are not used.

Exact duplicate files and decoded pixels are rejected. Resized, cropped and other near-duplicate shots are not detected: link them by specimen or session ID and check by hand.

The commands here and below are for PowerShell. On Linux, use `./target/release/ant-cv` instead of `.\target\release\ant-cv.exe` and `mkdir -p runs` to create the folder.

## Training and evaluation

```powershell
New-Item -ItemType Directory -Force runs | Out-Null
.\target\release\ant-cv.exe train --cache cache --output runs/v0.3 --epochs 40 --batch 32 --learning-rate 0.001 --patience 7
.\target\release\ant-cv.exe evaluate --cache cache --model runs/v0.3 --split test > runs/v0.3/test_metrics.json
.\target\release\ant-cv.exe predict --model runs/v0.3 --image "C:/Photos/ant.jpg" --device cuda --top-k 5 --threshold 0.6
```

JSON goes to stdout and progress to stderr. Use a new folder for each experiment; existing cache and model folders are refused. A run that fails with an error removes the folder it created. A run that is killed or stopped with Ctrl+C can leave a partial folder, so delete it or choose a new path. Interrupted cache or training runs cannot be resumed.

A model folder contains `head.safetensors`, `encoder.safetensors`, `model.json`, `config.json` and `history.json`. Copy the whole folder to move a model. It records the classes, preprocessing, encoder SHA-256, chosen epoch and validation metrics.

Metrics are loss, accuracy, balanced accuracy, macro-F1, per-class F1 and a confusion matrix. Class order is in `model.json`. Matrix rows are true labels and columns are predictions.

The 0.6 threshold is a starting heuristic that should only be tuned on validation data. Below it the JSON has `accepted: false` and `scientific_name: null` but keeps the candidates. A softmax score is not a calibrated probability, and the threshold does not guarantee that unknown species or ant-free photos are rejected. Latin names come from the dataset labels. English names come from [english_names.csv](../data/english_names.csv).

## Timing on a laptop

Not measured yet. These Linux commands retrain the first model and time each step. Run them from the project root. Output folders must not exist yet.

```bash
cargo build --release --locked
./target/release/ant-cv setup --training
time ./target/release/ant-cv --threads 6 cache --manifest data/first.csv --weights models/first/encoder.safetensors --output cache-first --batch 2 --device cpu
time ./target/release/ant-cv train --cache cache-first --output runs-first --epochs 100 --patience 18 --learning-rate 0.003 --batch 32 --seed 42
./target/release/ant-cv evaluate --cache cache-first --model runs-first --split test
time ./target/release/ant-cv predict --model models/first --image test-images/ant_001.png --device cpu
```

To time the GPU, rebuild with CUDA and repeat the encoder steps:

```bash
CUDA_COMPUTE_CAP=86 cargo build --release --locked --features cuda
time ./target/release/ant-cv --threads 6 cache --manifest data/first.csv --weights models/first/encoder.safetensors --output cache --batch 2 --device cuda
time ./target/release/ant-cv predict --model models/first --image test-images/ant_001.png --device cuda
```

## Sources

- [Candle 0.9.1: ResNet implementation](https://github.com/huggingface/candle/blob/0.9.1/candle-transformers/src/models/resnet.rs)
- [Candle 0.9.1: official example with pretrained weights](https://github.com/huggingface/candle/blob/0.9.1/candle-examples/examples/resnet/main.rs)
- [Candle: CUDA installation](https://huggingface.github.io/candle/guide/installation.html)
- [Candle 0.9.1: AdamW](https://github.com/huggingface/candle/blob/0.9.1/candle-nn/src/optim.rs)
- [He et al., Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- [AntWeb](https://www.antweb.org/), the source of the photos. [GBIF records](https://doi.org/10.15468/wqmjjt) give authors, specimens and licences.
