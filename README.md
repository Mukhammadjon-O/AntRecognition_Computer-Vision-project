# AntRecognition v0.3 (Rust)

An ant species classifier for a laptop with a Ryzen 5 7535HS, 8 GB of RAM and an RTX 2050 with 4 GB of VRAM. Data preparation, training, evaluation and prediction are all written in Rust. PyTorch and LibTorch are not required. A small optional web interface is written in Python.

The first trained model recognises **10 species** from side-view macro photos of single museum specimens. [models/first](models/first) holds the trained head, its configuration, the training history and the results. [test-images](test-images) holds 50 test PNGs at 512 × 512 and an [answer key](test-images/labels.csv). Quality has not been measured on field photos, other viewing angles or species outside these ten.

**Result on the saved test PNGs:** 48 of 50 correct (96%), macro-F1 0.960, with five test images per species. The [model description](models/first/README.md) lists the results per species and both errors. Each genus is represented by only one species. Scale bars, mounts and backgrounds in the photos may influence predictions.

## Web interface

Requires Rust, Python 3.8 or newer and curl. No Python packages are needed. From the project root:

```sh
python webui/app.py
```

Use `python3` on Linux. Then open <http://127.0.0.1:8765>. The page lets you build the program, download the encoder, train a model from a folder of photos, follow the training log, see test results and identify an ant from a photo. It accepts connections from your own computer only.

For training, arrange photos by species:

```text
ants/
  Lasius_niger/
    photo1.jpg          one photo = one specimen
    ant02/side.jpg      photos in one subfolder = the same specimen
    ant02/head.jpg
  Formica_rufa/
    ...
```

At least two species and three specimens per species are required. Results are saved under `runs/<name>/`.

## Command line quick start

You need Rust stable, a system linker and curl. The commands are the same in PowerShell and Linux. Run them from the project root.

```sh
cargo build --release --locked
cargo run --release --locked -- setup
cargo run --release --locked -- predict --model models/first --image test-images/ant_001.png
cargo run --release --locked -- test --model models/first --images test-images
```

`setup` downloads a pinned version of ResNet-18 to `models/first/encoder.safetensors` once and checks its SHA-256. Running it again verifies the existing file. After that, recognition works offline. To move the model elsewhere, copy the whole folder including the encoder. Caches and models from version 0.2, which used 224 × 224 input, are not compatible with version 0.3.

`test` reads the files listed in `labels.csv`, checks their hashes and prints the metrics and a prediction for each file. The score counts the top candidate regardless of the acceptance threshold. For your own photo, pass its path to `predict --image`.

## Reproducing the first model

The [fixed split](data/first.csv) has 30 independent specimens per species: 20 for training, 5 for choosing the epoch and 5 for testing. The photos come from [AntWeb](https://doi.org/10.15468/wqmjjt). The CSV gives the source, author and licence of every photo. Horizontal flips are added to the training set only.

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

This classifies one ant that is already isolated in the frame. The photos must be detailed enough to tell species apart: sharp macro shots, preferably of the same caste and from similar angles. Photos with several insects need the ant to be cut out first.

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

RAM holds the current batch of photos, the encoder weights and the manifest and cache metadata, which grows with the dataset. Photos and features are never all loaded at once. The decoder is limited to 8192 pixels per side and 128 MiB of allocations. If you run out of VRAM, use an encoder batch of 1.

Saving features avoids repeating encoder passes in later epochs. The trade-off is that this version does not fine-tune the convolutional layers. ResNet-18 was chosen as a ready, verifiable Rust encoder with compatible pretrained weights. Its accuracy gain and running time on this laptop have not been measured.

## Building on Windows

Install [Rust stable via rustup](https://rustup.rs/) and Visual Studio Build Tools with the "Desktop development with C++" component. Open Developer PowerShell with the MSVC toolchain available.

```powershell
git clone https://github.com/Mukhammadjon-O/AntRecognition_Computer-Vision-project.git
cd AntRecognition_Computer-Vision-project
$env:RUSTFLAGS = "-C target-cpu=native"
cargo build --release --locked
.\target\release\ant-cv.exe --help
```

Use `target-cpu=native` when building on the laptop that will run the program, so the compiler can use its Ryzen instructions. Leave it out if the binary will run on a different processor. The two-job Cargo limit is already set in `.cargo/config.toml`.

### RTX 2050

A CUDA build also needs the NVIDIA driver, a compatible CUDA Toolkit with `nvcc` and an MSVC compiler that the Toolkit supports. The driver alone is not enough. CUDA Toolkit 12.6 is one option. Check versions with:

```powershell
nvidia-smi
nvcc --version
nvidia-smi --query-gpu=compute_cap --format=csv,noheader
```

The RTX 2050 should report compute capability 8.6, written without the dot in the build variable:

```powershell
$env:CUDA_COMPUTE_CAP = "86"
cargo build --release --locked --features cuda
```

`--device cuda` is used with `cache`, `predict` and `test`. `train` and `evaluate` deliberately run on the CPU from saved features, because the head is too small to be worth moving to the GPU. The optional `--features cudnn` build also requires cuDNN; the basic CUDA build does not.

A CPU build works with `--device cpu`. Asking for `--device cuda` in a CPU build is an error. There is no silent fallback.

## Linux

You need Rust and a system C/C++ linker. A CUDA build also uses the NVIDIA driver and CUDA Toolkit.

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release --locked
# or, for the GPU:
CUDA_COMPUTE_CAP=86 RUSTFLAGS="-C target-cpu=native" cargo build --release --locked --features cuda
```

## Encoder weights for your own experiments

`setup` already stores the weights in `models/first`. To download them by hand, use the pinned revision from the repository that the official Candle example uses:

```powershell
New-Item -ItemType Directory -Force weights | Out-Null
curl.exe -fL "https://huggingface.co/lmz/candle-resnet/resolve/cd40f1af03f724a924d924e47cdc83da13aae32d/resnet18.safetensors" -o weights/resnet18.safetensors
(Get-FileHash weights/resnet18.safetensors -Algorithm SHA256).Hash.ToLower()
```

Expected SHA-256:

```text
694f673df6520a3158624e8a89af086f59923ee4cd7436fe5bc3bc71d295ad81
```

## Your own data

Create `data/raw.csv` following [data/raw.example.csv](data/raw.example.csv). Paths in the CSV are relative to the CSV itself. Fill in real specimen IDs, source links and photo licences. See [data/README.md](data/README.md).

Data is not downloaded automatically. Several photos of one specimen must share a `specimen_id`, and the ID must be unique across the whole manifest, for example by prefixing the source. If the exact specimen is unknown, group photos by shooting series to reduce leakage.

The technical minimum is three independent specimens per species, one for each split. That is not enough to judge quality. A practical first target is about 100 independent specimens per species with varied backgrounds and shooting conditions.

```powershell
.\target\release\ant-cv.exe prepare --input data/raw.csv --output data/manifest.csv
.\target\release\ant-cv.exe cache --manifest data/manifest.csv --weights weights/resnet18.safetensors --output cache --device cuda --batch 2
```

Replace `--device cuda` with `--device cpu` for a CPU build. If you have already split the data yourself, pass `cache` a manifest with the columns `path,species,specimen_id,split`, where `split` is `train`, `val` or `test`. `prepare` only accepts data without splits. Every species must appear in every split.

`prepare` records absolute paths and SHA-256 hashes of the source files. After moving data to another computer, prepare the manifest again. `cache` rechecks the hashes so that silently changed photos are not used.

Exact duplicate files and decoded pixels are rejected. Resized, cropped and other near-duplicate shots are not detected: link them by specimen or session ID and check by hand.

## Training and evaluation

```powershell
New-Item -ItemType Directory -Force runs | Out-Null
.\target\release\ant-cv.exe train --cache cache --output runs/v0.3 --epochs 40 --batch 32 --learning-rate 0.001 --patience 7
.\target\release\ant-cv.exe evaluate --cache cache --model runs/v0.3 --split test > runs/v0.3/test_metrics.json
.\target\release\ant-cv.exe predict --model runs/v0.3 --image "C:/Photos/ant.jpg" --device cuda --top-k 5 --threshold 0.6
```

JSON goes to stdout and progress to stderr. Use a new folder for each experiment; existing cache and model folders are refused. A failed cache run can leave a partial folder, so delete it or choose a new path. Interrupted cache or training runs cannot be resumed.

A model folder contains `head.safetensors`, `encoder.safetensors`, `model.json`, `config.json` and `history.json`. Copy the whole folder to move a model. It records the classes, preprocessing, encoder SHA-256, chosen epoch and validation metrics.

Metrics are loss, accuracy, balanced accuracy, macro-F1, per-class F1 and a confusion matrix. Class order is in `model.json`. Matrix rows are true labels and columns are predictions.

The 0.6 threshold is a starting heuristic that should only be tuned on validation data. Below it the JSON has `accepted: false` and `scientific_name: null` but keeps the candidates. A softmax score is not a calibrated probability, and the threshold does not guarantee that unknown species or ant-free photos are rejected. Latin names come from the dataset labels. English names and a taxonomy database belong to a later stage of the project.

## Checks

```text
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
python -m unittest discover -s webui
```

The tests cover specimen-level splitting, reproducibility, rejection of leakage and duplicates, image preprocessing, a known confusion matrix, softmax stability, training and reloading a head on synthetic data, a damaged cache, refusal to overwrite a run folder, the released model's test set and the web interface's folder reading.

A separate integration test uses the real pretrained encoder with synthetic images. It is skipped by default so that `cargo test` needs no download.

```powershell
$env:ANT_CV_TEST_ENCODER = (Resolve-Path weights/resnet18.safetensors).Path
$env:RAYON_NUM_THREADS = "4"
cargo test --locked --release pretrained_encoder_pipeline -- --ignored --nocapture
```

```bash
ANT_CV_TEST_ENCODER="$PWD/weights/resnet18.safetensors" RAYON_NUM_THREADS=4 cargo test --locked --release pretrained_encoder_pipeline -- --ignored --nocapture
```

Synthetic tests show that the pipeline runs, not how well it classifies real species. CUDA and Windows need checking on suitable hardware.

## Sources

- [Candle 0.9.1: ResNet implementation](https://github.com/huggingface/candle/blob/0.9.1/candle-transformers/src/models/resnet.rs)
- [Candle 0.9.1: official example with pretrained weights](https://github.com/huggingface/candle/blob/0.9.1/candle-examples/examples/resnet/main.rs)
- [Candle: CUDA installation](https://huggingface.github.io/candle/guide/installation.html)
- [Candle 0.9.1: AdamW](https://github.com/huggingface/candle/blob/0.9.1/candle-nn/src/optim.rs)
- [He et al., Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- [AntWeb](https://www.antweb.org/), the source of the photos. [GBIF records](https://doi.org/10.15468/wqmjjt) give authors, specimens and licences.

The original [plan.md](plan.md) is kept. Its Python stack describes the initial direction; the current implementation uses Rust and Candle.
