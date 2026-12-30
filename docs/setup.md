# Setup

Back to the [project overview](../README.md). Training details are in [training.md](training.md).

## Web interface

Requires Rust, Python 3.8 or newer and curl. No Python packages are needed. From the project root:

```sh
python webui/app.py
```

Use `python3` on Linux. The page opens at <http://127.0.0.1:8765>; `--port` changes the port and `--no-browser` stops it from opening by itself. It accepts connections from your own computer only.

The page shows the steps of the program as boxes joined by wires. The steps are fixed, so the wires cannot be moved, but the settings of each step can be changed inside its box. On a narrow screen the boxes stand one below the other.

1. **Set up** builds the program and downloads the encoder. This is needed once, and again after the Rust source changes. For a GPU build, tick the NVIDIA box; see [RTX 2050](#rtx-2050) for what it requires.
2. **Identify an ant** takes your own photo or one of the 50 test photos and shows the score of each species.
3. **Train your own model** takes a folder of photos. **Check photos** counts the photos and specimens of each species before you start. During training the running step gets a yellow border and the page shows progress and the loss after each epoch, and at the end the validation and test results. The full log gives the time each step took.

Cancelling a run, or stopping the server with Ctrl+C, stops the running step and removes the unfinished run.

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

## Checks

```text
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
python -m unittest discover -s webui
```

The tests cover specimen-level splitting, reproducibility, rejection of leakage and duplicates, image preprocessing, a known confusion matrix, softmax stability, training and reloading a head on synthetic data, a damaged cache, refusal to overwrite a run folder and the released model's test set. The web interface tests cover folder and CSV reading, progress, cancelling and refusing requests from other websites. The tests in `webui/test_page.py` open the page in a real browser at several widths and check its settings, labels and messages. They are skipped unless Playwright is installed: `pip install playwright`, then `playwright install chromium`.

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
