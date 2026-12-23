# First model · AntCV 0.3.0

**48 of 50 held-out specimens classified correctly.** Validation accuracy was 47/50. Top-1 test accuracy was 96% and macro-F1 was 0.9598. Each test species has five examples. One error changes the overall score by two percentage points.

This model is intended for a single pinned ant in side view. Each of the ten species represents a different genus. These results do not establish performance on wild ants, other camera angles, unknown species or close relatives in the same genus. Backgrounds, scale bars, preparation and camera equipment may affect the predictions.

## Run from a repository clone

Run `cargo run --release --locked -- setup` once from the project root to retrieve and verify the [frozen ResNet-18 encoder](https://huggingface.co/lmz/candle-resnet/tree/cd40f1af03f724a924d924e47cdc83da13aae32d). This folder already contains the trained head. After setup the folder is self-contained for use with the 0.3.0 executable.

```sh
cargo run --release --locked -- predict --model models/first --image test-images/ant_001.png
cargo run --release --locked -- test --model models/first --images test-images
```

## Data and training

The [manifest](../../data/first.csv) lists 300 original [AntWeb](https://doi.org/10.15468/wqmjjt) photos, one per specimen. The seed-42 split assigned 200 to training, 50 to validation and 50 to testing. Training used an additional horizontal flip for each training image. Images are oriented, converted to RGB and fitted into a 512 × 512 square with padding before ImageNet normalization.

A linear 512-to-10 classifier with 5,130 trainable parameters was fitted on CPU using AdamW, a 0.003 learning rate, weight decay of 0.0001 and a batch size of 32. The run completed 100 epochs. Epoch 85 had the best validation macro-F1 with the lowest loss as the tiebreaker. No test scores were used for selection.

## Test results

| Reference species | Correct | F1 |
|---|---:|---:|
| *Camponotus maculatus* | 5/5 | 1.000 |
| *Cardiocondyla emeryi* | 4/5 | 0.889 |
| *Diacamma rugosum* | 5/5 | 1.000 |
| *Hypoponera opaciceps* | 5/5 | 1.000 |
| *Monomorium exiguum* | 5/5 | 1.000 |
| *Mystrium camillae* | 5/5 | 1.000 |
| *Pheidole megacephala* | 4/5 | 0.800 |
| *Strumigenys louisianae* | 5/5 | 0.909 |
| *Tapinoma melanocephalum* | 5/5 | 1.000 |
| *Tetramorium sericeiventre* | 5/5 | 1.000 |


### Misclassifications

| Photo | Reference species | Prediction | Score |
|---|---|---|---:|
| [ant_007.png](../../test-images/ant_007.png) | *Cardiocondyla emeryi* | *Pheidole megacephala* | 47.3% |
| [ant_012.png](../../test-images/ant_012.png) | *Pheidole megacephala* | *Strumigenys louisianae* | 52.4% |

The single-image command uses a 0.60 threshold by default. It would accept 47 of these 50 cases, including 47 correct predictions. Softmax scores are uncalibrated. The top-1 metric above counts every image, even below the threshold.

[Per-image results and confusion matrix](test_report.json) · [Training history](history.json) · [Class order and checksums](model.json) · [Image credits and labels](../../test-images/labels.csv)
