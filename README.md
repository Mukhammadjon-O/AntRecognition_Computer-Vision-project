# AntRecognition

A program that names the species of an ant from a side-view close-up photo. It gives the Latin name, and the English name where one is established. It is written in Rust, with a small web interface in Python.

<img src="test-images/ant_001.png" width="320" alt="Side view of a pinned Diacamma rugosum ant">

**Model's prediction for this test photo:** *Diacamma rugosum*, score 99.1% (correct).<br>
<sub>Photo: Christiana Klingenberg / California Academy of Sciences, from [AntWeb](https://www.antweb.org/specimenImages.do?name=focol0941), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); resized and padded.</sub>

| | |
|---|---|
| Species | 10 |
| Photos | 300 museum specimens, one photo each: 200 training, 50 validation, 50 test |
| Model | Frozen ResNet-18 (pretrained on ImageNet) with a trained linear layer; 512 × 512 input |
| Test result | **48 of 50 correct (96%)**, macro-F1 0.960 |

**Limitations**
- It has only been tested on single, mounted museum ants seen from the side. It has not been tested on living ants or field photos.
- Each of the 10 species belongs to a different genus, so it has not been asked to separate close relatives.
- It only knows these 10 species and can be confidently wrong about anything else.
- Scale bars, mounts and backgrounds may influence predictions. This has not been tested.
- Each species has only 5 test photos, so one error moves the overall result by 2 percentage points.

## Results by species

| Species | Correct | F1 |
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

The epoch was chosen on the validation set (47 of 50 correct), not on the test set. Full figures: [test report](models/first/test_report.json) and [model description](models/first/README.md).

## Errors

Both wrong answers scored below 0.60, the default acceptance threshold, so the `predict` command would report them as uncertain. The explanations below are **hypotheses that have not been tested**.

### ant_007: *Cardiocondyla emeryi* predicted as *Pheidole megacephala* (47.3%)

<img src="test-images/ant_007.png" width="320" alt="Cardiocondyla emeryi on a white mount, body bent">

**Visible in the photo:** the body is bent rather than in a straight side view, and the ant lies on a pale mount that fills much of the background.<br>
**Hypothesis:** the unusual pose and background hide the features the model normally relies on.<br>
**How to test it:** remove the background and scale bar, run the prediction again and compare the scores.

### ant_012: *Pheidole megacephala* predicted as *Strumigenys louisianae* (52.4%)

<img src="test-images/ant_012.png" width="320" alt="Pheidole megacephala in side view with long legs">

**Visible in the photo:** a clear side view of a slender ant with long, thin legs on a plain background.<br>
**Hypothesis:** *Pheidole* has workers of different body shapes, and slender ones like this may be poorly represented among the training photos.<br>
**How to test it:** sort the *Pheidole* training photos by body shape and count how many look like this one.

Photos: ant_007 by April Nobile and ant_012 by Erin Prado, California Academy of Sciences, from AntWeb, CC BY 4.0; resized and padded.

## Try it

With Rust, Python 3.8 or newer and curl installed (use `python3` on Linux):

```sh
git clone https://github.com/Mukhammadjon-O/AntRecognition_Computer-Vision-project.git
cd AntRecognition_Computer-Vision-project
python webui/app.py
```

The page opens in your browser. Press **Set up** once to build the program and download the pretrained encoder (about 45 MB). Then choose a photo of your own or one of the 50 test photos. The same page can train a new model from a folder of photos.

See [setup](docs/setup.md) for the command line, Windows, Linux and NVIDIA GPU builds, and [training](docs/training.md) to reproduce the model or train your own.

## AI assistance

**GPT-6.2 Astra and GPT-6.3 Astra (OpenAI)** wrote the Rust code and trained the model in `models/first/`.

**Claude (Anthropic)** reviewed the project, translated the documentation from Russian to English, built the web interface in `webui/`, added the English species names, fixed bugs in the Rust code and the interface and drafted this README and the files in `docs/`.

**My own work:** I chose the species and photos and split them into training, validation and test sets. I also retrained the model on my own computer with the same data, settings and seed, and got weights identical to `models/first/`.

## Data, credits and licences

- The photos come from [AntWeb](https://www.antweb.org/), California Academy of Sciences, via [GBIF](https://doi.org/10.15468/wqmjjt), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The photographer of every image is credited in [data/first.csv](data/first.csv) and [test-images/labels.csv](test-images/labels.csv). More on the dataset: [data/README.md](data/README.md).
- The code is under the [MIT License](LICENSE). The photos keep their own licence.
