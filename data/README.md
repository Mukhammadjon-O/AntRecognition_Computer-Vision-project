# Dataset v0.3

[first.csv](first.csv) fixes 300 side-view photos of 300 different specimens. Each species has 20 photos in train, 5 in validation and 5 in test. Species were chosen by the availability of labelled photos. They belong to ten different genera, so accuracy on closely related species of one genus needs a separate check.

The data comes from [AntWeb via GBIF](https://doi.org/10.15468/wqmjjt), California Academy of Sciences, 23 December 2026. For each record, the first side-view photo with a [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) licence and a named photographer was taken. Where the data allowed, repeated collection numbers and matching country, locality and date were excluded within a species. Caste is not recorded for every specimen. Images may contain pins, scale bars, preservation artefacts and differing backgrounds. High-resolution originals were used. After orientation is applied, each image is converted to RGB and fitted into a 512 × 512 square with padding.

Running `setup --training` from the project root downloads the originals from the links in the CSV and checks their SHA-256. To test the trained model, the [exported PNGs](../test-images) and the weights are enough. The PNG CSV has its own checksums.

## Your own dataset

`raw.example.csv` only shows the format, with made-up identifiers. The files it lists are not in the repository. Replace every row with real photos.

| Column | Content |
|---|---|
| `path` | Path relative to the CSV, or absolute |
| `species` | Verified scientific species name; this becomes the model's label |
| `specimen_id` | Unique ID of the specimen or series across the whole dataset |
| `source` | URL of the original photo or specimen record |
| `license` | Verified terms of use for the photo |
| `split` | Optional; `train`, `val` or `test` after `prepare` |
| `credit` | Photographer, rights holder and project |
| `specimen_url` | Specimen page |
| `gbif_url` | GBIF record |
| `sha256` | Optional; `prepare` fills in the file hash |

Start with comparable photos of workers. Exclude uncertain species identifications, unreadable shots and photos where a name label gives the class away. Credits, specimen pages and GBIF records are kept in the manifest, cache and test export.

Formats: JPEG, PNG and WebP. Photos with transparent areas are refused, so save them on a plain neutral background first. The decoder applies EXIF orientation. Images may be at most 8192 × 8192. Larger photos than 512 × 512 are fine, because every photo is shrunk to fit. Decoding one of the maximum size takes about 200 MB of memory, or more with an alpha channel or 16-bit colour.

All views of one specimen get one `specimen_id`. If the specimen is unknown, group by shooting series. Several specimens sharing a label, background or session may need a larger group.

Splits are stratified by species at the specimen or session level, about 70/15/15, keeping at least one specimen of each species in validation and test. Each species needs at least three independent groups. This is a technical minimum, not enough to judge quality.

Exact duplicate files and decoded RGB pixels are rejected. Resizing, rotation, compression or cropping can get past that check, so look for such copies by hand before splitting.

If labels or images change, create a new manifest and cache and retrain the head. Do not reorder the classes in `cache.json` or `model.json`: the order defines the meaning of the network's outputs.

## English names

[english_names.csv](english_names.csv) lists an English common name and its source for four of the ten species: *Camponotus maculatus*, *Cardiocondyla emeryi*, *Pheidole megacephala* and *Tapinoma melanocephalum*. For the other six no established name was found, so only the Latin name is shown. The file is built into the program; rebuild after editing it.
