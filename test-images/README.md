# Held-out specimens

All 50 PNGs are 512 × 512 RGB images. There are five independent specimen IDs for each of the ten species. The filenames were shuffled before export. Use [labels.csv](labels.csv) as the answer key. Its hashes identify these PNGs, while [the complete manifest](../data/first.csv) records the original JPEGs.

From the repository root, run the following after setup.

```sh
cargo run --release --locked -- test --model models/first --images test-images
cargo run --release --locked -- predict --model models/first --image test-images/ant_001.png
```

The test command checks the labels and file hashes, runs inference, and reports top-1 results without a rejection threshold. Only listed files count. Use predict for a new photo. Keep this folder separate from training and validation.

## Image credits

Photos from [AntWeb](https://www.antweb.org/), California Academy of Sciences. [GBIF dataset](https://doi.org/10.15468/wqmjjt), accessed 23 December 2026. Each photo is credited to the photographer and rights holder in its row of [labels.csv](labels.csv), which includes the specimen ID, original image and links to the AntWeb and GBIF records. The selected photos are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They were oriented, converted to RGB, proportionally resized, padded, and saved as PNG. Keep the credits with the images.
