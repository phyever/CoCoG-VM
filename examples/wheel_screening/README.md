# Reviewing ten-image morph wheels

This is a retrospective diagnostic and a template for future studies. Original Experiment 3 screening combined checks on adjacent similarity with visual inspection. The exact original bounds are unavailable. The numbers in `demo.json` were chosen for four synthetic examples only. **Do not use them as study thresholds.** No option removes stimuli, changes an image or uses behavioral or TCC data.

From the repository root, install the packages in `tools/requirements.txt` and run

```sh
python -m tools.stimuli.screen_morph_wheels --demo --config examples/wheel_screening/demo.json --output results/demo
python -m unittest discover -s tests
```

The regular wheel should have no flags. The three other wheels illustrate an almost repeated image, a swap that breaks local ordering, and an isolated image. To draw a distance matrix and adjacent similarity curve for each wheel, install Matplotlib and add `--plot`.

## Real data

Use one numeric NumPy .npy file per wheel under an input directory. Index images from 0 to 9 in generation order. Keep the output in a separate directory. With no configuration, the script reports descriptive metrics and flags coincident vectors only.

```sh
python -m tools.stimuli.screen_morph_wheels --input embeddings --kind embedding --output results/features
python -m tools.stimuli.screen_morph_wheels --input matrices --kind similarity --output results/matrices
python -m tools.stimuli.screen_morph_wheels --input morph --kind images --skip-empty --encoder /path/to/image_encoder --output results/images
```

- Embeddings have ten rows, one nonzero vector per image. The program normalizes each row before computing cosine similarity.
- Similarity and distance inputs are symmetric 10-by-10 cosine matrices with diagonals of one and zero, respectively. Distances equal one minus similarity.
- Image mode reads folders containing one file per index 0 through 9 (JPEG, PNG or WebP, including mixed formats). It needs Pillow, PyTorch, Transformers and safetensors. Use the local CLIP vision checkpoint from h94/IP-Adapter, revision 0859e80, models/image_encoder, with the default Transformers 4.57.6 CLIPImageProcessor. This is the encoder used for retrospective checks. The code does not download weights.
- The Python helper `tools.stimuli.wheel_quality.fidelity(target, observed)` computes Pearson correlations separately for two matched concept axes using two 10-by-2 coordinate arrays. A constant axis gives None. This optional check requires actual intended coordinates.

## Interpreting the reports

`steps.csv` includes all ten adjacent cosine similarities, including 9 to 0. `wheel_metrics.csv` describes each wheel, `flags.csv` identifies image indices and reasons, and `summary.json` records settings and counts. Blank entries mean undefined values. Indices in a flag follow the order around the wheel for local comparisons.

| Optional JSON key | Flag for review |
|---|---|
| low, high | Adjacent cosine **similarity** outside the inclusive interval. Low may indicate discontinuity and high may indicate near duplication. |
| min_pair | Cosine **distance** below this value among any of the 45 pairs. Coincident vectors are always marked. |
| max_cv | Population SD divided by mean adjacent distance exceeds this value. Undefined if the mean is effectively zero. |
| max_jump | Absolute change between consecutive adjacent distances exceeds this value. |
| outlier_z | An image's mean distance to the other nine exceeds the median by more than this many scaled median absolute deviations (1.4826 MAD). When MAD is effectively zero, above-median observations are marked separately. |
| min_rho | Spearman correlation of the 45 distances (rounded to 12 decimals) with shortest circular index separation falls below this value or is undefined. Disabled by default. |

Set thresholds on independent examples with human judgments before using them prospectively. Inspect flagged images alongside the full sequence. A good score cannot establish object identity, perceptual discriminability or conceptual validity. Elliptical trajectories need not have equal steps. Requiring a high circular correlation could favor a particular model geometry. Record candidate counts, decisions, reasons and thresholds before collecting responses.
