# CoCoG-VM

A dataset for visual memory research built on the CoCoG image families.

## Overview

This repository contains image families and related state/exemplar data organized for visual memory experiments. The data are arranged into semantic categories and morph families to support stimulus selection and controlled comparisons.

## Similarity matrices and sensitivity analyses

The [analysis guide](examples/sensitivity/README.md) covers image encoding, optional CoCoG-2 concept projections, cosine matrices, MATLAB export, Experiment 2 object folds and Experiment 3 cross-set predictions. Start with a synthetic run from the repository root:

```sh
python -m pip install -r tools/requirements.txt matplotlib
python -m examples.sensitivity.sensitivity_demo --output demo
python -m tools.representations.build_similarity --input demo/e2/features --output demo/e2.npz --mat
python -m tools.sensitivity.sensitivity e2 --matrices demo/e2.npz --trials demo/e2/trials.csv --output demo/e2/results
python -m tools.sensitivity.plot_sensitivity demo/e2/results/scores.csv demo/e2.pdf
python -m tools.representations.build_similarity --input demo/e3/features --output demo/e3.npz --mat
python -m tools.sensitivity.sensitivity e3 --matrices demo/e3.npz --trials demo/e3/trials.csv --output demo/e3/results
python -m tools.sensitivity.plot_sensitivity demo/e3/results/scores.csv demo/e3.pdf
```

These Python scripts implement the supplementary Gaussian TCC checks. The demo uses simulated choices. The study's participant records, archived model inputs and original MATLAB fitting pipeline are not included. The real Experiment 2 analysis needs archived condition averages as well as CLIP distances.

## Checking a morph wheel

Use the [wheel screening example](examples/wheel_screening/README.md) to review neighboring similarities, abrupt changes, near duplicates, unusual images and circular ordering. The diagnostics use images or arrays only. They were developed after data collection and do not reconstruct the original screening thresholds.

## Code map

| Directory | Contents |
|---|---|
| [tools/stimuli](tools/stimuli) | Inventory and wheel screening |
| [tools/representations](tools/representations) | Similarity matrices and MATLAB export |
| [tools/sensitivity](tools/sensitivity) | Supplementary E2 and E3 analyses and plots |
| [tools/tcc](tools/tcc) | Reference choice probabilities |
| [examples/tcc](examples/tcc) | Synthetic transfer and geometry demos |
| [examples/sensitivity](examples/sensitivity) | Reproducible demo inputs and study guide |
| [modeling](modeling) | Status of the original study fitting code and input files |
| [tests](tests) | Numerical and input validation tests |

Run the module commands from the repository root. For the original flat scripts, use [version 2bf482f](https://github.com/phyever/CoCoG-VM/tree/2bf482f).

## Repository structure

- `exemplar-state/`
  - `v1_text_prompted/` - exemplar and state data generated from text prompts
  - `v2_embedding_generated/` - exemplar and state data generated from embeddings
- `morph/`
  - `animal_cotton_clothing_plant/`, `animal_many_colors_ice/`, `animal_plant_ice/`, `food_decorative_greens/`, `plant_decorative_greens/`, `tool_decorative_weaponry/`
  - Subfolders contain individual concept families (each folder includes an `info.txt`).

## Usage notes

The morph archive has 264 numbered wheel folders. Only 247 contain ten usable images. In the tool set, 17 of 43 folders contain zero-byte placeholders (164 empty files in total). The Experiment 3e task used the 26 complete tool wheels. The inventory reports file sizes and warns about empty files. To inspect the usable wheels, explicitly pass `--skip-empty` in image mode and review `skipped_empty` in the summary.

- This repository is large and may take time to clone and push.
- Consider Git LFS if you plan to add large binary assets.

## Stimulus validation and TCC choice probabilities

From the repository root, create a CSV inventory of the numbered stimulus images:

```sh
python -m tools.stimuli.stimulus_inventory --output stimulus_inventory.csv --sha256
```

The inventory uses repository-relative paths and checks that each wheel has one image at each index from 0 to 9. The optional SHA-256 column identifies exact file contents. The embedding-generated exemplar and state folders each contain the 70 object categories used in the formal Experiment 2 trials.

`tools/tcc/tcc_choice.py` provides Gaussian and Gumbel (softmax) TCC choice probabilities for a supplied target-by-candidate similarity matrix and sensitivity parameter. It can be used to check model calculations on new similarity matrices. It contains no participant data or fitted parameters. The full study fitting pipeline is outside the scope of these utilities.

```sh
python -m pip install -r tools/requirements.txt
python -m unittest discover -s tests
```

### Example using synthetic responses

Run the end-to-end TCC example after installing the dependencies above:

```sh
python -m examples.tcc.tcc_transfer_example --output tcc_example.json
python -m examples.tcc.tcc_transfer_example --noise gumbel
```

The script creates two ten-option conditions with different synthetic cosine
similarity matrices and simulates responses with a shared sensitivity. It fits
one sensitivity per model using only the source-condition responses and
transfers each estimate unchanged to the held-out condition. The comparison
model uses a linear function of circular distance in both conditions.

The JSON report lists the generating sensitivity, the source fit, and the
negative log likelihood per trial in each condition. A positive held-out gain
indicates that the synthetic cosine model had lower held-out negative log
likelihood. The data are generated from that model, making this a workflow
check rather than an empirical comparison. The script uses no participant data.

To adapt the example, supply one target-by-candidate similarity matrix and
one equally shaped integer response-count matrix per condition. Match the row
and column order to the target and response image indices, respectively, and
keep the similarity scale consistent across conditions for parameter transfer.

### Synthetic geometry sensitivity example

```sh
python -m examples.tcc.tcc_geometry_example --outdir geometry_results
python -m examples.tcc.tcc_geometry_example --noise gumbel --outdir geometry_results
```

The script holds sensitivity and the shared component of the cosine
representation fixed. It compares a uniformly spaced ten-option wheel with
increasing local clustering and increasing similarity between one adjacent pair.
The positions lie on a circle in each scenario, so the resulting cosine matrices
come from valid unit-vector embeddings.

The summary CSV reports mean and minimum pairwise cosine distance, mean and
target-specific extremes of correct-choice probability, and the mean
total-variation distance from the uniform wheel's choice distributions. The
predictions CSV gives every target-response probability and its signed wheel
offset. The simulation illustrates sensitivity to hypothetical geometries.
It uses no observed responses and cannot estimate the effect of stimulus
screening or predict how participants would respond to discarded stimuli.

## Citation

If you use this dataset, please cite the associated paper or project page. (Add citation details here.)

## License

TBD. Please update this section with the intended license.
