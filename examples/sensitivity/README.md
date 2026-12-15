# From images to held-out predictions

The [repository quick start](../../README.md#similarity-matrices-and-sensitivity-analyses) runs both designs with simulated features and responses. Use Python 3.10+ and run commands from the repository root. NumPy and SciPy suffice for array inputs and scoring. Plotting needs Matplotlib. The demo uses smaller balanced sets and a fixed seed. Its scores are illustrative.

## 1. Build named similarity matrices

For existing embeddings, supply a directory containing `condition/object.npy` files. Each contains a numeric 10 by D array with image indices 0 through 9 in generation order. Use the same feature space throughout. A zero vector or incomplete wheel fails validation.

For images, install PyTorch, Pillow, safetensors and Transformers (tested with 4.57.6). Use the local `models/image_encoder` directory from h94/IP-Adapter revision 0859e80, containing the config and safetensors. No model download occurs inside the scripts. Use a separate output directory.

```sh
python -m tools.representations.build_similarity --input exemplar-state/v2_embedding_generated --encoder /path/to/image_encoder --output work/e2.npz --mat
python -m tools.representations.build_similarity --input morph --encoder /path/to/image_encoder --skip-empty --output work/e3.npz --mat
```

The program computes cosine similarity of unit-normalized image embeddings, then takes an equal-weight mean of the ten-by-ten matrices within each set. Rows refer to targets and columns to possible responses. No cyclic recentering or scale conversion is performed. Expected counts are 140 wheels for E2 and 247 for E3. The E3 archive also contains 17 incomplete tool folders. Inspect the JSON log of zero-byte files skipped by explicit request. No quality threshold is applied.

Each NPZ contains `wheels` (condition/object), `similarity` and `rdm` (wheel by 10 by 10, distance = 1 minus similarity), plus `conditions` and aligned `averages` (condition by 10 by 10). The optional MAT export preserves those axes and stores names as cell arrays. MATLAB indices 1 through 10 correspond to image IDs 0 through 9.

Optional concept analysis: add `--projection /path/to/emb_predict_SimpleReg.pt` with the CoCoG-2 checkpoint containing parameters proj.0.weight and proj.0.bias. This applies a linear layer followed by leaky ReLU to the raw embeddings. Add `--normalize-input` to normalize embeddings before the projection. Outputs are stored separately as concept_similarity, concept_rdm and concept_averages. Sensitivity scoring uses the primary image matrices by default. Keep the two representations distinct.

## 2. Supply trial data locally

Create a UTF-8 CSV with the header below. This row is illustrative.

```csv
participant,condition,object,target,chosen
P001,exemplar,aloe,4,5
```

Use pseudonymous identifiers matched across both conditions of a study. Each row represents one probed object. Use underlying image indices 0–9 after mapping displayed buttons back to images. Do not use angular errors, screen positions or distractor identities as responses. Input derives from already prepared trials. Sampling and exclusion decisions must be documented upstream. All wheels in the bundle must appear in the trials. Each set requires equal trial counts across participants. Keep participant records outside the public repository.

| Study | Paired conditions | Design used in the supplementary check |
|---|---|---|
| E2 | exemplar / state | 270 participants, 70 objects per condition, one trial per object |
| E3c | animal_cotton_clothing_plant / food_decorative_greens | 200 logs, 130 trials per set |
| E3d | animal_many_colors_ice / plant_decorative_greens | 168 logs, 130 trials per set |
| E3e | animal_plant_ice / tool_decorative_weaponry | 168 logs, 130 trials per set |

The E3 subsamples reflect available records identifying the probed wheel. Participant IDs may be reused across independent pairs. E3a and E3b are outside this check.

## 3. Run the study designs

```sh
python -m tools.sensitivity.sensitivity e2 --matrices work/e2.npz --trials private/e2.csv --averages private/e2_averages --output work/e2
python -m tools.sensitivity.sensitivity e3 --matrices work/e3.npz --trials private/e3.csv --output work/e3
python -m tools.sensitivity.plot_sensitivity work/e2/scores.csv work/e2.pdf
python -m tools.sensitivity.plot_sensitivity work/e3/scores.csv work/e3.pdf
python -m tools.sensitivity.plot_sensitivity work/e3/scores.csv work/e3_cv.pdf --metric step_cv
```

**E2.** Use the exact archived ten-by-ten cosine similarity matrices in exemplar.npy and state.npy under the averages directory. This override only changes the model inputs. CLIP distances for grouping still come from the image bundle. Omitting the override runs a different analysis with recomputed averages. Sorted object names are permuted with NumPy default_rng seed 20261214, then assigned cyclically to seven folds. Each participant's sensitivity is fitted on 60 objects in one condition and transferred to ten other objects in the paired condition, in both directions. The averages remain fixed across folds. Only behavioral trials are held out. Wheels are split by mean distance over the 45 unique pairs.

**E3.** Fit all source-set trials per participant and predict the paired set, then reverse direction. Use recomputed averages over presented wheels, including the 26 tools. The primary split uses mean adjacent distance including image 9 back to 0 (mean_step). Alternatives omit that transition (mean_other) or use population SD divided by mean over all ten steps (step_cv). For a separate matrix-version check, --averages accepts one condition.npy per set.

**Scoring.** Compare Gaussian TCC with the empirical similarity matrix against a linear similarity of 1 minus shortest circular index distance divided by 5. Fit each model independently by maximum likelihood on a grid from 0 to 40 for E2 or 0 to 20 for E3 in steps of 0.025. Gaussian quadrature uses 128 or 96 nodes respectively, with a higher-order check every 40 grid points. An upper-bound fit stops the analysis.

- scores.csv gives mean negative log likelihood per trial within wheel and the gain (linear minus empirical) in nats. Positive values favor empirical similarity.
- summary.csv weights wheels equally. Each set is ranked separately. The lower half has floor(n/2) wheels. Object names break ties and split_tied flags a tie across the boundary.
- Figures show one point per wheel, group means and zero gain. The E3 groups are identified by the predicted set.
- The observed-data reference check using the local research inputs yielded positive gains for 69/70 objects in each E2 direction and 228/247 E3 wheels. Simulated inputs will produce different values. The checks describe variation among tested stimuli and cannot establish how untested stimuli would affect memory.

## Tests

```sh
python -m unittest discover -s tests
```

Tests include a Gaussian probability cross-check, fold balance, separation of held-out objects, odd group sizes, indexing errors and matrix ordering. The supplementary scripts do not implement the original five-model comparison.
