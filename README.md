# Similarity-based compression of 3D Gaussian Splatting

Jianda Chen, Elizabeth Samotyj, Jordan Sebring, Nuri Abdul-Rahman and Jason S.

This project tests seven ways to compare pairs of Gaussians for extra pruning or
merging. The starting point is the Garden PUP80 model: 565,948 Gaussians left after
PUP removes 80% of the original model.

## See the results

```bash
python run.py
```

This prints the saved results. It runs with just Python; it does not start a GPU
experiment.

- `results/metrics.csv`: results for all 108 compressed models.
- `results/per_view.json`: measurements for each of the 24 test views, including
  the unchanged starting model.
- `results/pup_scores.npy`: the saved PUP importance scores used for the controls.

The 108 models come from seven scores with two actions each, plus PUP deletion
and three random deletion seeds, at six removal rates: 1%, 5%, 10%, 25%, 30%, 35%.
Every rate removes that fraction of PUP80, starting from PUP80 again. No retraining.

## Run it yourself

Use Python 3.11 or newer in WSL. Activate an environment with CUDA-enabled
PyTorch, gsplat and PUP installed. `requirements.txt` lists the other Python
packages used here.

You also need the gsplat and PUP source folders. The code imports gsplat from the
Python environment, gsplat's camera loader from its examples folder, and PUP's
renderer from its source folder.

Set these four paths in `settings.toml`:

| Setting | What to point it at |
|---|---|
| `model` | The Garden PUP80 `point_cloud.ply` |
| `scene` | The Garden dataset folder, including images and the COLMAP reconstruction |
| `pup_source` | The `gaussian-splatting-pup` source folder |
| `gsplat_examples` | The `examples` folder inside the gsplat source folder |

Relative paths start from `settings.toml`. The supplied paths assume this folder
sits beside the original `3DGS` folder. Change them on another machine. Keep the
matching downsampled images: the PUP renderer uses `images_8_pup_exact` by default,
and gsplat uses `factor = 8`.

Start with a small GPU check:

```bash
python run.py --smoke
```

This runs all seven scores and both actions using two training views, one test
view, 500 sampled pixels, support in one view, four neighbors, and 1% removal.
It saves to `output/smoke`. These small settings are just a check that things run.

For the full experiment:

```bash
python run.py --run
```

The full run collects contributions over all 161 training views, then evaluates
all methods and removal rates on 24 test views. It takes much longer and saves
to `output/full`.

A few options:

```bash
python run.py --run --percents 1 5       # only these two removal rates
python run.py --prepare-only            # collect scores, skip compression/evaluation
python run.py --run --output output/new # use a different output folder
python check.py                        # small numerical checks, no GPU or scene needed
```

Repeating a command reuses its saved scores and finished measurements. Use a new
output folder after changing settings. `output/` is ignored by Git.

## Code and methods

| File | What is in it |
|---|---|
| `run.py` | Runs the experiment and saves the measurements |
| `gaussians.py` | PLY loading, parameter scores, pair selection, deletion and merging |
| `signatures.py` | Training contributions, eligible pairs and contribution scores |
| `rendering.py` | Calls to gsplat and PUP, plus image-quality measurements |
| `hessian.py` | Analysis of the saved cross-Gaussian sensitivity blocks |
| `check.py` | Small numerical examples to check the calculations |

A Gaussian is eligible if it contributes to sampled pixels in at least five
training views. Each eligible Gaussian gets its 18 nearest eligible neighbors in
3D. Duplicate pairs are removed. All seven scores rank this same pair list.

| Score in the code | What it compares |
|---|---|
| `geometry` | Position, size and orientation using Bhattacharyya distance, mapped to `1-exp(-distance)` |
| `color` | Geometry plus squared base-RGB difference divided by 3 |
| `opacity` | Geometry and color plus squared opacity difference |
| `sh` | Geometry, color and opacity plus normalized higher-order SH difference |
| `camera_sampled` | Cosine similarity of camera totals estimated from 5,000 pixels per training view |
| `camera_full` | Cosine similarity of camera totals using every pixel |
| `pixel_full` | Cosine similarity of the individual pixel weights across all training views |

A contribution weight is alpha times transmittance. Up to 24 contributors are
kept per pixel; weights below 0.005 are dropped. Full-pixel scores are calculated
from accumulated dot products and squared norms, so the huge signatures do not
have to be stored.

Smaller parameter differences or larger contribution cosines rank first. Pairs
are selected in that order, without reusing a Gaussian. Deletion removes the
member with the lower total full-pixel contribution. Merging uses opacity-weighted
position and SH coefficients, with covariance moment matching for the shape.
Merged opacity is `1-(1-alpha_a)*(1-alpha_b)`.

PUP and random deletion can select from the whole model. The pair methods use
the eligible pair list. If a method runs out of disjoint pairs, it is marked
unavailable at that removal rate.

The supplied PUP scores belong to this exact Garden PUP80 model. The code checks
the model and score checksums before using them. This code starts from a trained
model and reuses those PUP scores; training and PUP score calculation are outside
this submission.

To reuse the original completed numeric search cache, pass
`--evidence /path/to/search/cache` along with `--run`. This checks the saved model
and file hashes, then skips collection. It reads data files only. A fresh
collection can differ slightly because of floating-point addition order.

## Hessian analysis

```bash
python hessian.py
```

This prints the saved summary. `results/hessian_histograms.npz` contains the small
histogram and distance-bin arrays used for the analysis.

To process the completed raw capture:

```bash
python hessian.py --run /path/to/native_pup_all_views_v2 \
  --model /path/to/PUP80/point_cloud.ply --output output/hessian
```

This reads the stored pairs in chunks and writes `summary.json` and
`histograms.npz`. Add `--max-partitions 1` for a partial reader check.

Interaction strength is `norm(H_pq)/sqrt(norm(H_pp)*norm(H_qq))`, using Frobenius
norms. Distance is measured both between centers and relative to the Gaussians'
combined spread. Ratios with zero diagonal norms are counted separately.

The blocks come from native PUP XYZ/log-scale rendering derivatives, accumulated
over every pixel in 161 training views. They approximate loss curvature. The
analysis covers all stored co-rendering pairs, and a strong interaction alone
does not give a pruning rule.

The raw capture is about 100 GB and is not included here. Its custom CUDA capture,
disk merging code and per-Gaussian strongest-partner analysis stay in the original
research repo. This submission contains the strength/distance analysis and saved
results. There is no Hessian-based deletion result.

## Dependency fixes and checks

[dependency_patches/README.md](dependency_patches/README.md) explains where to copy
the five files in `replacement_files.zip` and how to rebuild the dependencies.
The ZIP also records the source versions used. The full dependency repositories,
model files and dataset must be supplied separately.

The small GPU run was checked, and all 18 variants at 1% removal were replayed
using the saved search data. Their MSE, PSNR and SSIM matched the original results
exactly on all 24 test views. The bundled six-rate results are from the original
completed experiments; the full collection and sweep were not rerun when making
this smaller version.
