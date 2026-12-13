# LitePert

**Lightweight prediction of single-cell perturbation responses**

[Project page](https://ray-nh.github.io/LitePert/) · [Model collection](https://huggingface.co/Raynh945/LitePert) · [Results](results/README.md)

LitePert predicts changes in gene expression from control cells and a representation of the perturbed targets. LitePert-MV adds a regression branch that compares targets through functional annotations, control expression and measured responses. Its weights are learned from errors on targets held out inside the training set. The regression branch computes one prediction per condition, so the neural branch can process fewer control cells.

![LitePert-MV, with the cell-level neural branch above and the target-level regression branch below](figures/fig1.png)

## Models and processed data

Download the [public model collection](https://huggingface.co/Raynh945/LitePert) with Python 3.11 or 3.12. The installer verifies the SHA-256 digest of each archive and leaves matching local files in place. It stops if a local file has different contents.

```sh
python scripts/download_artifacts.py --output assets
python -m pip install "torch>=2.6,<3" numpy h5py safetensors
python assets/transfer/load_litepert.py
python assets/k562/load_k562.py --demo
python assets/mv/verify.py --transfer assets/transfer
```

| Archive | Size | Contents |
| --- | ---: | --- |
| [Core](https://huggingface.co/Raynh945/LitePert/resolve/main/litepert-core.zip) | 51 MB | All 18 neural heads, model definition and CPU loader |
| [Prepared inputs](https://huggingface.co/Raynh945/LitePert/resolve/main/litepert-prepared.zip) | 66 MB | Split assignments, gene and row indices, control summaries, condition profiles and matrix reconstruction |
| [Features](https://huggingface.co/Raynh945/LitePert/resolve/main/litepert-features.zip) | 84 MB | 1,667 aligned targets, normalized vectors, description features, GO annotations and similarity matrices |
| [LitePert-MV](https://huggingface.co/Raynh945/LitePert/resolve/main/litepert-mv.zip) | 2.4 MB | 54 fitted regressions and six Norman combination models |
| [K562](https://huggingface.co/Raynh945/LitePert/resolve/main/litepert-k562.zip) | 47 MB | 10 neural heads over five held-out target groups, aligned feature indices and regression estimates |

The two neural examples use a mean control profile and a cached projection. For all neural heads, obtain the matching [scGPT-human checkpoint](https://huggingface.co/wanglab/scGPT-human/resolve/a24c237737a40f3720f75abb555489e9fe753be6/best_model.pt) from the upstream project. The full benchmark averages individual predictions and requires the original controls.

```sh
python assets/transfer/load_litepert.py --all --scgpt best_model.pt
python assets/k562/load_k562.py --demo --family neural --fold 3 --scgpt best_model.pt
```

To rebuild the dense arrays, extract the matching GEARS H5AD file from one of the [original archives](https://huggingface.co/Raynh945/LitePert/blob/main/SOURCES.md) and point the reconstruction script at it. For example, use the Adamson file for this command.

```sh
python assets/transfer/rebuild_matrices.py --root assets/transfer --dataset adamson --h5ad perturb_processed.h5ad
```

The three source archives reproduced all 36 dense arrays by SHA-256. The release contains processed indices and condition-level summaries. It excludes raw cell matrices, cell identifiers, upstream checkpoints and optimizer states. See the [source credits and terms](https://huggingface.co/Raynh945/LitePert/blob/main/SOURCES.md) and [archive checksums](https://huggingface.co/Raynh945/LitePert/resolve/main/SHA256SUMS).

## Check the results

Clone the repository and run the following command from its root. Python 3.11 or 3.12 is sufficient. This check runs offline without a GPU or any third-party package.

```sh
python scripts/verify_results.py
```

The script reads split metrics, timing records, comparison tables and two rounds of benchmark scores. It recalculates the main estimates and checks consistency between tables. To redraw Figures 2–5 from the same CSVs, use a dedicated plotting environment. The pinned plotting packages use NumPy 2, while the model scripts use NumPy 1.26.

```sh
python -m pip install -r scripts/requirements.txt
python scripts/plot.py
```

The plots are written to `replots/`. See the [core experiments](experiments/core/README.md) and [extension experiments](experiments/extension/README.md) for CPU tests, dependencies, input schemas and the order of fit and evaluation commands.

## Findings

### Generalization to held-out conditions

The benchmark covers Adamson, Norman and Replogle RPE1. We evaluated three seeds per dataset for each of two split protocols. The standard split holds out perturbation conditions following the GEARS protocol. The module split holds out targets grouped by Gene Ontology biological processes.

| Protocol | MSE reduction vs LitePert | 95% interval | MSE reduction vs equal blend |
| --- | ---: | ---: | ---: |
| Standard | 22.72% | 19.93–25.52% | 14.27% |
| GO module holdout | 17.06% | 14.55–19.62% | 10.56% |

The equal blend averages LitePert and GenePT regression predictions. Each relative reduction is calculated from the two means over nine dataset–seed combinations. The intervals resample perturbation conditions in pairs across methods, keeping fitted models, splits and retrieval pools fixed. They describe sensitivity to condition composition. [Figure 2](figures/fig2.png) includes the results for each dataset.

For the separate target holdout study, we excluded all training conditions containing a test target. Compared with GenePT regression, the ranking regressor reduced MSE by 9.41% on Adamson, 7.36% on Norman and 18.12% on RPE1. In a separate Norman study with 102 measured single perturbations, learning the residual of a calibrated additive model reduced MSE by 27.15% across 128 double perturbations.

### When annotations help

We partitioned the 843 targets shared by K562 and RPE1 into five groups. Each group was tested once, with another 84 targets reserved for validation in each round. A reference is the response measured for the same target in the other cell line.

| Predicted cell line | MSE reduction from adding annotations without a reference | With a reference |
| --- | ---: | ---: |
| K562 | 10.95% | 1.25% |
| RPE1 | 11.72% | 1.16% |

[Figure 3](figures/fig3.png) shows both directions of transfer. The larger gains occurred for targets without a measured reference.

### Inference cost

In the K562 benchmark, reducing the neural input from 300 control cells to 8 in the same fused model reduced total inference time from 40.647 s to 1.202 s. The relative MSE increase was 0.0033%. The separate comparison against the original 300-cell LitePert model gave a 33.67× speedup and a 22.64% reduction in MSE. Times sum the five group medians of three timed runs each on one A800 after warm-up. [Figure 4](figures/fig4.png) compares all eight configurations.

### SC-Arena

[Figure 5](figures/fig5.png) compares two API model identifiers on five tasks. Each model completed 2,208 of 2,216 questions in each of two rounds. Four tasks have complete coverage. Scientific question answering covers **246 of 254** questions. The eight missing questions are excluded from available-case means.

| Model ID | Cell type | Generation | Description | Perturbation | Science QA | Available total / 500 | Full-set bounds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| deepseek-v4-pro | 45.48 | 61.22 | 71.27 | 38.77 | 75.81 | 292.54 | 290.15–293.30 |
| gpt-6.2-sol | 52.70 | 60.23 | 70.56 | 25.29 | 72.97 | 281.74 | 279.45–282.60 |

Each task score is the mean of two rounds of 0–5 ratings by `gpt-4o-mini`, multiplied by 20. Totals sum the five unrounded means on the 100-point scale. The bounds assign 0 or 5 to every missing rating. These are project measurements on the available questions.

A separate supervised analysis checks predicted directions on 138 perturbation questions, weighting each question equally. Training excludes conditions involving the test targets. The multi-view regressor achieved 85.45% balanced accuracy, 5.13 percentage points above the training mean baseline. This endpoint measures the average of up- and down-regulation recall and is independent of the language judge's rating scale.

## Repository guide

| Location | Contents |
| --- | --- |
| [experiments/core](experiments/core/) | Neural model, multi-view regression, split evaluation, ablations, target and combination holdouts |
| [experiments/extension](experiments/extension/) | Cross-cell-line validation, annotation ablations, joint inference, timing and paired scoring |
| [results](results/README.md) | Aggregate CSVs, per-split metrics, resampling estimates and coverage counts |
| [scripts](scripts/) | Verified artifact downloads, offline consistency checks and plotting code |
| [figures](figures/) | Model diagram and report figures |

The tables support offline verification of the reported point estimates and redrawing the plots. The downloadable model collection provides the fitted tensors, processed splits and functional feature banks. Refitting from scratch also requires external inputs and the original training setup. SC-Arena results are distributed as aggregate scores only.

## Data and attribution

Dataset references include [Adamson et al.](https://pubmed.ncbi.nlm.nih.gov/27984733/), [Norman et al.](https://pubmed.ncbi.nlm.nih.gov/31395745/) and [Replogle et al.](https://pubmed.ncbi.nlm.nih.gov/35688146/). Related resources include [GEARS](https://github.com/snap-stanford/GEARS), [scGPT](https://github.com/bowang-lab/scGPT), [GenePT](https://github.com/yiqunchen/GenePT) and [SC-Arena](https://arxiv.org/abs/2602.23199).

The project code is distributed under the [MIT License](LICENSE). External datasets, annotations, models and benchmark materials remain subject to their respective terms.
