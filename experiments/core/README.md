# LitePert core experiments

This directory contains the neural model definition, regression estimators, the LitePert-MV benchmark, and two generalization studies. The scripts operate on prepared perturbation-response matrices. They make no network requests.

## What runs here

| Task | Inputs beyond Python packages |
| --- | --- |
| CPU smoke test | None. Uses small synthetic tensors and makes no performance claims. |
| Score stored predictions | Compatible prediction arrays and metadata under `evidence/` and `tables/`. |
| Fit the regression heads for the target and pair studies | Five feature assets, raw H5AD matrices, and the retained-cell metadata and index arrays for standard seed 1. |
| Rebuild the 18 main comparisons | All of the above plus the prepared splits, baseline predictions, checkpoints, and run manifests described below. |

For inference and the prepared splits, use the [portable model collection](https://huggingface.co/Raynh945/LitePert) and the [download instructions](../../README.md#models-and-processed-data). The standalone loader restores the 18 fitted heads and supports a CPU example. Set `LITEPERT_ROOT` to the extracted `assets/transfer` directory for the public feature builder. Rebuilding the study end to end also requires the original source matrices, external checkpoints, historical run records and training setup. The native run layout below describes those additional inputs. The historical training driver is outside this distribution.

## Environment and quick check

Run from `experiments/core` in a Python 3.11 or 3.12 environment. The scripts use `hashlib.file_digest` and rely on assertions for integrity checks. Keep Python optimization disabled.

```sh
python -m pip install -r requirements.txt
python -B code/smoke.py
python -B code/check_run.py
```

The smoke test checks the neural forward pass, target order invariance, nonnegative regression, ranking calibration, composition, pair prediction and metric ties. The workspace check uses temporary synthetic files to test UTF-8 parsing, mapping conflicts, input changes and protection of existing artifacts. `LITEPERT_DEVICE` defaults to CUDA when available and CPU otherwise. Large datasets require substantially more memory than the smoke test.

**Only load model weights from sources you trust.** Install a patched PyTorch 2.x build compatible with your accelerator. The minimum version of 2.6.0 accounts for [the PyTorch checkpoint loading advisory](https://github.com/pytorch/pytorch/security/advisories/GHSA-53q9-r3pm-6pq6). Check the source and expected digest of each checkpoint before loading it.

## Run directories

Set the following environment variables before starting Python. Keep their values fixed across all stages of one run.

- `LITEPERT_ROOT` selects the input directory. The default is `experiments/core/inputs`.
- `LITEPERT_CORE_OUT` holds `tables/`, `pred/` and `evidence/`. The default is `experiments/core`. Use the same output path when running the sibling extension or offline scorers. Code and default inputs stay in their original locations.
- Choose a **fresh output directory** for each new run, input change, code change or restart after interruption. Keep all original data and previous results intact. Use separate directories for input data, core outputs and extension outputs.

In a POSIX shell, for example, set both directories before the main commands.

```sh
export LITEPERT_ROOT="$HOME/litepert/inputs"
export LITEPERT_CORE_OUT="$HOME/litepert/runs/core-001"
```

Start with `python code/v2_assets.py`. It refuses to initialize nonempty output subdirectories. Run each stage once in order. The scripts create files exclusively and refuse to reuse old training records. For scoring archived predictions, copy only the required input archives and source tables to a separate output directory so derived tables can be created there.

The preparation stage records a digest of the input directory and relevant filenames, sizes and modification times. Subsequent core fitting and evaluation commands check this digest alongside their original artifact checks. Keep all inputs immutable. The metadata check cannot identify an in-place edit if file size and timestamp remain identical. The offline scoring scripts operate on prediction archives independently of the input root.

## Input contract

Paths in this section are relative to `LITEPERT_ROOT`. The experiment IDs are `adamson`, `norman` and `replogle_rpe1_essential`. Seeds are 1, 2 and 3. Store JSON as UTF-8 and use numeric or fixed-width string arrays in NumPy archives.

### Shared inputs

- `data/functional_prior_v1/target_bank.npz` supplies aligned `canonical_symbols` and `normalized_vectors`. Each record in `data/functional_prior_v1/manifest.json` under `bundles` has `input_target_rows` with `dataset_gene`, `bank_row` and `canonical_symbol`.
- `data/mechanism_v1/fact_bank.npz` contains the same `canonical_symbols`, `canonical_vectors` and `mask`. The vector dimensions are source, gene, item and feature. The mask covers gene and item.
- `data/mechanism_v1/assets/target_go_annotations.jsonl` contains `gene`, `go_id` and `unqualified_gene_level`. The `terms` object in `data/mechanism_v1/assets/go_ontology_index.json` supplies `obsolete` and `safe_grouping_parents` per GO identifier.
- `code/v2_assets.py` checks the five files above against the historical SHA-256 values. For your own compatible assets, provide `asset_hashes.json` at the input root as a JSON object mapping exactly those five relative paths to their SHA-256 digests. Use forward slashes.
- `data/raw/<dataset>/perturb_processed.h5ad` stores a CSR matrix at `X` and gene names at `var/gene_name` in the ordering used by the prepared arrays. The training response view is reconstructed from training rows only.

### Prepared splits and baseline runs

| Protocol | Prepared directory | Baseline run directory |
| --- | --- | --- |
| Standard | `data/processed/<dataset>/seed<s>` | `results/functional_prior_v1/<dataset>/functional_true/seed<s>` |
| GO module holdout | `data/mechanism_v1/processed/<dataset>/seed<s>` | `results/mechanism_v1/<dataset>/functional_reference/seed<s>` |

Replace `<s>` with the seed number, e.g. `seed1`. Both protocols consume existing split assignments.

- Each prepared directory has `metadata.json`, `split.json` with `train`, `val` and `test` condition names, and `de_indices.json` with 20 output indices per evaluated condition. Metadata describes the conditions, perturbation indices, input/output genes, original column indices, dimensions and training-only panel selection. The output panel contains 1,000 genes.
- The NumPy files are `expression.npy`, `control_expression.npy`, `control_mean.npy`, `input_control_mean.npy`, `condition_ids.npy`, `control_idx.npy`, `train_idx.npy`, `val_idx.npy`, `test_idx.npy` and `original_row_indices.npy`. For the target holdout study only `metadata.json`, `condition_ids.npy`, `control_idx.npy` and `original_row_indices.npy` are needed from the standard seed 1 directory.
- Each baseline directory has `run.json` with `run_signature` and `data_sha256`, `train_complete.json` and `complete.json` with `artifact_sha256`, and `best_model.pt`. Checkpoints must contain `run_signature` and a compatible `model` state dictionary. Use trusted inputs.
- `train_targets.npz` provides `train_rows`, `condition_ids`, `condition_names`, `condition_means`, `condition_counts` and `control_mean`. Each of `validation_predictions.npz` and `test_predictions.npz` provides `conditions`, `predictions`, `truth` and `control_mean`. Corresponding `validation_metrics.json` and `test_metrics.json` store a `metrics` object for baseline consistency checks.

The public replay in `v5_single.py` uses a strict `FunctionalPriorScJev` state dictionary for both protocols and restores both frozen embedding buffers from the hashed checkpoint. The historical module-model factory was unavailable. Checkpoint signature and file integrity checks remain in place. Identical replay on the original hardware and checkpoints has not been tested.

The sibling extension can import `code/scjev/scgpt_adapter.py`. Supply `args.json`, `vocab.json` and `best_model.pt` in the checkpoint directory (default `checkpoints/scgpt` under the input root). The original symbol resolver was unavailable. The replacement uses exact vocabulary matches or an explicit `gene_aliases.json` object mapping input symbols to vocabulary symbols. It raises an error on unknown symbols. The core checkpoint replay does not require a separate scGPT download.

## Main comparison

```sh
python code/v2_assets.py
python code/v2_train.py
python code/v2_eval.py
python code/v2_profiles.py
python code/v3_train.py
python code/v3_eval.py
python code/v4_train.py
python code/v4_eval.py
python code/v5_single.py
python code/v5_anchor.py
python code/v6_ablate.py
python code/v6_benchmark.py freeze
python code/v6_benchmark.py test
python code/mv_independent.py
```

The first regression uses target similarities and controls. The second adds training-response profiles. Four internal target groups generate held-out predictions within the training data for fitting the nonnegative weights and ranking adjustment. For a paired condition one randomly selected target determines the evaluation group. Fitting excludes every condition involving a held-out target. Norman also uses measured training singles or predicted single responses to estimate paired responses.

`freeze` records the validation results and hashes in `tables/mv_freeze.json`. `test` writes `tables/mv_test.csv`, `tables/mv_conditions.csv`, `tables/mv_complete.json` and per-split prediction archives under `evidence/{standard,module}/`. Both protocols now store their own reference arrays. `mv_independent.py` also accepts the older standard archives when their separate reference arrays are available. It recomputes 13 methods across 18 groups, checks the five metrics and calculates paired bootstrap intervals with fixed test pools. Historical test sets were already known during development.

## Generalization studies

Run these commands after `python code/v2_assets.py`. They can run independently of the main comparison. The pair study consumes the Norman outputs of the target study.

```sh
python code/cold_study.py freeze
python code/cold_study.py fit
python code/cold_score.py
python code/pair_study.py freeze
python code/pair_study.py fit
python code/pair_score.py
```

- The target study partitions targets into five groups. Each condition is evaluated once, with a randomly selected member assigning pairs to a group. Training excludes every condition involving any target from the test group. It compares regression heads at full and half training budgets on a control-selected panel. This study evaluates the regression component separately from the full neural mixture.
- The Norman study retains 102 measured single responses and repartitions the 128 pairs into five test groups in each of ten repetitions. A separate four-way partition of training pairs is used for calibration. All repetitions share the same 128 pair identities. Bootstrap sampling uses those identities as the sampling units.

The score scripts produce `tables/cold_summary.csv`, `tables/pair_summary.csv`, per-group tables and gain tables. For saved predictions the score scripts can run directly with NumPy and SciPy. Delta Pearson correlates the predicted and observed changes from the control mean across genes. PDS ranks the matching observed response by L1 distance among the current test responses and uses `1 - (midrank - 1) / N` for a test pool of size `N`.
