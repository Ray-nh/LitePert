# LitePert extension experiments

These scripts run the matched K562 and RPE1 study, annotation ablations, reverse transfer and the eight-configuration K562 inference benchmark. Run each command in a separate process from this directory. The training modules use the project code in [../core/code](../core/code). The prepared data, reference annotations, encoder weights, predictions and training records are separate local inputs or outputs.

## Portable models

The [K562 package](https://huggingface.co/Raynh945/LitePert/resolve/main/litepert-k562.zip) contains ten fitted neural heads, five target partitions, regression outputs and an example on a mean control profile. See the [installation guide](../../README.md#models-and-processed-data). The native training pipeline below additionally uses upstream sources and intermediate outputs.

## Quick checks

Python 3.11 or 3.12 with NumPy and SciPy is sufficient for the offline scorer. The small CPU model check also uses PyTorch, h5py and scikit-learn. Use a virtual environment and select a PyTorch build compatible with your hardware.

```sh
python -m pip install numpy scipy
python -B smoke.py
python -B score.py --help

python -m pip install -r ../core/requirements.txt scikit-learn
python -B smoke_fit.py
```

The first check compiles the scripts and tests retrieval ties, the paired bootstrap and fold timing. The second fits the four crossed feature sets on small numerical fixtures with masked evaluation outcomes. Neither check reads study data. The fixtures serve only as unit tests.

For a full run, install the requirements of the core experiments and add PyArrow and Transformers. The annotation encoder loads exclusively from a local directory. Neural training and timing require a CUDA build of PyTorch with AMP support. Use one dedicated GPU for timing. The scripts synchronize CUDA operations without querying other processes or device identifiers.

**Load only trusted model weights.** Use a patched PyTorch 2.x release at least as recent as 2.6.0, verify the source of each checkpoint and check its expected digest.

## Inputs and configuration

- `LITEPERT_ROOT` defaults to `../core/inputs`. Use the same directory for the core and extension runs.
- `LITEPERT_CORE_OUT` selects the matching core run directory and defaults to `../core`. Use the same absolute path as in the core commands. Changing it leaves `../core/code` and the default input location unchanged.
- `LITEPERT_EXTENSION_OUT` defaults to `./runs` and holds `work/`, `pred/`, `evidence/` and `tables/`. Use a fresh output directory when changing data or code. Keep generated files outside the public repository.
- `LITEPERT_DEVICE` follows the core runtime for regression. Use `cuda` for the neural and timed experiments. Leave Python assertions enabled. Run without the `-O` option.
- Prepare the core assets first. Paths in this item are relative to `LITEPERT_CORE_OUT`. The matched-target fit reads `tables/feature_assets.json` and `pred/similarity.npz`. The main-split annotation analysis and the crossed protocol also read `tables/mv_freeze.json`. The 18-split fit uses the original training profiles, split metadata and model outputs from the core run.

Supply the following files under `LITEPERT_ROOT` using your own authorized copies. The scripts expect the original filtered releases and matching registries. The packaged code cannot reconstruct these assets from the aggregate figures.

| Path | Required contents |
| --- | --- |
| `data/raw/replogle_k562_essential/perturbations.zip` | GEARS K562 archive, Harvard Dataverse file 7458695. The script checks the SHA-256 digest and reads its single processed H5AD member. |
| `data/raw/replogle_rpe1_essential/perturb_processed.h5ad` | RPE1 expression matrix in CSR format with `obs/condition` and `var/gene_name`. |
| `data/processed/replogle_rpe1_essential/seed1/metadata.json` | Retained conditions and GO filtering metadata matching the 1,534-target RPE1 registry. |
| `data/functional_prior_v1/target_bank.npz` | The canonical target symbols and normalized 1,536-dimensional GenePT vectors used in the core run. |
| `data/mechanism_v1/assets/` | The three `gene_ontology_{C,F,P}.csv` files, `NCBI_summary_of_genes.json`, `NCBI_UniProt_summary_of_genes.json` and the frozen MiniLM tokenizer and model in `encoder/`. The five file digests are listed in `knowledge_test.py`. |
| `checkpoints/scouter_genept_original_ada.parquet` | GenePT table with `gene_id` and vector columns named `0` through `1535`. |
| `checkpoints/scgpt/` | Neural branch only. Supply `args.json`, `best_model.pt`, `vocab.json` and, when needed, the original `gene_aliases.json` mapping. Exact symbol alignment matters. |

## Study sequence

### Matched targets

The preparation step chooses 1,000 output genes using controls, builds five outer folds over 843 shared targets and saves the split indices. Every target enters the test set once. The transfer study compares a model without the other cell line, a matched reference and a shuffled reference. Each experiment uses the full training fold and nested 30% and 10% subsets.

```sh
python external_prepare.py
python external_design.py
python external_model.py freeze
python external_model.py fit
python score.py transfer
```

### Explicit annotations and matched references

The K562-only analysis tests the 249 remaining targets and refits with 99 joint annotation permutations. The crossed analysis compares neither optional feature, annotations, measured reference and both. Every arm retains GenePT. Reverse transfer uses RPE1 as the outcome and also evaluates 691 RPE1-only targets. The two directions share targets and must be interpreted separately.

```sh
python knowledge_test.py freeze
python knowledge_test.py build
python knowledge_test.py fit
python score.py kb

python core_kb.py freeze
python twofactor.py freeze
python twofactor.py fit
python score.py factor
python score.py factor --budget 30

python reverse.py freeze
python reverse.py fit
python score.py reverse
python score.py unmatched
```

To refit the three annotation arms on all 18 main splits, run `python core_kb.py fit` after `core_kb.py freeze`. This optional stage writes predictions to `evidence/core`. The CPU scorer below covers the cross-cell and timing experiments.

### K562 neural and joint inference benchmark

After the matched-target steps and `knowledge_test.py freeze`, fit the original network and the variant with a mixed functional prior. Keep all five checkpoint pairs for timing.

```sh
python external_neural.py
python prior_neural.py freeze
python prior_neural.py build
python prior_neural.py fit
python joint.py freeze
python joint.py run
python score.py joint
```

The eight configurations are the original network with 300 controls, the revised network with 300 or 8 controls, regression alone, and four blends crossing the two networks with the two pool sizes. Each blend uses 10% neural and 90% regression predictions. The first eight controls are taken from the same ordered pool of 300. This benchmark excludes the RPE1 expression reference.

Each of five folds has three randomized timing blocks after warm-up. Total seconds sum the five within-fold medians. Regression fitting, inference and output transfer are timed. Training, checkpoint loading and input preparation are excluded. Timings depend on the machine and other workloads.

## Recompute reported metrics

`score.py` reads local arrays and prints aggregate JSON. Pass `--root` to point to an existing run with its `evidence/` and `tables/` directories. The `factor`, `reverse` and `transfer` commands accept `--budget all`, `--budget 30` and `--budget 10`. The default is the full training budget.

- MSE averages squared expression errors across genes, then across targets. Relative reduction is `100 * (1 - MSE(first) / MSE(second))`.
- Delta Pearson uses control-subtracted expression. PDS uses the correct target's zero-based L1 midrank within the fixed evaluation pool, scaled by its size.
- The scorer uses 10,000 paired target bootstrap draws by default and reports percentile intervals conditional on the existing models and folds. The two primary comparisons in each crossed or reverse study also receive 97.5% intervals. Matched analyses use seed 121226. The unmatched seeds are `[20261213, 0, 1]` for K562 and `[20261214, 1]` for RPE1.
- The K562 permutation check counts shuffled MSEs at or below the observed value and applies the plus-one correction.

The CPU scoring code is adapted from the original project analysis scripts. It covers the full output panel and the contrasts used for these experiments. It does not repeat training or reconstruct the archive's platform-specific audit records.
