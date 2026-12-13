# Reading the result tables

The UTF-8 CSV files contain aggregate measurements. Empty cells mark metrics that do not apply or could not be computed. Read files with `encoding="utf-8-sig"` in Python to support either form of the UTF-8 header.

## From figures to tables

| Question | Inputs | How to read them |
| --- | --- | --- |
| Figure 2. Does the model improve over both baselines? | `mv_independent_metrics.csv`, `mv_independent_summary.csv` | Split metrics for 13 variants over 18 splits. Select `metric=mse_reduction_pct` for relative gains and `dataset=all` for the overall estimate. |
| Figure 3. Does an annotation add information beyond a measured reference? | `reverse_summary.csv`, `reverse_contrasts.csv` | Select `task=matched`, `panel=full` and `budget=all`. Compare `annotation` with `none` and `both` with `reference`. The dataset names the prediction target. |
| Figure 4. How much inference time can be saved? | `joint_folds.csv`, `joint_summary.csv`, `joint_contrasts.csv` | Each of eight methods uses the same five test groups. Weight MSE by group size. Sum the median times in milliseconds, then divide by 1,000. |
| Figure 5. How did the language models score? | `arena.csv` | One row per model and task. The two raw sums cover `n` questions each. The official task size is `full`. Model keys `ds` and `gpt` map to `deepseek-v4-pro` and `gpt-6.2-sol`. |

## Supporting analyses

- `mv_summary` and `mv_ablation` describe the model variants and removal of individual feature sources. The main plots use the independent evaluation tables.
- `cold_*` compares regressors on withheld targets at full and half training budgets. `pair_*` describes ten repeated partitions of the same 128 double perturbations. Within each repetition every combination occurs once in the test sets.
- `core_kb_*`, `kb_*`, `external_summary` and `factor_*` cover annotation controls, permutation checks and cross-cell-line experiments. `prior_*` evaluates a changed neural prior.
- `standard_time_summary`, `pool_summary` and `speed_summary` describe supporting timing and control sampling experiments. The publication's joint comparison uses only `joint_*`.
- `compact_summary` compares response formats. `judge_repeat` measures agreement across repeated ratings on the same answers. `strict_pp_*` describes per-question and per-condition scoring in the perturbation prediction task.

## Measures

MSE is the mean squared error of condition-level expression profiles. Relative reduction is `100 × (1 − first / second)` for two MSE values. Positive reductions favor the first method. Differences in correlation, discrimination and accuracy use the absolute difference unless indicated otherwise. Delta Pearson correlates changes from control across genes. PDS ranks the true response by distance to the prediction among responses in a fixed test pool. Higher correlation and PDS are better.

A `fold` identifies one test group in a rotation. A `seed` identifies a split or a draw sequence, as defined by the corresponding experiment. Repeated partitions of the same targets or combinations reuse those identities. The interval columns record paired resampling estimates from the original analysis. See the [core](../experiments/core/) and [extension](../experiments/extension/) notes for their sampling units and data requirements.
