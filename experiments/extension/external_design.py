"""Time-stamp experimental design before fitting or test scoring."""

import json
from layout import TMP, HERE


from external_prepare import digest, T, utc


def main():
    src = json.loads((T / "external_source.json").read_bytes())
    assert src["sha256"]["data"] == digest(TMP / "dataset.npz")
    design = {
        "created": utc(),
        "source_hash": digest(T / "external_source.json"),
        "neural_code": digest(HERE / "external_neural.py"),
        "scope": "Filtered K562 release. 843 RPE1/K562 shared targets, 1,092 available, no outcome threshold. Same authors/study family, distinct cell context. No claim of independence of functional annotations or matching source perturbations.",
        "panel": src["selected_panel"],
        "split": src["splits"],
        "seed": 121226,
        "main": "Fixed LitePert-MV single-target formula 10% newly trained FunctionalPriorScJev, 45% context stack, 45% rank vs the new neural model. Both see only K562 training perturbations, controls and frozen annotation/text features. Network selected by validation delta Pearson.",
        "transfer": "Add RPE1 measured perturbation signatures as extra OOF kernel views and aligned-gene residual features to the training-only stack. Match by target symbol. Include a fixed shuffled-source placebo. No K562 validation or test outcomes used to fit any regression or rank readout.",
        "transfer_primary": "Equal blend of augmented stack and rank vs same blend without RPE1 priors in matched K562 training conditions. Compare all full, 30%, 10% nested budgets at fixed test folds. Validation rows excluded in every budget. Also compare shuffled-source blend.",
        "secondary": [
            "full neural + transfer blend vs original MV",
            "mean",
            "genept",
            "context",
            "rank",
            "uncalibrated source delta on overlapping genes, zero elsewhere",
            "raw no-change control",
        ],
        "metrics": "Primary condition-balanced MSE with target bootstrap across the 843 disjoint predictions. Secondary delta Pearson and within-fold L1 PDS. Include test-panel sensitivity excluding all test targets. No subset selection by performance.",
        "provenance": "Local log freeze after metadata, split and panel preparation, before training. Parameterization for transfer views to be hashed before learning and evaluation. Report outcomes for all listed models.",
    }
    with (T / "external_plan.json").open("x") as f:
        json.dump(design, f, indent=2)
    print("LOCKED", digest(T / "external_plan.json"))


if __name__ == "__main__":
    from layout import prepare_outputs

    prepare_outputs()
    main()
