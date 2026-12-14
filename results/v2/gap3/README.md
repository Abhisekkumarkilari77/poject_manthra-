# Gap 3 V2

Read [the validation report](gap3_validation_report.md) for the results and [the independent H3 protocol](statistical_tests/independent_h3.md) for the outstanding evidence. This directory contains the implementation as well as the new outputs to preserve the original project.

## Reproduce the checks

Run these commands in the project root using the same Python environment as the saved models.

    python -B -m unittest discover -s results/v2/gap3/tests -v
    python -B results/v2/gap3/implementation/validate.py

The validator compares the original project inventory against the saved snapshot, checks the manifests and recalculates the metrics. Later edits to protected source, tests, documentation, configurations, models or results will cause this strict verification to fail. Only load trusted local checkpoints.

## Replay the archived samples in a new directory

Choose an unused alphanumeric name and use it for all three commands.

    python -B results/v2/gap3/implementation/freeze.py Replay01
    python -B results/v2/gap3/implementation/evaluate.py Replay01
    python -B results/v2/gap3/implementation/report.py Replay01

The example writes to results/v2/gap3/reruns/Replay01 using exclusive creation. Source selection precedes target evaluation. The validator accepts the same run name. Repeating the archived evaluation does not create new experimental units.

## Inspect a flow decision

Open acceptance_masks/E1_s11.npz with NumPy using allow_pickle=False. Use target_row_index together with the dataset and cohort digest to identify each row. The arrays original_80 and group_80 contain source-cutoff decisions. The arrays qacs_80, confidence_80 and random_80 contain matched retrospective decisions. True means accept. The full rankings are available under order_qacs, order_confidence and order_random. Other runs and levels follow the same convention.

Within each diagnostics/*_target_group_counts.npz file, each method array contains TN, FP, FN and TP for every group. These counts and the group sizes allow accepted metrics to be reconstructed per group. The group IDs are unsigned integers. The source group CSVs use the corresponding 16-character hexadecimal representation.
