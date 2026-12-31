# Running and checking the experiments

Every experiment that trains models has a config file in `configs/experiments/`. It holds the features, the model, the
validation, the variants to compare and the results that were recorded when the experiment was first run.

```bash
uv run eeg-model configs/experiments/E47.json --check
```

This trains the models, writes the results to `output/replication/E47/` and compares them with the recorded ones. It needs
the features of all seven subjects. [pipeline.md](pipeline.md#settings-of-the-experiments) lists the settings to extract them.

| File | Content |
| --- | --- |
| `report.txt` | The AUC of each variant over all subjects and per subject, and the gains |
| `gains.csv` | For each comparison: the gain in AUC, the lowest gain without one of the subjects, the share of bootstrap samples with a gain, and the splits won |
| `scores.csv` | The score of each held-out clip |
| `submission.csv` | The scores of the test clips, if the experiment made a submission |

The first three are only written if the config has a validation.

## What the check means

- An **AUC** passes if it's within .001 of the recorded one.
- A **submission** passes if, for each subject, the Spearman correlation with the uploaded file is at least .999.
- The exit code is 1 if anything misses.

The uploaded files aren't in the repository, they have to be in `output/submissions/`. Without its file, a config with a
submission prints the comparison of the AUCs and then stops with a `FileNotFoundError`. 49 of the 81 configs have no submission
and can be checked completely without these files. `E44` is a good first one, because it needs the same features as `E47`.

## Runs can be stopped

Every trained part (one subject, one split, one set of settings) is saved in `output/replication/parts/`. A new run continues
where the last one stopped, and experiments share the parts they have in common. A part is only used again if the
settings, the feature files and the code that decides the scores are all the same. `--fresh` trains everything again.

All experiments together take about 8 hours on a laptop with 12 cores and 36 GB of memory, and most of them less than ten
minutes each. If the memory runs out, use a smaller number for `--processes`.

## Result of the replication

The original experiments were done with separate scripts. In December 2026, all of them were run again from their configs:
**50 of 79 pass every check, 29 miss at least one.** Of 2,096 checks, 1,888 pass.

Two more configs aren't part of this count, because they were added during the replication: `E5_xgboost_all_windows` and
`E40_logistic_converged`. The recorded values of the second one are from its own first run.

For 203 of the 208 misses the reason was confirmed: with the calculation of the original script, the recorded value comes back.
The most common reasons are:

- The original scripts standardized the features in single precision, the engine uses double precision. The models that stop
  before they converge are sensitive to the last digit.
- Some files have arbitrary numbers where a channel was clipped for a whole window. The engine removes them, the first
  scripts didn't.
- A few experiments used other formulas for ranks or medians, or another order of the columns.

The original scripts didn't all calculate in the same way, so no single version of the engine can match all of them. The
differences are small. The best variant is the same in 184 of 190 comparisons. The only conclusion that changes is the
strength of the regularization of the logistic regression in E40, which was nearly a tie.

After the replication the code was simplified, and all 81 configs were run once more. Every check gave the same value as before.
