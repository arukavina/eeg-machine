# Running and checking the experiments

Every experiment that trains models has a config file in `configs/experiments/`. It holds the features, the model, the
validation, the variants to compare and the results of an earlier run.

```bash
uv run eeg-model configs/experiments/E47.json --check
```

This trains the models, writes the results to `output/replication/E47/` and compares them with the earlier run. It needs the
features of all seven subjects. [pipeline.md](pipeline.md#settings-of-the-experiments) lists the settings to extract them.

| File | Content |
| --- | --- |
| `report.txt` | The AUC of each variant over all subjects and per subject, and the gains |
| `gains.csv` | For each comparison: the gain in AUC, the lowest gain without one of the subjects, the share of bootstrap samples with a gain, and the splits won |
| `gains_unknown_shares.csv` | The same on test sets with random class shares, if the config has `"class_shares": "unknown"` |
| `scores.csv` | The score of each held-out clip |
| `submission.csv` | The scores of the test clips, if the experiment made a submission |

All but `submission.csv` are only written if the config has a validation.

## Record first, then check

The first run of an experiment has nothing to compare with. `--record` saves its results as the reference:

```bash
uv run eeg-model configs/experiments/E47.json --record
```

- The AUCs go into `expected`, at the end of the config file.
- The submission goes to `output/submissions/`, under the name in the config, like
  `submission_18.csv`.

From then on, `--check` compares every run with that reference:

- An **AUC** passes if it's within .001 of the reference.
- A **submission** passes if, for each subject, the Spearman correlation with the reference is at least .999.
- The exit code is 1 if anything misses, or if there is no reference at all.

All values in `configs/experiments/` come from runs of the engine. `output/` isn't in the repository, so in a new copy only
the AUCs can be checked, until you record your own submissions. Recording again replaces the reference. Do that only if a
change of the results is intended.

## Runs can be stopped

Every trained part (one subject, one split, one set of settings) is saved in `output/replication/parts/`. A new run continues
where the last one stopped, and experiments share the parts they have in common. A part is only used again if the settings,
the feature files and the code that decides the scores are all the same. `--fresh` trains everything again.

All experiments together take about 9 hours on a laptop with 12 cores and 36 GB of memory, and most of them less than ten
minutes each. If the memory runs out, use a smaller number for `--processes`.

## Do the results repeat?

There are 90 configs. In December 2026, 81 of them were trained completely twice, before and after the code was simplified.
All 2,106 results that were compared, AUCs and correlations, were the same to every printed digit.

These 81 and E61 to E64 were trained completely again on 2026-12-31, after the logistic regression, XGBoost and the elastic
net got `time_ratio`. The 280 files with their results were the same as before, byte for byte. The configs of E65, E67 and
E71 were made with this version of the code.

The experiments were first done with separate scripts, before the engine existed. Compared with those, 50 of 79 configs passed
every check, and 1,888 of 2,096 checks. The reasons for the rest were mostly differences in rounding, and in the formulas for
ranks and medians. The best variant was the same in 184 of 190 comparisons.
