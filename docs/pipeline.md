# How EEG Machine works

The pipeline is a chain of commands. Each one reads files from disk and writes files for the next one, so you can stop
after any step and continue later.

## Commands and files

Boxes are commands, cylinders are files. Paths are the defaults from
[`feature_settings.example.json`](../configs/feature_settings.example.json).

```mermaid
flowchart TD
    mat[("Kaggle segments<br>data/Dog_1/*.mat, ...")]
    settings[("Settings<br>configs/feature_settings.json")]
    stats[("Channel statistics<br>output/statistics/*.csv")]
    features[("Features, one CSV per segment<br>output/features/hills, bands, minute, xcorr, wavelets")]
    models[("Per subject: cache, model and scores<br>output/cache, models, scores")]
    submission[("Submission<br>output/submissions/*.csv")]
    merged[("Merged submission")]

    eegstats["1. eeg-stats"]
    eegfeatures["2. eeg-features"]
    eegmodel["3. eeg-model"]
    eegsubmissions["4. eeg-submissions<br>(optional)"]

    mat --> eegstats --> stats
    mat --> eegfeatures
    stats --> eegfeatures
    settings --> eegfeatures
    eegfeatures --> features --> eegmodel
    eegmodel --> models
    eegmodel --> submission
    submission --> eegsubmissions --> merged
```

## Where the code starts

The commands are defined under `[project.scripts]` in [`pyproject.toml`](../pyproject.toml). Each one calls a `main()`
function. All paths below are inside `src/eeg_machine/`.

```mermaid
flowchart LR
    subgraph Commands
        eegstats["eeg-stats"]
        eegfeatures["eeg-features"]
        eegmodel["eeg-model"]
        eegsubmissions["eeg-submissions"]
    end
    subgraph Entry["Entry points"]
        clistats["cli/statistics.py"]
        clifeatures["cli/features.py"]
        climodel["cli/model.py"]
    end
    subgraph Work["Where the work happens"]
        bss["features/<br>basic_segment_statistics.py"]
        extractors["features/<br>hills.py, bands.py, minute.py, cross_correlate.py, wavelets.py"]
        engine["features/feature_extractor.py<br>runs the extractor on each segment"]
        segment["datasets/segment.py<br>loads and normalizes .mat files"]
        pipeline["classification/<br>classification_pipeline.py"]
        dataset["datasets/dataset.py<br>loads features, splits by recording"]
        modeling["classification/seizure_modeling.py<br>grid search, training, scoring"]
        submissions["classification/submissions.py<br>merges scores"]
    end

    eegstats --> clistats --> bss --> segment
    eegfeatures --> clifeatures --> extractors --> engine --> segment
    eegmodel --> climodel --> pipeline
    pipeline --> dataset
    pipeline --> modeling
    pipeline --> submissions
    eegsubmissions --> submissions
```

Each extractor can also be run directly, without a settings file. Add `--help` to see the options:

```bash
uv run python -m eeg_machine.features.hills
uv run python -m eeg_machine.features.cross_correlate
uv run python -m eeg_machine.features.wavelets
```

## What eeg-model does for each subject

Every subject gets its own model.

```mermaid
flowchart TD
    load["Load the feature CSVs<br>(cached after the first run)"]
    prepare["Downsample the interictal class<br>optional: average the windows, relative spectrum, standardize, PCA"]
    split["Hold out about 20% of the training recordings"]
    search["Grid search with cross-validation<br>a recording is never split between folds"]
    report["Write a report on the held-out segments to the log"]
    refit["Train the best model again on all training segments"]
    score["Score the test segments<br>average of the scores of their frames"]
    write["Write one submission for all subjects"]

    load --> prepare --> split --> search --> report --> refit --> score --> write
```

## Full run: from the Kaggle data to a submission

Run everything from the root of the repository.

**0. Prepare.** Put the seven subject folders in `data/` (`data/Dog_1` … `data/Dog_5`, `data/Patient_1`,
`data/Patient_2`), then create your settings:

```bash
uv sync
cp configs/feature_settings.example.json configs/feature_settings.json
```

In the settings, set `WORKERS` to the number of segments to process at once. To try the pipeline first, set
`SAMPLE_SIZE` to a number of segments, or list only one subject in `TRAIN_DATA_PATH`. Keep `FRAME_LENGTH` at 12:
`eeg-model` expects 12 windows per feature vector.

**1. Calculate the statistics** used to normalize the signals:

```bash
for subject in data/Dog_* data/Patient_*; do uv run eeg-stats "$subject"; done
```

**2. Extract the features.** This is the slow step. If it's interrupted, run it again and it continues where it stopped:

```bash
uv run eeg-features configs/feature_settings.json
```

**3. Train and score:**

```bash
uv run eeg-model output/features/{hills,xcorr,wavelets} -t combined --submission-file output/submissions/all.csv
```

The log in `output/logs/` has a report for each subject, with the results on held-out segments.
`output/submissions/all.csv` is the file to upload to Kaggle. It has one row per test segment, with the columns `clip` and
`preictal`.

**4. Merge submissions (optional).** This is only needed if you trained subjects in separate runs:

```bash
uv run eeg-submissions output/submissions/{dogs,patients}.csv -o output/submissions/merged.csv
```

### Running it again

Finished work is reused, so tell the commands when something changed:

| What changed | What to do |
| --- | --- |
| The method, for example `--method svm` | Nothing, each method has its own model |
| Other `eeg-model` options | Add `--rebuild-model` |
| The features or the extraction settings | Set `ONLY_MISSING_FILES` to `false`, run `eeg-features`, then run `eeg-model` with `--rebuild-data --rebuild-model` |
