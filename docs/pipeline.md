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
    features[("Features, one CSV per segment<br>output/features/fft, bands, xcorr, ...")]
    config[("Experiment<br>configs/experiments/E47.json, ...")]
    results[("Results, with a submission<br>output/replication/E47/")]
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
    config --> eegmodel
    eegmodel --> results
    results --> eegsubmissions --> merged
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
        extractors["features/<br>fft.py, bands.py, cross_correlate.py, wavelets.py, ..."]
        engine["features/feature_extractor.py<br>runs the extractor on each segment"]
        segment["datasets/segment.py<br>loads and normalizes .mat files"]
        experiment["classification/experiment.py<br>reads the config, runs the parts, writes the results"]
        scoring["classification/scoring.py<br>trains on one split and scores the held-out clips"]
        validation["classification/validation.py<br>chooses the held-out clips, compares the variants"]
        matrix["datasets/matrix.py<br>loads the features of a subject"]
        models["classification/models.py<br>the models"]
        submissions["classification/submissions.py<br>scales and merges scores"]
    end

    eegstats --> clistats --> bss --> segment
    eegfeatures --> clifeatures --> extractors --> engine --> segment
    eegmodel --> climodel --> experiment
    experiment --> scoring
    experiment --> validation
    experiment --> submissions
    scoring --> matrix
    scoring --> models
    eegsubmissions --> submissions
```

The extractors of `fft`, `xcorr` and `wavelets` can also be run directly, without a settings file. Add `--help` to see the options:

```bash
uv run python -m eeg_machine.features.fft
uv run python -m eeg_machine.features.cross_correlate
uv run python -m eeg_machine.features.wavelets
```

## What eeg-model does

Every subject gets its own model. A part is one subject, one split and one set of settings.

```mermaid
flowchart TD
    read["Read the config and list the parts of all variants"]
    skip["Skip the parts that were trained before"]
    load["Load the features of the subject<br>(cached after the first run)"]
    split["Hold out whole recordings, for example the last ones"]
    train["Train the model on the other recordings"]
    score["Score the held-out clips<br>average of the scores of their frames"]
    scale["Put the scores of all subjects on one scale"]
    compare["Compare the variants by their AUC"]
    test["For a submission: train on all recordings and score the test clips"]

    read --> skip --> load --> split --> train --> score --> scale --> compare
    load --> test --> scale
```

## Full run: from the Kaggle data to a submission

Run everything from the root of the repository.

**0. Prepare.** Put the seven subject folders in `data/` (`data/Dog_1` … `data/Dog_5`, `data/Patient_1`, `data/Patient_2`) and
install the environment with `uv sync`.

The files in `configs/features/` have the settings of the experiments. For your own, copy
`configs/feature_settings.example.json`. Set `WORKERS` to the number of segments to process at once. To try the pipeline
first, set `SAMPLE_SIZE` to a number of segments, or list only one subject in `TRAIN_DATA_PATH`.

**1. Calculate the statistics** used to normalize the signals. The experiments use the patients with the channel average
subtracted, too:

```bash
for subject in data/Dog_* data/Patient_*; do uv run eeg-stats "$subject"; done
for subject in data/Patient_*; do
    uv run eeg-stats "$subject" --subtract-channel-average --csv-directory output/statistics/channel_average
done
```

**2. Extract the features.** This is the slow step. If it's interrupted, run it again and it continues where it stopped. These
four files are enough for E47:

```bash
for settings in dogs patients_channel_average patients_subject_norm patients_subject_norm_wavelets; do
    uv run eeg-features configs/features/$settings.json
done
```

**3. Train and score:**

```bash
uv run eeg-model configs/experiments/E47.json
```

`output/replication/E47/report.txt` compares the variants. `submission.csv` in the same folder is the file to upload to Kaggle. It
has one row per test segment, with the columns `clip` and `preictal`.

**4. Merge submissions (optional).** This is only needed if you scored subjects in separate runs:

```bash
uv run eeg-submissions dogs.csv patients.csv -o merged.csv
```

### Running it again

Trained parts are reused only if the settings, the feature files and the code are the same, so there is nothing to clear after a
change. If you change the extraction settings, set `ONLY_MISSING_FILES` to `false`, or `eeg-features` keeps the old files.
