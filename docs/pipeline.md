# How EEG Machine works

The pipeline is a chain of commands. Each one reads files from disk and writes files for the next one, so you can stop
after any step and continue later.

## Commands and files

Boxes are commands, cylinders are files. The paths are those of the experiments.

```mermaid
flowchart TD
    mat[("Kaggle segments<br>data/Dog_1/*.mat, ...")]
    settings[("Settings<br>configs/features/dogs.json, ...")]
    stats[("Channel statistics<br>output/statistics/*.csv")]
    features[("Features, one CSV per segment, and recordings.csv<br>output/features/fft/Dog_1, ...<br>output/replication/features/fft_20s/Dog_1, ...")]
    config[("Experiment<br>configs/experiments/E47.json, ...")]
    results[("Results<br>output/replication/E47/")]
    merged[("Merged scores")]

    eegstats["1. eeg-stats"]
    eegfeatures["2. eeg-features"]
    eegmodel["3. eeg-model"]
    eegsubmissions["4. eeg-submissions<br>(optional)"]

    mat --> eegstats --> stats
    mat --> eegfeatures
    stats -->|"only to normalize with<br>the statistics of the subject"| eegfeatures
    settings --> eegfeatures
    eegfeatures --> features --> eegmodel
    config --> eegmodel
    eegmodel --> results
    results -->|submission.csv| eegsubmissions --> merged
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
        engine["features/feature_extractor.py<br>runs the extractor on each segment, writes the CSVs"]
        segment["datasets/segment.py<br>loads and normalizes .mat files"]
        experiment["classification/experiment.py<br>reads the config, runs the parts, writes the results"]
        scoring["classification/scoring.py<br>trains on one split and scores the held-out clips"]
        validation["classification/validation.py<br>chooses the held-out clips, compares the variants"]
        matrix["datasets/matrix.py<br>loads the features of a subject"]
        files["datasets/feature_files.py<br>reads the CSVs"]
        models["classification/models.py<br>the models"]
        submissions["classification/submissions.py<br>scales and merges scores"]
    end

    eegstats --> clistats --> bss --> segment
    eegfeatures --> clifeatures --> extractors --> engine --> segment
    eegmodel --> climodel --> experiment
    experiment --> scoring
    experiment --> validation
    experiment --> submissions
    scoring --> validation
    scoring --> matrix --> files
    scoring --> models
    validation --> matrix
    eegsubmissions --> submissions
```

The other modules are smaller:

| Module | What it has |
| --- | --- |
| `features/transforms.py` | The calculations of the `fft` features |
| `datasets/dataset.py` | Which recording each segment is from, and folds of whole recordings |
| `classification/network.py`, `bagged_ridge.py` | Two models that aren't in scikit-learn or XGBoost |
| `classification/spread.py` | Learns how far apart the scores of each subject should be. Only E45 uses it |
| `util/` | Paths, names of segments, and reading JSON files |

The extractors of `fft`, `xcorr` and `wavelets` can also be run directly, without a settings file. Add `--help` to see the
options:

```bash
uv run python -m eeg_machine.features.fft
uv run python -m eeg_machine.features.cross_correlate
uv run python -m eeg_machine.features.wavelets
```

## What eeg-features does

It does this for each segment, with several segments at the same time:

```mermaid
flowchart TD
    load["Load the .mat file"]
    average["Subtract the average of all channels<br>(SUBTRACT_CHANNEL_AVERAGE)"]
    normalize["For each channel: subtract the median, cut off extreme values, divide by the deviation<br>(NORMALIZE_SIGNAL)"]
    resample["Change the sampling frequency<br>(RESAMPLE_FREQUENCY)"]
    extract["Calculate the features of each window, minute or the whole clip"]
    write["Write one CSV"]

    load --> average --> normalize --> resample --> extract --> write
```

The three steps with a setting are optional. At the end it writes `recordings.csv` into the folder of each subject. It says which
recording each training segment is from, and `eeg-model` needs it to keep the segments of a recording together.

## What eeg-model does

Every subject gets its own model. A part is one subject, one split and one set of settings.

```mermaid
flowchart TD
    read["Read the config and list the parts of all variants"]
    load["Load the features of all subjects<br>(cached after the first run)"]
    skip["Skip the parts that were trained before"]
    split["Hold out clips, usually whole recordings"]
    train["Train the model on the other clips"]
    score["Score the held-out clips<br>usually the average of the scores of their frames"]
    test["For a submission: train on all clips and score the test clips"]
    members["If the config has members: average their scores"]
    scale["Put the scores of all subjects on one scale"]
    compare["Compare the variants by their AUC"]
    submission["Write submission.csv"]

    read --> load --> skip
    skip --> split --> train --> score --> members
    skip --> test --> members
    members --> scale
    scale --> compare
    scale --> submission
```

A config can ask for a validation, a submission or both. With `members`, like in E51, it has no model of its own. The scores of
the members are put on one scale first and then averaged.

## Full run: from the Kaggle data to a submission

Run everything from the root of the repository.

**0. Prepare.** Put the seven subject folders in `data/` (`data/Dog_1` … `data/Dog_5`, `data/Patient_1`, `data/Patient_2`) and
install the environment with `uv sync`.

The files in `configs/features/` have the settings of the experiments, see [below](#settings-of-the-experiments). For your own,
copy [`configs/feature_settings.example.json`](../configs/feature_settings.example.json). Set `WORKERS` to the number of
segments to process at once. To try the pipeline first, set `SAMPLE_SIZE` to a number of segments, or list only one subject in
`TRAIN_DATA_PATH`.

**1. Calculate the statistics** used to normalize the signals. The experiments use the patients with the channel average
subtracted, too:

```bash
for subject in data/Dog_* data/Patient_*; do uv run eeg-stats "$subject"; done
for subject in data/Patient_*; do
    uv run eeg-stats "$subject" --subtract-channel-average --csv-directory output/statistics/channel_average
done
```

**2. Extract the features.** This is the slow step, mostly because of the `wavelets` of the dogs. They took 7 hours with 10
processes, while `fft`, `xcorr` and the `wavelets` of the patients took between 7 and 50 minutes each. If it's interrupted, run it
again and it continues where it stopped. These four files are enough for E47 and 36 other configs:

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
has one row per test segment, with the columns `clip` and `preictal`. It's only written if the config has a `submission` with a
`file`. [replication.md](replication.md) describes the other files.

**4. Merge submissions (optional).** This is only needed if you scored subjects in separate runs:

```bash
uv run eeg-submissions dogs.csv patients.csv -o merged.csv
```

### Settings of the experiments

Together, these files in `configs/features/` extract everything that the configs in `configs/experiments/` use. The last column
counts the configs, out of 81, that need at least one feature set of the file.

| File | Feature types | Folder in `output/` | Used by |
| --- | --- | --- | --- |
| `dogs` | `fft`, `xcorr`, `wavelets`, `bands`, `minute` | `features/` | 77 |
| `patients_channel_average` | `fft`, `bands`, `minute`, without the average of all channels | `features/channel_average/` | 48 |
| `patients_subject_norm` | `fft`, `xcorr` | `features/subject_norm/` | 73 |
| `patients_subject_norm_wavelets` | `wavelets` | `features/subject_norm/` | 66 |
| `patients` | `bands`, and `fft` and `xcorr` with each segment normalized by itself | `features/` | 12 |
| `patients_wavelets` | `wavelets`, each segment normalized by itself | `features/` | 3: E7, E8, E10 |
| `dogs_20s`, `patients_20s` | `fft`, `bands` with windows of 20 s | `replication/features/` | 8: E38, and E40 without `E40_logistic_converged` |
| `dogs_60s`, `patients_60s` | `fft`, `bands` with windows of 60 s | `replication/features/` | 10: the same, and `E39_long_windows` with and without `_svm` |
| `dogs_other_sets` | `signal_descriptors`, `log_power`, `whole_clip`, `slow_loud_fast`, `memory`, `spikes`, `lags`, `coupling` | `replication/features/` | 29 |
| `patients_other_sets` | `signal_descriptors`, `log_power` | `replication/features/` | 12 |
| `patients_other_sets_channel_average` | `whole_clip`, `slow_loud_fast`, `memory`, `spikes`, `lags`, `coupling` | `replication/features/channel_average/` | 19 |

The features of the patients with windows of 20 and 60 s are in `replication/features/channel_average/`, too.

All configs whose splits include `testlike` need `fft`, `xcorr` and `wavelets`, for the patients those in `subject_norm`, even
if their models don't use them. These features decide which recordings look like the test clips.

### Running it again

Trained parts are reused only if the settings, the feature files and the code are the same, so a change never mixes old and new
results. The outdated parts stay in `output/replication/parts/`, though. If they take too much space, delete the files that are
older than the change, or the whole folder. That costs only the time to train again. If you change the extraction settings, set
`ONLY_MISSING_FILES` to `false`, or `eeg-features` keeps the old files.
