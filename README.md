# EEG Machine: Seizure Prediction

[![CI](https://github.com/arukavina/eeg-machine/actions/workflows/ci.yml/badge.svg)](https://github.com/arukavina/eeg-machine/actions/workflows/ci.yml)

A research project for the Universidad de Buenos Aires, by Andrei Rukavina.

EEG Machine is a starting point for researchers who want to get into signal processing in Python. It is a complete,
working example that goes from raw recordings to features, trained models and scored predictions, and you can adapt it
to your own data.

The example is a feature-extraction and classification pipeline for intracranial EEG. It was built for the
[American Epilepsy Society Seizure Prediction Challenge](http://www.kaggle.com/c/seizure-prediction) on Kaggle.

For each subject (`Dog_1` … `Dog_5`, `Patient_1`, `Patient_2`), a separate classifier labels 10-minute EEG segments as
**interictal** (between seizures) or **preictal** (shortly before a seizure). It then scores the unlabeled **test**
segments to produce a submission file.

## Credits

The code builds on:

- [sics-lm/kaggle-seizure-prediction](https://github.com/sics-lm/kaggle-seizure-prediction), the submission by the
  Learning Machines group at the Swedish Institute of Computer Science (SICS) for this challenge. The project started from
  this code, and parts of it remain under its [MIT license](LICENSES/sics-kaggle-seizure-prediction.txt).
- [MichaelHills/seizure-detection](https://github.com/MichaelHills/seizure-detection), from the earlier seizure
  detection challenge. The FFT and correlation feature transforms come from here.

## Status

- The project runs on **Python 3.14** with current releases of its dependencies. Dependabot watches them for security alerts.
- Every step from the recordings to a submission is covered by the test suite, which runs on synthetic data.
- Every experiment that trains models can be run from a config file, and compared with an earlier run. See
  [docs/replication.md](docs/replication.md).

## Setup

The project uses [uv](https://docs.astral.sh/uv/) with Python 3.14:

```bash
brew install uv        # or see the uv docs for other installers
uv sync                # creates .venv and installs the locked dependencies
```

`uv sync` also installs four commands: `eeg-features`, `eeg-model`, `eeg-stats` and `eeg-submissions`. Run them
with `uv run <command>`.

## Project layout

```
configs/
  feature_settings.example.json   settings to copy for your own feature extraction
  features/               settings for the features of the experiments
  experiments/            a config file for each experiment that trains models
docs/                     how the pipeline works, and how to check the experiments
src/eeg_machine/
  cli/                    command-line entry points
  datasets/               loads the .mat segments and the feature files
  features/               the feature types, and the channel statistics
  classification/         models, validation, scoring, experiments, submissions
  util/                   file and settings helpers
tests/                    pytest suite (runs on synthetic segments)
pyproject.toml / uv.lock  dependencies and package metadata
```

## Data

Get the competition data from Kaggle and put it in `data/`. Each subject has a folder of MATLAB files:

```
Dog_1/
  Dog_1_interictal_segment_0001.mat
  ...
  Dog_1_preictal_segment_0001.mat
  ...
  Dog_1_test_segment_0001.mat
  ...
Dog_2/
...
```

Each `.mat` file holds one struct with the fields `data` (channels × samples), `data_length_sec`,
`sampling_frequency`, `channels` and, for training segments, `sequence`.

## Configuration

Feature extraction is controlled by a JSON settings file. Copy the example and edit it:

```bash
cp configs/feature_settings.example.json configs/feature_settings.json
```

The files in `configs/features/` have the settings that the experiments need. [docs/pipeline.md](docs/pipeline.md) lists what
each one extracts.

| Key | Meaning |
| --- | --- |
| `TRAIN_DATA_PATH` | Subject folders holding the `.mat` segments, the training and the test ones |
| `FEATURE_PATH` | Where the feature CSV files are written, in one folder per feature type |
| `FEATURE_TYPE` | One of the feature types below, a list of them, or `combined` for `fft`, `xcorr` and `wavelets` |
| `FEATURE_SETTINGS.WINDOW_SIZE` | Window length in seconds |
| `FEATURE_SETTINGS.FRAME_LENGTH` | Windows per row of the feature files. `eeg-model` expects 12 windows of 5 s, 3 of 20 s or 1 of 60 s |
| `FEATURE_SETTINGS.NORMALIZE_SIGNAL` | `true` standardizes each segment with the subject statistics from `eeg-stats`. `"segment"` uses the segment's own median and deviation, which suits subjects with some very loud recordings (`Patient_1` and `Patient_2`). `false` leaves the signal as it is |
| `FEATURE_SETTINGS.SUBTRACT_CHANNEL_AVERAGE` | `true` subtracts the average of all channels from each channel. In the Kaggle data the dogs' recordings already have it, the patients' don't. Default `false`. When normalizing, `STATS_FILES` must come from `eeg-stats --subtract-channel-average` |
| `FEATURE_SETTINGS.RESAMPLE_FREQUENCY` | A new sampling frequency in Hz, or `null` to keep the original. The experiments use 400 for the `wavelets` of the patients, who were recorded at 5000 Hz |
| `FEATURE_SETTINGS.SINGLE_PRECISION` | `true` rounds the features to 32 bits, which halves the size of the files. Doesn't apply to `xcorr` and `wavelets`. Default `false` |
| `MATLAB_SEGMENT_FORMAT` | Leave it at `true`. `false` loads the segments into a pandas DataFrame, which can't be normalized |
| `STATS_FILES` | Glob for the statistics CSVs produced by `eeg-stats` (needed when normalizing) |
| `SAMPLE_SIZE` | Use only this many segments, or `null` for all. Every feature type gets the same ones |
| `WORKERS` | Number of parallel extraction processes |
| `ONLY_MISSING_FILES` | Skip segments whose feature file already exists, which lets an interrupted run resume |
| `LOG_PATH`, `LOG_LEVEL` | Logging output |

The feature types:

| Feature type | What it describes |
| --- | --- |
| `fft` | The spectrum of each channel from 1 to 48 Hz, and how the channels and their spectra correlate |
| `bands` | The relative power of the EEG bands up to 180 Hz, and the shape of the spectrum and the signal. Never normalized |
| `xcorr` | The largest correlation of each pair of channels, when one is shifted in time |
| `wavelets` | How steady the phase difference between two channels is, in each EEG band |
| `minute`, `whole_clip`, `signal_descriptors`, `slow_loud_fast`, `log_power`, `memory`, `spikes`, `lags`, `coupling` | Features of whole minutes or clips that some experiments use. They are never normalized. The modules in `features/` describe them |

Keys whose name contains `PATH` are resolved relative to the settings file's own directory. In the example the data
is expected in `data/` at the repository root. `STATS_FILES` is resolved from the current directory.

If the windows of `fft` or `bands` aren't 5 seconds long, their length is part of the folder name, as in `fft_20s`.

## Output

`data/` is only read. Everything the pipeline writes goes to `output/`, with one folder per kind of file:

```
output/
  statistics/                     channel statistics from eeg-stats
  features/fft/Dog_1/ ...         feature CSVs, one per segment, and recordings.csv
  replication/E47/ ...            results of each experiment
  replication/features/           features that only some experiments use
  replication/parts/, cache/      scores of trained parts and loaded features, to continue or repeat a run faster
  submissions/                    submissions saved with --record, the reference for --check
  logs/
```

## Pipeline

**[docs/pipeline.md](docs/pipeline.md)** has diagrams of how the pipeline and the code fit together, and the steps for a
full run from the Kaggle data to a submission. The sections below describe each command.

### 1. Segment statistics (needed only when `NORMALIZE_SIGNAL` is `true`)

```bash
uv run eeg-stats data/Dog_1
```

This writes `output/statistics/Dog_1_segments_statistics.csv`. With `--subtract-channel-average`, write to another folder with
`--csv-directory`.

### 2. Feature extraction

Extract the feature types configured in `FEATURE_TYPE`:

```bash
uv run eeg-features configs/feature_settings.json
```

You can also run one extractor directly. Run each with `--help` to see its options:

```bash
uv run python -m eeg_machine.features.fft --help
uv run python -m eeg_machine.features.wavelets --help
uv run python -m eeg_machine.features.cross_correlate --help
```

Feature extraction takes a long time, so raise `WORKERS` to run more segments in parallel.

### 3. Training and scoring

```bash
uv run eeg-model configs/experiments/E47.json
```

The config file says which features and models to use, how to validate them, and which variants to compare. The results go to
`output/replication/E47/`. The files in `configs/experiments/` are the best examples to start a new one from.

| Key | Meaning |
| --- | --- |
| `features` | The folders below `output/features` or `output/replication/features`, in the order the columns should have |
| `model` | The `type` of the model and its settings. `classification/models.py` has all types |
| `relative_spectrum`, `fill_missing`, `standardize_by`, ... | How the data is prepared. `classification/scoring.py` lists all of these settings and their defaults |
| `validation` | The kinds of splits, the share of the preictal recordings used for training, and the number of seeds. `classification/validation.py` describes the splits. With `"class_shares": "unknown"` the variants are also compared on test sets with random class shares, which is needed to compare scales |
| `variants` | Changes of the settings to compare with the base, by name |
| `grid` | Lists of values for the settings of the model. Each combination becomes a variant |
| `members` | Other configs whose scores are averaged, instead of a model |
| `submission` | How the scores of the test clips are put on one scale, and the name of the file that `--record` saves in `output/submissions/`. `classification/submissions.py` has the scales, and `classification/spread.py` describes `slope` and `offset`. `rank_with` orders the clips of a subject also by the scores of another config |
| `expected` | The AUCs of an earlier run, written by `--record`. The reference for `--check` |

`features`, `model` and the settings of the data can be different for each subject, or for the dogs and the patients:
`{"Dog": ..., "Patient_1": ...}`.

| Option | What it does |
| --- | --- |
| `--record` | Saves the results as the reference for later runs |
| `--check` | Compares the results with the reference |
| `--processes` | The number of worker processes, 4 by default |
| `--subjects` | Only uses these subjects, for example `Dog_1,Dog_2`. Can't be combined with `--check` or `--record` |
| `--fresh` | Reads all features and trains everything again |

Segments cut from the same recording are much alike, so validation keeps them on the same side of every split. `eeg-features`
writes the recording of each training segment to `recordings.csv`, next to the features. Only the kind of split `segment`
ignores this, to show how much too good the results look then.

### 4. Merging score files

```bash
uv run eeg-submissions dogs.csv patients.csv -o merged.csv
```

If a segment is in several files, the last one in alphabetical order counts. With `--average`, it gets the average of the
log-odds, and the mean score of each subject stays the same. `--normalize` puts the scores of all subjects on one scale, by
their mean and SD.

## Development

```bash
uv run ruff check      # lint
uv run pytest          # tests; they build synthetic .mat segments, so no Kaggle data is needed
```

The engine makes no plots. If you write scripts that do, `uv sync --group figures` adds matplotlib.

GitHub Actions runs both on every push to `master` and on pull requests.

## Security notes

- Settings and configs are JSON, and are never evaluated as code.
- The engine doesn't load any pickles. Files in `output/replication/cache` are numpy arrays.

## License

Mozilla Public License 2.0. See [LICENSE](LICENSE).

Parts of the code come from the SICS submission, copyright (c) 2014 SICS Swedish ICT AB, under the MIT license. See
[LICENSES/sics-kaggle-seizure-prediction.txt](LICENSES/sics-kaggle-seizure-prediction.txt).
