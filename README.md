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

- The dependencies were updated to current releases on **Python 3.14**, which resolves the open security alerts.
- Segment loading, segment statistics, the hills, wavelet and cross-correlation feature extractors and
  `eeg-features` are covered by the test suite, which runs on synthetic data.
- The classification stage (`eeg-model`) runs end to end on current pandas and scikit-learn, also on the Kaggle recordings.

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
configs/                  example settings (copy and edit)
docs/                     pipeline diagrams and full-run guide
src/eeg_machine/
  cli/                    command-line entry points
  datasets/               .mat segment loading, feature-file loading, CV splits
  features/               hills (FFT + correlation), bands, minute, wavelets, cross-correlation, statistics
  classification/         model selection, training, scoring, submissions
  util/                   file/settings helpers
  visualization/          PCA plots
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


| Key | Meaning |
| --- | --- |
| `TRAIN_DATA_PATH`, `TEST_DATA_PATH` | Subject folders holding the `.mat` segments |
| `FEATURE_PATH` | Where the feature CSV files are written, in one folder per feature type |
| `FEATURE_TYPE` | `hills`, `wavelets`, `xcorr`, `combined` (these three) or `bands` (relative power of the EEG bands up to 180 Hz and the shape of the spectrum, without normalization) or `minute` (band features and how the channels relate over a whole minute, for `bagged-ridge`) |
| `FEATURE_SETTINGS.WINDOW_SIZE` | Window length in seconds |
| `FEATURE_SETTINGS.FRAME_LENGTH` | Windows per feature vector. Keep it at 12, which `eeg-model` expects |
| `FEATURE_SETTINGS.NORMALIZE_SIGNAL` | `true` standardizes each segment with the subject statistics from `eeg-stats`. `"segment"` uses the segment's own median and deviation, which suits subjects with some very loud recordings (`Patient_1` and `Patient_2`). `false` leaves the signal as it is |
| `FEATURE_SETTINGS.SUBTRACT_CHANNEL_AVERAGE` | `true` subtracts the average of all channels from each channel. In the Kaggle data the dogs' recordings already have it, the patients' don't. Default `false`. When normalizing, `STATS_FILES` must come from `eeg-stats --subtract-channel-average` |
| `STATS_FILES` | Glob for the statistics CSVs produced by `eeg-stats` (needed when normalizing) |
| `SAMPLE_SIZE` | Use only this many segments, or `null` for all. Every feature type gets the same ones |
| `WORKERS` | Number of parallel extraction processes |
| `ONLY_MISSING_FILES` | Skip segments whose feature file already exists, which lets an interrupted run resume |
| `LOG_PATH`, `LOG_LEVEL` | Logging output |

Keys whose name contains `PATH` are resolved relative to the settings file's own directory. In the example the data
is expected in `data/` at the repository root. `STATS_FILES` is resolved from the current directory.

## Output

`data/` is only read. Everything the pipeline writes goes to `output/`, with one folder per kind of file:

```
output/
  statistics/                     channel statistics from eeg-stats
  features/hills/Dog_1/ ...       feature CSVs, one per segment
  cache/hills/Dog_1/ ...          loaded features, to start faster the next time
  models/hills/Dog_1/ ...         trained models
  scores/hills/Dog_1/ ...         scores of the test segments of each subject
  submissions/                    scores of all subjects, in the Kaggle format
  logs/
```

To keep experiments apart, give each one its own folder with `eeg-model --output-dir`.

## Pipeline

**[docs/pipeline.md](docs/pipeline.md)** has diagrams of how the pipeline and the code fit together, and the steps for a
full run from the Kaggle data to a submission. The sections below describe each command.

### 1. Segment statistics (needed only when `NORMALIZE_SIGNAL` is `true`)

```bash
uv run eeg-stats data/Dog_1
```

### 2. Feature extraction

Extract the feature types configured in `FEATURE_TYPE`:

```bash
uv run eeg-features configs/feature_settings.json
```

You can also run one extractor directly. Run each with `--help` to see its options:

```bash
uv run python -m eeg_machine.features.hills --help
uv run python -m eeg_machine.features.wavelets --help
uv run python -m eeg_machine.features.cross_correlate --help
```

Feature extraction takes a long time, so raise `WORKERS` to run more segments in parallel.

### 3. Training and scoring

```bash
uv run eeg-model output/features/{hills,xcorr,wavelets} -t combined --method logistic
```

With `-t combined` you can use any of the feature folders together. The setup chosen in the experiments is:

```bash
uv run eeg-model output/features/{hills,bands} -t combined --average-windows --relative-spectrum --no-downsample \
    --method ensemble --match-scores
```

For the patients, use features with the channel average subtracted: run `eeg-stats` with `--subtract-channel-average` and
another `--csv-directory`, then `eeg-features` with `SUBTRACT_CHANNEL_AVERAGE`, `STATS_FILES` and `FEATURE_PATH` set to match.
Train them in a separate run and merge the two submissions with `eeg-submissions`.

The cache doesn't know which folders were combined, so use `--rebuild-data` or another `--output-dir` when you change them.

| Option | What it does |
| --- | --- |
| `--method` | Classifier: `logistic`, `svm`, `sgd`, `random-forest`, `nearest-centroid`, `knn`, `bagging`, `xgboost`, `ensemble` (the average of logistic regression and XGBoost, with fixed settings) or `bagged-ridge` (the average of many strongly regularized linear models, for the `minute` features) |
| `--model-params` | Parameters to search instead of the default grid, as a dictionary literal such as `"{'alpha': [0.1, 1.0]}"`. With `--no-cv`, give single values |
| `--random-state` | Integer seed, or `None` to turn seeding off |
| `--rebuild-data` | Ignore the cached `cache-*.pickle` DataFrames, which you need to do after re-extracting features |
| `--average-windows` | Use the mean of the 12 windows in each frame instead of all of them. Fewer features, and it scored better on the dogs |
| `--no-downsample` | Train on all interictal data. By default there are 2 interictal segments per preictal one |
| `--relative-spectrum` | Make the FFT magnitudes of each channel relative to their sum, so that they don't depend on the amplitude. For `hills`, also as part of `combined`. It scored better on later recordings |
| `--match-scores` | Shift the scores of each subject in the submission so that their mean equals the share of preictal segments in its training data |
| `--normalize-scores` | Scale the scores per subject in the submission. By default it has the scores of the models |
| `--standardize`, `--pca` | Optional preprocessing |
| `--no-cv` | Skip cross-validation |

This stage trains one model per subject and pickles it into `output/models/`. It then writes a submission CSV to
`output/submissions/`, or to the path given with `--submission-file`. Later runs reuse the pickled model unless you pass
`--rebuild-model`.

Segments cut from the same recording are much alike, so all of them go to the same side of every validation split.
`eeg-features` writes the recording of each training segment to `recordings.csv`, next to the features.

### 4. Merging score files

```bash
uv run eeg-submissions output/submissions/*.csv -o output/submissions/merged.csv
```

With `--average`, segments which are in several files get the average of their scores. Use it to combine two methods, for
example `ensemble` and `bagged-ridge`, after scoring both with `--match-scores`.

## Development

```bash
uv run ruff check      # lint
uv run pytest          # tests; they build synthetic .mat segments, so no Kaggle data is needed
```

GitHub Actions runs both on every push to `master` and on pull requests.

## Security notes

- Model and cache files are Python pickles. Loading a pickle can run arbitrary code, so only load files you produced
  yourself.
- `--model-params` accepts only Python literals, such as dictionaries, lists, numbers and strings. Code is never
  evaluated.

## License

Mozilla Public License 2.0. See [LICENSE](LICENSE).

Parts of the code come from the SICS submission, copyright (c) 2014 SICS Swedish ICT AB, under the MIT license. See
[LICENSES/sics-kaggle-seizure-prediction.txt](LICENSES/sics-kaggle-seizure-prediction.txt).
