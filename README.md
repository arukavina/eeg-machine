# EEG Machine: Seizure Prediction

A feature-extraction and classification pipeline for intracranial EEG. It was built for the
[American Epilepsy Society Seizure Prediction Challenge](http://www.kaggle.com/c/seizure-prediction) on Kaggle.

For each subject (`Dog_1` … `Dog_5`, `Patient_1`, `Patient_2`), a separate classifier labels 10-minute EEG segments as
**interictal** (between seizures) or **preictal** (shortly before a seizure). It then scores the unlabeled **test**
segments to produce a submission file.

## Credits

The code builds on:

- The submission by the Learning Machines group at the Swedish Institute of Computer Science (SICS) for this challenge.
- [MichaelHills/seizure-detection](https://github.com/MichaelHills/seizure-detection), from the earlier seizure
  detection challenge. The FFT and correlation feature transforms come from here.

## Status

This is an old research project that is being modernized step by step.

- The dependencies were updated to current releases on **Python 3.14**, which resolves the open security alerts.
- Segment loading, segment statistics and the hills and wavelet feature extractors have been checked on synthetic
  data.
- The classification stage (`eeg-model.py`) still uses pandas and scikit-learn APIs that were removed years ago, such
  as `sortlevel`, `.ix` and `grid_scores_`. It will not complete until those are fixed in a later step.

## Setup

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The scripts import the package as `eeg_machine`, so run them from the repository root with the root on `PYTHONPATH`.

## Data

Get the competition data from Kaggle. Each subject has a folder of MATLAB files:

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

`FEATURE_SETTINGS.json` controls feature extraction:

| Key | Meaning |
| --- | --- |
| `TRAIN_DATA_PATH`, `TEST_DATA_PATH` | Subject folders holding the `.mat` segments |
| `FEATURE_PATH` | Where the feature CSV files are written |
| `FEATURE_TYPE` | `hills`, `wavelets`, `xcorr` or `combined` (all three) |
| `FEATURE_SETTINGS.WINDOW_SIZE` | Window length in seconds |
| `FEATURE_SETTINGS.FRAME_LENGTH` | Windows per feature vector |
| `FEATURE_SETTINGS.NORMALIZE_SIGNAL` | Standardize each segment using precomputed subject statistics |
| `STATS_FILES` | Glob for the statistics CSVs produced by `eeg-statistics.py` (needed when normalizing) |
| `WORKERS` | Number of parallel extraction processes |
| `ONLY_MISSING_FILES` | Skip segments whose feature file already exists, which lets an interrupted run resume |
| `LOG_PATH`, `LOG_LEVEL` | Logging output |

Relative paths are resolved against the directory of the settings file. The checked-in file contains absolute paths
from the original author's machine, so edit them before running.

## Pipeline

### 1. Segment statistics (needed only for `NORMALIZE_SIGNAL`)

```bash
PYTHONPATH=. python eeg_machine/eeg-statistics.py /path/to/Dog_1 --csv-directory /path/to/Statistics
```

### 2. Feature extraction

Run the driver for all configured feature types:

```bash
PYTHONPATH=. python eeg_machine/deprecated/20210524_eeg-features.py FEATURE_SETTINGS.json
```

You can also run one extractor directly. Run each with `--help` to see its options:

```bash
PYTHONPATH=. python -m eeg_machine.features.hills --help
PYTHONPATH=. python -m eeg_machine.features.wavelets --help
PYTHONPATH=. python -m eeg_machine.features.cross_correlate --help
```

Feature extraction takes a long time, so raise `WORKERS` to run more segments in parallel.

### 3. Training and scoring

```bash
PYTHONPATH=. python eeg_machine/eeg-model.py /path/to/Features -t hills --method logistic
```

| Option | What it does |
| --- | --- |
| `--method` | Classifier: `logistic`, `svm`, `sgd`, `random-forest`, `nearest-centroid`, `knn` or `bagging` |
| `--model-params` | Fixed parameters instead of the grid search, as a dictionary literal such as `"{'C': [0.1, 1.0]}"` |
| `--random-state` | Integer seed, or `None` to turn seeding off |
| `--rebuild-data` | Ignore the cached `cache-*.pickle` DataFrames, which you need to do after re-extracting features |
| `--standardize`, `--pca` | Optional preprocessing |
| `--no-cv` | Skip cross-validation |

This stage trains one model per subject and pickles it into the subject's feature folder. It then writes a submission
CSV.

### 4. Merging score files

```bash
PYTHONPATH=. python -m eeg_machine.classification.submissions scores_*.csv -o submission.csv
```

## Security notes

- Model and cache files are Python pickles. Loading a pickle can run arbitrary code, so only load files you produced
  yourself.
- `--model-params` accepts only Python literals, such as dictionaries, lists, numbers and strings. Code is never
  evaluated.

## License

Mozilla Public License 2.0. See [LICENSE](LICENSE).
