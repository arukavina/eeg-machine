"""
Module for running the classification pipeline in python
GPL
"""

# Built-in/Generic Imports
import datetime
import glob
import logging
import os
import os.path
import pickle

# Libs
import pandas as pd

# Own modules
from eeg_machine.util import file_utils
from eeg_machine.util.file_utils import FileHelper
from eeg_machine.classification import submissions
from eeg_machine.classification import seizure_modeling
from eeg_machine.datasets import dataset, features_combined, correlation_convertion, wavelet_classification
from eeg_machine.features import hills

eeg_logger = logging.getLogger(__name__)


def run_batch_classification(feature_folders,
                             timestamp,
                             file_components=None,
                             optional_file_components=None,
                             scores_file=None,
                             frame_length=1,
                             sliding_frames=False,
                             average_windows=False,
                             rebuild_data=False,
                             feature_type='hills',
                             processes=1,
                             output_dir=file_utils.OUTPUT_DIR,
                             csv_directory=None,
                             do_downsample=True,
                             downsample_ratio=2.0,
                             do_standardize=False,
                             do_segment_split=True,
                             do_pca=False,
                             relative_spectrum=False,
                             normalize_scores=False,
                             match_scores=False,
                             random_state=None,
                             **kwargs):
    """
    Runs the batch classification on the feature folders.

    :param feature_folders: Should be a list of folders containing feature files or folders containing the canonical
    subject folders {'Dog_1', 'Dog_2', 'Dog_3', 'Dog_4', 'Dog_5', 'Patient_1', 'Patient_2'}.
    If the folder contains any of the subject folders, it will be replaced by them in the list of feature folders.
    :param timestamp: The provided timestamp for this classification
    :param file_components: A list of strings which should be used as parts of the filename of any file generated during
                            the classification.
    :param optional_file_components: A dictionary of strings to booleans of filename parts which should be included only
                                     if the value is True.
    :param scores_file: If this argument is a path, the classification scores will be written to a csv file with
    that path.
    :param frame_length: The length of each frame, in number of windows
    :param sliding_frames: If True, sliding windows will be used
    :param average_windows: If True, each frame has the mean of its windows instead of all of them.
    :param rebuild_data: If True, the cache files will be rebuilt from the csv data.
    :param feature_type: A string describing the type of features to use. If 'wavelets' is supplied, the feature files
    will be loaded as wavelets. If 'cross-correlations' or 'xcorr' is supplied, the features will be loaded as
    cross-correlation features. If 'combined' is supplied, the path of the feature folders will be used to determine
    which features it contains, and the results will be combined column-wise into longer feature vectors.
    :param processes: The number of processes to use in the grid search
    :param output_dir: The folder for everything that is written, with one folder per kind of file: 'cache', 'models',
                       'scores' and 'submissions'.
    :param csv_directory: Where to place the resulting classification files, instead of in *output_dir*
    :param do_downsample: If true downsampling of the interictal features will be performed
    :param downsample_ratio: The ratio of interictal to preictal samples after downsampling.
    :param do_standardize: If True, the features will be standardized before classification
    :param do_segment_split: If True, the cross-validation will be performed by splitting on whole recordings
    :param do_pca: If True, the PCA feature reduction will be performed on the data.
    :param relative_spectrum: See preprocess_features.
    :param normalize_scores: If True, the submission has the scores scaled per subject instead of the scores of the models.
    :param match_scores: If True, the scores of each subject in the submission are shifted so that their mean equals the
                         share of preictal segments in its training data.
    :param random_state: Seed
    :param kwargs: Keyword arguments that will be passed on to run_classification
    :return: None. Writes the classification scores per subject and a submission file with all of them.
    """

    all_scores = []
    for feature_dict in load_features(feature_folders,
                                      feature_type=feature_type,
                                      frame_length=frame_length,
                                      sliding_frames=sliding_frames,
                                      average_windows=average_windows,
                                      rebuild_data=rebuild_data,
                                      processes=processes,
                                      output_dir=output_dir,
                                      do_downsample=do_downsample,
                                      downsample_ratio=downsample_ratio,
                                      do_standardize=do_standardize,
                                      do_segment_split=do_segment_split,
                                      do_pca=do_pca,
                                      relative_spectrum=relative_spectrum,
                                      random_state=random_state):
        preictal_share = feature_dict.pop('preictal_share')
        kwargs.update(feature_dict)  # Adds the content of feature dict to the keywords for run_classification
        segment_scores = run_classification(processes=processes,
                                            output_dir=output_dir,
                                            csv_directory=csv_directory,
                                            file_components=file_components,
                                            optional_file_components=optional_file_components,
                                            do_segment_split=do_segment_split,
                                            random_state=random_state,
                                            **kwargs)
        score_dict = segment_scores.to_dict()['Preictal']
        if match_scores:
            score_dict = submissions.match_share(score_dict, preictal_share)
        all_scores.append(score_dict)

    if scores_file is None or os.path.isdir(scores_file):
        # We need to generate a new score filename
        if file_components is None:
            file_components = [feature_type,
                               kwargs['method'],
                               'frame_length_{}'.format(frame_length)]
        if optional_file_components is None:
            optional_file_components = dict(standardized=do_standardize,
                                            sliding_frames=sliding_frames,
                                            average_windows=average_windows)

        filename = file_utils.generate_filename('submission',
                                                '.csv',
                                                file_components,
                                                optional_file_components,
                                                timestamp=timestamp)
        # Let the scores path take precedence if it's a folder
        if scores_file is not None:
            scores_file = os.path.join(scores_file, filename)
        elif csv_directory is not None:
            scores_file = os.path.join(csv_directory, filename)
        else:
            scores_file = os.path.join(output_dir, 'submissions', filename)

    eeg_logger.info("Saving scores to {}".format(scores_file))
    os.makedirs(os.path.dirname(scores_file) or '.', exist_ok=True)
    with open(scores_file, 'w') as fp:
        submissions.write_scores(all_scores, output=fp, do_normalize=normalize_scores)


def load_features(feature_folders,
                  feature_type='cross-correlations',
                  frame_length=1,
                  sliding_frames=False,
                  average_windows=False,
                  rebuild_data=False,
                  processes=1,
                  output_dir=file_utils.OUTPUT_DIR,
                  do_downsample=False,
                  downsample_ratio=2.0,
                  do_standardize=False,
                  do_segment_split=True,
                  do_pca=False,
                  relative_spectrum=False,
                  random_state=None):
    """
    Loads and preprocesses the features of one subject at a time.

    :param feature_folders: A list of paths to folders containing features. The features in these folders will be
    combined into three data frames.
    :param feature_type: A string describing the type of features to use. If 'wavelets' is supplied, the feature files
    will be loaded as wavelets. If 'cross-correlations' or 'xcorr' is supplied, the features will be loaded as
    cross-correlation features. If 'combined' is supplied, the path of the feature folders will be used to determine
    which features it contains, and the results will be combined column-wise into longer feature vectors.
    :param frame_length: The desired frame length in windows of the features.
    :param sliding_frames: If True, the training feature frames will be generated by a sliding window, greatly
    increasing the number of generated frames.
    :param average_windows: If True, each frame has the mean of its windows instead of all of them.
    :param rebuild_data: If True, will rebuild the feature data cache files.
    :param processes: Number of processes to use in the loading of the data
    :param output_dir: The data cache files are kept in the folder 'cache' in this folder.
    :param do_downsample: See preprocess_features, as for the arguments below.
    :param downsample_ratio:
    :param do_standardize:
    :param do_segment_split:
    :param do_pca:
    :param relative_spectrum:
    :param random_state:
    :return: A generator object which gives a dictionary with features for every call to next. The dictionary contains
    the keys 'feature_set_folder', 'interictal_data', 'preictal_data', 'unlabeled_data' and 'preictal_share', the
    share of preictal segments in the training data before downsampling.
    """

    for feature_set_folder, data_frames in load_subjects(feature_folders,
                                                         feature_type,
                                                         output_dir,
                                                         rebuild_data=rebuild_data,
                                                         processes=processes,
                                                         frame_length=frame_length,
                                                         sliding_frames=sliding_frames,
                                                         average_windows=average_windows):
        n_interictal, n_preictal = [len(data.index.unique('segment')) for data in data_frames[:2]]
        interictal, preictal, unlabeled = preprocess_features(*data_frames,
                                                              do_downsample=do_downsample,
                                                              downsample_ratio=downsample_ratio,
                                                              do_standardize=do_standardize,
                                                              do_segment_split=do_segment_split,
                                                              do_pca=do_pca,
                                                              relative_spectrum=relative_spectrum,
                                                              windows=1 if average_windows else frame_length,
                                                              random_state=random_state)
        yield dict(interictal_data=interictal,
                   preictal_data=preictal,
                   unlabeled_data=unlabeled,
                   feature_set_folder=feature_set_folder,
                   preictal_share=n_preictal / (n_interictal + n_preictal))


def load_subjects(feature_folders, feature_type, output_dir, **load_kwargs):
    """
    Loads the feature files of one subject at a time.

    :param feature_folders: See load_features.
    :param feature_type: See load_features.
    :param output_dir: See load_features.
    :param load_kwargs: Keyword arguments for the load_data_frames function of the feature type.
    :return: A generator of pairs (feature_set_folder, (interictal, preictal, unlabeled)), where feature_set_folder is
             for example 'hills/Dog_1'.
    """
    feature_folders = sorted(FileHelper.expand_folders(feature_folders))

    if feature_type in ['wavelets', 'hills', 'bands', 'minute', 'cross-correlations', 'xcorr']:
        loader = correlation_convertion if feature_type in ['cross-correlations', 'xcorr'] else wavelet_classification
        for feature_folder in feature_folders:
            feature_set_folder = file_utils.get_feature_set_folder(feature_folder)
            cache_folder = os.path.join(output_dir, 'cache', feature_set_folder)
            yield feature_set_folder, loader.load_data_frames(feature_folder, cache_folder=cache_folder, **load_kwargs)

    elif feature_type == 'combined':
        folders_by_subject = FileHelper.group_folders(feature_folders)
        if not folders_by_subject:
            raise ValueError("No subject folders found in {}".format(feature_folders))
        for subject, subject_feature_folders in folders_by_subject.items():
            feature_set_folder = os.path.join('combined', subject)
            cache_folder = os.path.join(output_dir, 'cache', feature_set_folder)
            data_frames = dataset.load_data_frames(subject_feature_folders,
                                                   load_function=features_combined.load,
                                                   find_features_function=file_utils.find_grouped_feature_files,
                                                   cache_folder=cache_folder,
                                                   **load_kwargs)
            yield feature_set_folder, data_frames
    else:
        raise NotImplementedError("No feature loading method implemented for feature type {}".format(feature_type))


def preprocess_features(interictal,
                        preictal,
                        test,
                        do_downsample=False,
                        downsample_ratio=2.0,
                        do_standardize=False,
                        do_segment_split=False,
                        do_pca=False,
                        relative_spectrum=False,
                        windows=1,
                        random_state=None):
    """
    Performs pre-processing on the features.

    This can include downsampling the interictal data, standardizing the data and performing PCA feature reduction.
    :param interictal: A DataFrame with the interictal training data.
    :param preictal: A DataFrame with the preictal training data.
    :param test: A DataFrame with the unlabeled test data.
    :param do_downsample: If True, the majority class (the interictal data) will be downsampled.
    :param downsample_ratio: The ratio of interictal/preictal class size after downsampling. Set to 1.0 to make the
                             classes equal size.
    :param do_standardize: If True, the data will be centered to 0 mean and scaled to std. deviation 1.
    :param do_segment_split: If True, all data manipulation (such as downsampling) will be on a segment basis.
                             If False, the data will be manipulated at the observation level.
    :param do_pca: If True, the dataset will be projected on its principal components.
    :param relative_spectrum: If True, the FFT magnitudes of hills features are made relative to the sum of their
                              channel.
    :param windows: The number of windows in each row, for *relative_spectrum*.
    :param random_state: If not None, this constant will be used to seed the random number generator.
    :return: A triple of DataFrames (interictal, preictal, test)
    """
    eeg_logger.info("Preprocessing features")
    if relative_spectrum:
        interictal, preictal, test = [make_spectrum_relative(data, windows) for data in (interictal, preictal, test)]
    if do_downsample:
        interictal = dataset.downsample(interictal,
                                        len(preictal) * downsample_ratio,
                                        do_segment_split=do_segment_split,
                                        random_state=random_state)
    if do_standardize:
        eeg_logger.info("Standardizing variables.")
        interictal, preictal, test = dataset.scale([interictal, preictal, test])
        eeg_logger.info("Shapes after standardization:")
        eeg_logger.info("Interictal: {}".format(interictal.shape))
        eeg_logger.info("Preictal: {}".format(preictal.shape))
        eeg_logger.info("Unlabeled: {}".format(test.shape))

    if do_pca:
        eeg_logger.info("Performing SVD decomposition of features")
        interictal, preictal, test = dataset.pca_transform([interictal, preictal, test])
        eeg_logger.info("Shapes after SVD decomposition:")
        eeg_logger.info("Interictal: {}".format(interictal.shape))
        eeg_logger.info("Preictal: {}".format(preictal.shape))
        eeg_logger.info("Unlabeled: {}".format(test.shape))

    return interictal, preictal, test


def make_spectrum_relative(data, windows):
    """Applies hills.relative_spectrum to the hills features in *data*, which can be next to other types and the label."""
    names = data.columns.astype(str)
    is_hills = names.str.contains(features_combined.HILLS_COLUMN)
    if not is_hills.any():
        if names.str.contains(':').any():
            raise ValueError("No hills features found. If the data cache is from an older version, use --rebuild-data")
        is_hills = names != 'Preictal'
    relative = hills.relative_spectrum(data.loc[:, is_hills], windows)
    return pd.concat([relative, data.loc[:, ~is_hills]], axis=1)[data.columns]


def run_classification(interictal_data,
                       preictal_data,
                       unlabeled_data,
                       feature_set_folder,
                       output_dir=file_utils.OUTPUT_DIR,
                       training_ratio=.8,
                       file_components=None,
                       optional_file_components=None,
                       rebuild_model=False,
                       method="logistic",
                       do_segment_split=False,
                       processes=4,
                       csv_directory=None,
                       do_refit=True,
                       cv_verbosity=2,
                       model_params=None,
                       random_state=None,
                       no_crossvalidation=False):
    """
    Trains a model for a single subject and returns the classification scores for the unlabeled data of that subject.

    :param interictal_data: A DataFrame with the interictal training data.
    :param preictal_data: A DataFrame with the preictal training data.
    :param unlabeled_data: A DataFrame with the unlabeled test data.
    :param feature_set_folder: The name of the folder for the model and scores of these features, for example
                               'hills/Dog_1'.
    :param output_dir: The model is saved in the folder 'models' in this folder, and the scores in 'scores'.
    :param training_ratio: The ratio of training data to use for the training set during cross validation.
    :param file_components: A list of strings which should be included in any filename generated.
    :param optional_file_components: A dictionary of strings as keys and booleans as values for filename components
                                     which should be included in generated filenames if the value is true.
    :param rebuild_model: If True, a new model will always be fitted. If False, the latest saved model for *method* in
                          *output_dir* is used if there is one.
    :param method: The model to use for classification.
    :param do_segment_split: If True, the training/test splits keep all the segments of a recording together. If False,
                             the rows are split without looking at segments.
    :param processes: The number of parallel processes to use for cross validation.
    :param csv_directory: If given, the subject classification scores will be written to this folder. If None, the
                          scores are saved to *output_dir*.
    :param do_refit: If True, the model will be refit using all training data after cross validation has selected the
                     parameters. If False, the model will only be fit with *training_ratio* of the training data.
    :param cv_verbosity: The verbosity level for the parameter grid search. 0 is silent, 2 is maximum verbosity.
    :param model_params: A dictionary with keywords to use as arguments for the model. If cross validation is used,
                         the values need to be lists. If cross validation is not used, the values needs to be the type
                         expected by the model.
    :param random_state: An optional constant to seed the random number generator with.
    :param no_crossvalidation: If True, no cross validation will be performed. If this is the case, *model_params* must
                               be given.
    :return: A DataFrame with one row per segment and the score in the column 'Preictal'.
    """
    eeg_logger.info("Running classification on {}".format(feature_set_folder))

    model_folder = os.path.join(output_dir, 'models', feature_set_folder)
    os.makedirs(model_folder, exist_ok=True)
    model = None if rebuild_model else get_latest_model(model_folder, method)

    timestamp = None
    if model is None:
        timestamp = datetime.datetime.now().replace(microsecond=0).isoformat()
        model = seizure_modeling.train_model(interictal_data,
                                             preictal_data,
                                             method=method,
                                             do_segment_split=do_segment_split,
                                             training_ratio=training_ratio,
                                             processes=processes,
                                             cv_verbosity=cv_verbosity,
                                             model_params=model_params,
                                             random_state=random_state,
                                             no_crossvalidation=no_crossvalidation)
        # Create a new filename based on the model method and the date
        if file_components is None:
            model_basename = "model_{}_{}.pickle".format(method, timestamp)
        else:
            model_basename = file_utils.generate_filename('model',
                                                          '.pickle',
                                                          components=file_components,
                                                          optional_components=optional_file_components,
                                                          timestamp=timestamp)
        with open(os.path.join(model_folder, model_basename), 'wb') as fp:
            pickle.dump(model, fp)

    # Without cross-validation there is no held-out data, the model is already trained on everything
    if do_refit and not no_crossvalidation:
        eeg_logger.info("Refitting model with held-out data.")
        model = seizure_modeling.refit_model(interictal_data, preictal_data, model)

    if csv_directory is None:
        csv_directory = os.path.join(output_dir, 'scores', feature_set_folder)
    os.makedirs(csv_directory, exist_ok=True)

    scores = write_scores(csv_directory, unlabeled_data, model, file_components=file_components,
                          optional_file_components=optional_file_components, timestamp=timestamp)

    eeg_logger.info("Finished with classification on {}".format(feature_set_folder))

    return scores


def write_scores(csv_directory, test_data, model, file_components=None, optional_file_components=None, timestamp=None):
    """
    Writes the model prediction scores for the segments of *test_data* to a csv file.

    :param csv_directory: The directory to where the classification scores will be written.
    :param test_data: The dataframe holding the test data
    :param model: The model to use for predicting the preictal probability of the test data.
    :param file_components: A list of strings which should be included in any filename generated.
    :param optional_file_components: A dictionary of strings as keys and booleans as values for filename components
                                     which should be included in generated filenames if the value is true.
    :param timestamp: If this argument is provided, it will be used as part of the generated filename.
                      Otherwise the current time will be used as a time stamp for the file.
    :return: A dataframe containing the predicted segment preictal probabilities. The probabilities are also written
    to the *csv_directory*.
    """

    if timestamp is None:
        timestamp = datetime.datetime.now().replace(microsecond=0).isoformat()

    segment_scores = seizure_modeling.assign_segment_scores(test_data, model)
    if file_components is None:
        score_file = "classification_{}.csv".format(timestamp)
    else:
        score_file = file_utils.generate_filename('classification', '.csv', components=file_components,
                                                  optional_components=optional_file_components, timestamp=timestamp)
    score_path = os.path.join(csv_directory, score_file)
    eeg_logger.info("Writing classification scores to {}.".format(score_path))
    segment_scores.to_csv(score_path, index_label='file')
    return segment_scores


def get_latest_model(model_folder, method, model_pattern="model*{method}*.pickle"):
    """
    Returns the latest model saved in the given folder, or None if there isn't any.
    """
    model_glob = os.path.join(model_folder, model_pattern.format(method=method))
    files = glob.glob(model_glob)
    if not files:
        return None
    latest_model = max(files, key=os.path.getctime)
    eeg_logger.info("Loading classifier from {}.".format(latest_model))
    with open(latest_model, 'rb') as fp:
        return pickle.load(fp)
