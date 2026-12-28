"""
------------------------------------------------------------------------------------------------------
Script:    Python module for manipulating datasets
------------------------------------------------------------------------------------------------------
"""

# Built-in/Generic Imports
import logging
import multiprocessing
import os
import os.path
import random
from functools import partial

# Libs
import numpy as np
import pandas as pd

from sklearn import preprocessing
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold

# Own modules
from eeg_machine.util import file_utils as fu

dataset_logger = logging.getLogger(__name__)


class RecordingCrossValidator:
    """
    Wrapper for the scikit-learn CV generators which keeps all the segments of a recording in the same fold. Segments of
    the same recording are much alike, so a model is only tested fairly on recordings it hasn't seen.
    """
    def __init__(self, dataframe, n_splits, base_cv=StratifiedKFold, **cv_kwargs):
        """

        :param dataframe: A dataframe with a 'recording' index level and a 'Preictal' column.
        :param n_splits: The number of folds. There will be fewer if there aren't enough recordings of each class.
        :param base_cv: The scikit-learn splitter class used to split the recordings.
        :param cv_kwargs: More arguments for *base_cv*.
        """
        self.row_recordings = dataframe.index.get_level_values('recording')
        self.labels = dataframe['Preictal'].groupby(level='recording').first().sort_values(kind='stable')

        # Every fold needs at least one recording of each class
        n_recordings = self.labels.value_counts().min()
        if n_recordings < 2:
            raise ValueError("Can't split the data, there is only one recording of one of the classes. "
                             "Use --no-cv to train without validation")
        self.cv = base_cv(n_splits=min(n_splits, n_recordings), **cv_kwargs)

    def __iter__(self):
        """Yields a pair of arrays with the row numbers of the training and test data for every fold."""
        for folds in self.cv.split(self.labels, self.labels):
            yield tuple(np.flatnonzero(self.row_recordings.isin(self.labels.index[fold])) for fold in folds)

    def __len__(self):
        return self.cv.get_n_splits()


def transform(transformation, interictal, preictal, test):
    """
    Performs a transformation on the supplied *interictal*, *preictal* and *test* Pandas dataframes.
    :param transformation: An object that implements the fit_transform function, which applies a transformation
     to a numpy array.
    :param interictal: Pandas Dataframe containing the interictal samples
    :param preictal: Pandas Dataframe containing the preictal samples
    :param test: Pandas Dataframe containing the test samples
    :return: A List containing the three input Dataframes, with the *transformation* applied to them
    """
    interictal = interictal.drop('Preictal', axis=1)
    preictal = preictal.drop('Preictal', axis=1)

    # Only the training data is used for fitting, the test data must not influence the transformation.
    # The concatenation can be quite memory intensive, especially if the dataframes are big
    training_frame = pd.concat([interictal, preictal], axis=0)
    transformed_train = transformation.fit_transform(training_frame)
    transformed_test = transformation.transform(test)

    # The transformation returns plain arrays, so rebuild the dataframes. A transformation like PCA can change the
    # number of features, and then the old column names don't apply anymore
    same_width = transformed_train.shape[1] == training_frame.shape[1]
    columns = training_frame.columns if same_width else None

    n_interictal = len(interictal)
    new_interictal = pd.DataFrame(transformed_train[:n_interictal], index=interictal.index, columns=columns)
    new_preictal = pd.DataFrame(transformed_train[n_interictal:], index=preictal.index, columns=columns)
    new_test = pd.DataFrame(transformed_test, index=test.index, columns=columns)

    new_interictal['Preictal'] = 0
    new_preictal['Preictal'] = 1

    return [new_interictal, new_preictal, new_test]


def pca_transform(dataframes):
    """Performs PCA transformation on the *dataframes*"""

    interictal, preictal, test = dataframes
    # Perform the PCA
    pca = PCA()

    return transform(pca, interictal, preictal, test)


def scale(dataframes):
    """
    Returns standardized (mean 0, standard deviation 1) versions of the given data frames.
    :param dataframes: A sequence containing the 3 interictal, preictal and test dataframes.
    Note that they should be unpacked in this exact order.
    :return: A list of the standardized dataframes
    """

    interictal, preictal, test = dataframes

    # Perform the scaling
    scaler = preprocessing.StandardScaler()

    return transform(scaler, interictal, preictal, test)


def split_experiment_data(interictal,
                          preictal,
                          training_ratio,
                          do_segment_split=True,
                          random_state=None):
    """
    Splits the interictal and preictal training data into a training and test set.

    :param interictal: A data frame containing the interictal samples.
    :param preictal: A data frame containing the preictal samples.
    :param training_ratio: A value in the range (0,1) which indicates the ratio of samples to use for training.
    :param do_segment_split: If True, all the segments of a recording will be in the same part.
    :param random_state: A set seed to ensure reproducibility of the experiments.
    :return: A partition of the concatenated interictal and preictal data frames into
    two separated and disjunctive data frames, such that the first partition
    contains a ratio of *training_ratio* of all the data.
    """

    dataset = merge_interictal_preictal(interictal, preictal)
    return split_dataset(dataset,
                         training_ratio=training_ratio,
                         do_segment_split=do_segment_split,
                         random_state=random_state)


def merge_interictal_preictal(interictal, preictal):
    """
    Merges the *interictal* and *preictal* data frames to a single data frame. Also sorts the multilevel index.
    :param interictal: A data frame containing the interictal samples.
    :param preictal: A data frame containing the preictal samples.
    :return: A data frame containing both interictal and preictal data. The multilevel index of the data frame
             is sorted.
    """

    dataset_logger.info("Merging interictal and preictal datasets")
    dataset = pd.concat((interictal, preictal))
    dataset = dataset.sort_index(level='segment')
    return dataset


def downsample(df1, n_samples, do_segment_split=True, random_state=None):
    """
    Returns a downsampled version of *df1* so that it contains at most about *n_samples* samples.
    :param df1: The dataframe which should be downsampled.
    :param n_samples: The number of samples to include in the sample.
    :param do_segment_split: Whether the downsampling should be done per segment.
    :param random_state: Seed
    :return: A sample of df1 containing *n_samples* number of samples.
    """

    if random_state is not None:
        random.seed(random_state)

    if do_segment_split:
        df1_segments = list(sorted(df1.index.get_level_values('segment').unique()))
        samples_per_segment = len(df1)/len(df1_segments)

        n_segment_samples = int(n_samples / samples_per_segment)
        if n_segment_samples < len(df1_segments):
            sample_segments = random.sample(df1_segments, n_segment_samples)

            return df1.loc[sample_segments]
        else:
            return df1

    else:
        n_samples = int(n_samples)
        if n_samples < len(df1):
            sample_indices = random.sample(range(len(df1)), n_samples)
            return df1.iloc[sample_indices]
        else:
            return df1


def split_dataset(dataframe, training_ratio=.8, do_segment_split=True, shuffle=False, random_state=None):
    """
    Splits the dataset into a training and test partition.
    :param dataframe: A data frame to split. Should have a 'Preictal' column.
    :param training_ratio: The ratio of the data to use for the first part.
    :param do_segment_split: If True, the split will be done on whole recordings.
    :param shuffle: If true, the split will shuffle the data before splitting.
    :param random_state: Seed
    :return: A pair of disjoint data frames, where the first frame contains *training_ratio* of all the data.
    """

    # We'll make the splits based on the sklearn cross validators,
    # We calculate the number of folds which correspond to the
    # desired training ratio. If *r* is the training ratio and *k*
    # the number of folds, we'd like *r* = (*k* - 1)/*k*, that is,
    # the ratio should be the same as all the included folds divided
    # by the total number of folds. This gives us *k* = 1/(1-*r*)
    k = int(np.floor(1/(1 - training_ratio)))

    # scikit-learn only accepts a random state when shuffling
    cv_kwargs = dict(n_splits=k, shuffle=shuffle, random_state=random_state if shuffle else None)

    if do_segment_split:
        folds = RecordingCrossValidator(dataframe, **cv_kwargs)
    else:
        # Don't split by segment, but still do a stratified split
        folds = StratifiedKFold(**cv_kwargs).split(dataframe, dataframe['Preictal'])

    training_indices, test_indices = next(iter(folds))
    return dataframe.iloc[training_indices], dataframe.iloc[test_indices]


def load_data_frames(feature_folder,
                     sliding_frames=False,
                     **kwargs):
    """
    Loads all the feature data frames with the given feature folder.
    :param feature_folder: A folder holding feature files.
    :param sliding_frames: If True, the training data will be extended by using sliding frames over the feature windows.
    :param kwargs: Keyword arguments to use for the load function.
    :return: A triple of data frames (interictal, preictal, test), with the index levels segment, frame and recording.
    """
    preictal = load_preictal_dataframes(feature_folder, sliding_frames=sliding_frames, **kwargs)
    interictal = load_interictal_dataframes(feature_folder, sliding_frames=sliding_frames, **kwargs)
    test = load_test_dataframes(feature_folder, **kwargs)
    interictal, preictal, test = fill_missing_values(interictal, preictal, test)

    recordings = load_recordings(feature_folder)
    training_segments = interictal.index.union(preictal.index).get_level_values('segment')
    missing = set(training_segments) - set(recordings)
    if missing:
        dataset_logger.warning("{} training segments aren't in {}, so segments of the same recording can end up in "
                               "both the training and validation data. The scores will look too good. Run the feature "
                               "extraction again to create the file.".format(len(missing), fu.RECORDINGS_FILE))
    return tuple(add_recording_level(frame, recordings) for frame in (interictal, preictal, test))


def load_recordings(feature_folder):
    """
    Loads the recording of each training segment, written by the feature extraction.
    :param feature_folder: A feature folder, or a list of feature folders of the same subject.
    :return: A dictionary from segment name to recording. It's empty if there is no file with recordings.
    """
    recordings = {}
    for folder in [feature_folder] if isinstance(feature_folder, str) else feature_folder:
        path = os.path.join(folder, fu.RECORDINGS_FILE)
        if os.path.exists(path):
            table = pd.read_csv(path)
            recordings.update(zip(table['segment'], 'recording_' + table['recording'].astype(str)))
    return recordings


def recording_number(name):
    """
    The number in the name of a recording. It tells the order in time of the preictal recordings of a subject, but not
    of the interictal ones.
    """
    return int(name.split('_')[1])


def add_recording_level(dataframe, recordings):
    """
    Adds the index level 'recording'. Segments of an unknown recording, like the test segments, count as a recording of
    their own.
    """
    names = [recordings.get(segment, segment) for segment in dataframe.index.get_level_values('segment')]
    return dataframe.set_index(pd.Index(names, name='recording'), append=True)


def fill_missing_values(interictal, preictal, test):
    """
    Fills the features that are missing for a whole segment, for example because a channel was dead, with the median of
    the training data. A feature that is missing in all the training data is set to 0.
    :return: A triple of data frames (interictal, preictal, test)
    """
    data_frames = (interictal, preictal, test)
    if not any(frame.isna().any(axis=None) for frame in data_frames):
        return data_frames

    dataset_logger.warning("Features missing for whole segments, using the median of the training data")
    medians = pd.concat([interictal, preictal]).median()
    return tuple(frame.fillna(medians).fillna(0) for frame in data_frames)


def load_preictal_dataframes(feature_folder, sliding_frames=False, **kwargs):
    """
    Convenience function for loading preictal dataframes. Sets the 'Preictal' column to 1.
    :param feature_folder: The folder to load the feature data from.
    :param sliding_frames: If True, the data frame will be extended using sliding frames over the feature windows.
    :param kwargs: keyword arguments to use for loading the features.
    :return: A DataFrame of preictal data with a 'Preictal' column set to 1.
    """
    preictal = load_feature_files(feature_folder,
                                  class_name="preictal",
                                  sliding_frames=sliding_frames,
                                  **kwargs)
    preictal['Preictal'] = 1
    preictal = preictal.sort_index(level='segment')
    return preictal


def load_interictal_dataframes(feature_folder, sliding_frames=False, **kwargs):
    """
    Convenience function for loading interictal dataframes. Sets the 'Preictal' column to 0.
    :param feature_folder: The folder to load the feature data from.
    :param sliding_frames: If True, the data frame will be extended using sliding frames over the feature windows.
    :param kwargs: keyword arguments to use for loading the features.
    :return: A DataFrame of interictal data with a 'Preictal' column set to 0.
    """

    interictal = load_feature_files(feature_folder,
                                    class_name="interictal",
                                    sliding_frames=sliding_frames,
                                    **kwargs)
    interictal['Preictal'] = 0
    interictal = interictal.sort_index(level='segment')
    return interictal


def load_test_dataframes(feature_folder, **kwargs):
    """
    Convenience function for loading unlabeled test dataframes. Does not add a 'Preictal' column.

    :param feature_folder: The folder to load the feature data from.
    :param kwargs: keyword arguments to use for loading the features.
    :return: A DataFrame of unlabeled test data without a 'Preictal' column.
    """
    test = load_feature_files(feature_folder,
                              class_name="test",
                              # Never use sliding frames for the test-data
                              sliding_frames=False,
                              **kwargs)
    test = test.sort_index(level='segment')
    return test


def load_feature_files(feature_folder,
                       class_name,
                       load_function=None,
                       find_features_function=fu.find_grouped_feature_files,
                       rebuild_data=False,
                       frame_length=12,
                       sliding_frames=False,
                       average_windows=False,
                       processes=1,
                       cache_folder=None,
                       file_pattern="*segment*.csv"):
    """
    Loads all the files matching the class name and pattern from the given feature folder.
    :param feature_folder: A folder containing files to load.
    :param class_name: The name of the class to load, 'interictal', 'preictal' or 'test'.
    :param load_function: A function which given a feature file or list of files should return a dataframe for that
                          feature.
    :param find_features_function: A function which takes a folder or list of folders and returns a list of
                                   dictionaries. The dictionaries should have the keys 'segment' and 'files'. The
                                   values of 'files' will be sent to the load function to load the features and the
                                   value of 'segment' will be used to tag the dataframe.
    :param rebuild_data: If True, the data will be rebuilt, even if a data cache file exists.
    :param frame_length: The desired length in windows of the features.
    :param sliding_frames: If True, the features will be oversampled by using a sliding window approach.
    :param average_windows: If True, each frame has the mean of its windows instead of all of them.
    :param processes: The number of processes to use for parallel loading of feature files.
    :param cache_folder: The folder to save the concatenated feature data frame caches to. The default is a folder for
                         these features in output/cache.
    :param file_pattern: A pattern which will be used to select what files to load as features.
    :return: A pandas dataframe where all the features loaded from feature folder with the given class are
             concatenated. The index will have a level called 'segment' with the segment name for the feature frames.
    """
    cache_file_basename = fu.generate_filename('cache',
                                               '.pickle',
                                               [class_name, 'frame_length_{}'.format(frame_length)],
                                               dict(sliding_frames=sliding_frames,
                                                    average_windows=average_windows))
    if cache_folder is None:
        cache_folder = os.path.join(fu.OUTPUT_DIR, 'cache', fu.get_feature_set_folder(feature_folder))
    os.makedirs(cache_folder, exist_ok=True)

    cache_file = os.path.join(cache_folder, cache_file_basename)

    if rebuild_data or not os.path.exists(cache_file):
        dataset_logger.info("Rebuilding {} data from {}".format(class_name, feature_folder))

        feature_files = find_features_function(feature_folder,
                                               class_name=class_name,
                                               file_pattern=file_pattern)
        if not feature_files:
            raise FileNotFoundError("No {} feature files found in {}".format(class_name, feature_folder))
        complete_frame = rebuild_features(feature_files,
                                          load_function,
                                          processes=processes,
                                          frame_length=frame_length,
                                          sliding_frames=sliding_frames,
                                          average_windows=average_windows)
        complete_frame.to_pickle(cache_file)
    else:
        dataset_logger.info("Loading {} data from "
                     "cache file {}".format(class_name,
                                            cache_file))
        complete_frame = pd.read_pickle(cache_file)

    return complete_frame


def rebuild_features(feature_file_dicts,
                     load_function,
                     processes=1,
                     **load_kwargs):
    """
    Loads all the given feature files.

    It combines them in a pandas dataframe and assigns a multilevel index to the rows based on the filenames
    the feature rows are taken from.
    :param feature_file_dicts: A list of dictionaries, where each inner dictionary should have the keys 'segment' and
        'files'. Segment should be the name of the segment which is loaded, while 'files' should be the argument to
        *load_function*, typically a single or multiple filenames.
    :param load_function: Function to use for loading the feature files.
    :param processes: The number of processes to use for rebuilding the features
    :param load_kwargs: Arguments for *load_function*: frame_length, sliding_frames and average_windows.
    :return: A pandas DataFrame with the feature frames. The frame will have a MultiIndex with the original matlab
    segment names and the frame number of the feature frames.
    """

    tupled = [(feature['segment'], feature['files']) for feature in feature_file_dicts]
    segment_names, feature_files = zip(*tupled)

    if processes > 1:
        segment_frames = load_files_parallel(feature_files, load_function, processes, **load_kwargs)
    else:
        segment_frames = load_files_serial(feature_files, load_function, **load_kwargs)

    # Fill missing values from the other frames of the same segment, never from another segment
    if any(frame.isna().any(axis=None) for frame in segment_frames):
        dataset_logger.warning("NaN values found, using interpolation within each segment")
        segment_frames = [frame.interpolate(method='linear', limit_direction='both') for frame in segment_frames]

    complete_frame = pd.DataFrame(pd.concat(segment_frames, names=('segment', 'frame'), keys=segment_names))

    complete_frame = complete_frame.sort_index(level='segment')
    if isinstance(complete_frame.columns, pd.MultiIndex):
        complete_frame = complete_frame.sort_index(axis=1)

    return complete_frame


def load_files_parallel(feature_files, load_function, processes, **kwargs):
    """
    Function for loading feature files in parallel.
    :param feature_files: The collection of files to load.
    :param load_function: The function used to load the objects.
    :param processes: The number of processes to use for loading the feature files.
    :param kwargs: Keyword arguments which will be sent to the load function.
    :return: A list of loaded feature data frames or numpy arrays.
    """
    dataset_logger.info("Reading files in parallel")
    pool = multiprocessing.Pool(processes)
    try:
        # Create a partial function with the keyword arguments set. This is done since the parallel map from
        # multiprocessing expects a function which takes a single argument.
        partial_load_and_pivot = partial(load_function, **kwargs)
        segment_frames = pool.map(partial_load_and_pivot, feature_files)
    finally:
        pool.close()
    return segment_frames


def load_files_serial(feature_files, load_function, **kwargs):
    """
    Function for loading the feature files serially.
    :param feature_files: The collection of feature files to load.
    :param load_function: The function to use for loading the feature files.
    :param kwargs: keyword arguments for the load function.
    :return: A list of loaded feature data frames or numpy arrays.
    """
    dataset_logger.info("Reading files serially")
    return [load_function(files, **kwargs) for files in feature_files]


def reshape_frames(dataframe, frame_length=12):
    """
    Returns a new dataframe with the given frame length.
    :param dataframe: A pandas DataFrame with one window per row.
    :param frame_length: The desired number of windows for each feature frame. Must divide the number of windows in
                         *dataframe* evenly.
    :return: A new pandas DataFrame with the desired window frame width. The columns of the new data-frame will be
             multi-index so that future concatenation of data frames align properly.
    """

    # Assert that the length of the data frame is divisible by
    # frame_length
    n_windows, window_width = dataframe.shape

    if n_windows % frame_length != 0:
        raise ValueError("The dataframe has {} windows which"
                         " is not divisible by the frame"
                         " length {}".format(n_windows, frame_length))
    values = dataframe.values
    n_frames = n_windows // frame_length
    frame_width = window_width * frame_length
    window_columns = dataframe.columns
    column_index = pd.MultiIndex.from_product([range(frame_length),
                                               window_columns],
                                              names=['window', 'feature'])
    return pd.DataFrame(data=values.reshape(n_frames, frame_width), columns=column_index)


def average_frames(dataframe, frame_length=12):
    """
    Returns a new dataframe with the mean of the windows in each frame. Missing values are left out of the mean.
    :param dataframe: A pandas DataFrame with one window per row.
    :param frame_length: The number of windows in each frame.
    :return: A new pandas DataFrame with one frame per row and the same columns.
    """
    return dataframe.groupby(np.arange(len(dataframe)) // frame_length).mean()


def create_sliding_frames(dataframe, frame_length=12):
    """
    Wrapper for the extend_data_with_sliding_frames function which works with numpy arrays.
    This version does the data-frame conversion for us.

    :param dataframe: The dataframe to extend.
    :param frame_length: The frame length to use in the resulting extended data frame.
    :return: A new data frame where the original dataframe has been extended with sliding frames.
    """
    extended_array = extend_data_with_sliding_frames(dataframe.values, frame_length)
    # We should preserve the columns of the dataframe, otherwise
    # concatenating different dataframes along the row-axis will give
    # wrong results
    window_columns = dataframe.columns
    column_index = pd.MultiIndex.from_product([range(frame_length),
                                               window_columns],
                                              names=['window', 'feature'])
    return pd.DataFrame(data=extended_array,
                        columns=column_index)


def extend_data_with_sliding_frames(source_array, frame_length=12):
    """
    Creates an array of frames from the given array of windows using a sliding window.
    :param source_array: a numpy array with the shape (n_windows, window_length)
    :param frame_length: The desired window length of the frames.
    :return: A new numpy ndarray extended by taking sliding frames of the source array.
    """

    n_rows = source_array.shape[0]
    window_size = source_array.shape[1]

    # Number of frames that we can generate
    n_sliding_frames = n_rows-(frame_length-1)
    # The column size of our new frames
    frame_size = window_size*frame_length

    dest_array = np.zeros((n_sliding_frames, frame_size), dtype=np.float64)

    for i in range(0, n_sliding_frames):
        dest_array[i] = source_array[i:i+frame_length].reshape(1, frame_size)

    return dest_array
