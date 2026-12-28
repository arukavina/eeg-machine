""" Python module for doing feature extraction in parallel over segments """

# Built-in/Generic Imports
import csv
import itertools
import multiprocessing
import os.path
import random
import logging

# Libs
import numpy as np

# Own modules
from eeg_machine import worker_init
from eeg_machine.datasets import segment as sg
from eeg_machine.util import file_utils as fu

eeg_logger = logging.getLogger(__name__)


def extract(feature_folder,
            extractor_function,
            output_dir,
            matlab_segment_format=True,
            normalize_signal=False,
            stats_directory=sg.DEFAULT_STATS_GLOB,
            workers=1,
            naming_function=None,
            sample_size=None,
            only_missing_files=False,
            resample_frequency=None,
            subtract_channel_average=False,
            single_precision=False,
            queue=None,
            **extractor_kwargs):
    """
    Performs feature extraction of the segment files found in *feature_folder*. The features are written to csv
    files in *output_dir*.

    :param feature_folder: A list of .mat files, or folders holding such files.
    :param extractor_function: A function to extract the segment data. Should accept a segment object as its first
                               argument.
    :param output_dir: The directory the features will be written to. Will be created if it doesn't exist.
    :param matlab_segment_format: If True, the segments are loaded as segment.Segment, otherwise as segment.DFSegment.
    :param normalize_signal: Whether to normalize the signal before performing the feature extraction
    :param stats_directory: Glob for the statistics CSV files produced by eeg-stats, used when normalizing
    :param workers: The numbers of processes to use for extracting features in parallel.
    :param naming_function: A function to use for generating the name of the feature file, should accept the two
                            positional arguments segment_path and output_dir, as well as the keyword arguments accepted
                            by the extractor function. If a naming function isn't supplied, a name will be generated
                            based on the name of the extractor function.
    :param sample_size: If given, only this many segments are used.
    :param only_missing_files: If True, features will only be generated for files which are missing. Useful if you
                               started a feature extraction job but it failed before performing the extraction on all
                               files. To determine if the files are present, the naming function will be used.
    :param resample_frequency: If this is not None, the segments will be resampled to this frequency.
    :param subtract_channel_average: See segment.load_segment.
    :param single_precision: If True, the features are rounded to float32, which halves the size of the files. The models
                             are trained with that precision anyway. Only for extractors that return a dict.
    :param extractor_kwargs: Keyword arguments for the extractor function
    :param queue: The queue from setup_logging, which lets the worker processes write to the same log.
    :return: None. The feature csv files are created by this function.
    """
    eeg_logger.info("Starting Feature Extraction")

    segments = [segment_path
                for segment_path
                in sorted(fu.FileHelper.expand_paths(feature_folder))
                if segment_path.endswith('.mat')]

    all_segments = segments

    if sample_size is not None:
        if sample_size <= len(segments):
            # Always pick the same segments, so that every feature type covers the same ones
            segments = random.Random(0).sample(segments, sample_size)
        else:
            eeg_logger.error(f'Sample size: {sample_size} is greater than total number of segments {len(segments)}')
            exit(-2)

    if only_missing_files:
        segments = [segment for segment in segments
                    if not os.path.exists(get_feature_path(segment, output_dir, extractor_function,
                                                           extractor_kwargs, naming_function))]

    if workers > 1:

        eeg_logger.info('Starting process pool')
        pool = multiprocessing.Pool(processes=workers, initializer=worker_init, initargs=[queue])

        try:
            pending = [pool.apply_async(worker_function,
                                        args=(segment, extractor_function, output_dir),
                                        kwds=dict(matlab_segment_format=matlab_segment_format,
                                                  normalize_signal=normalize_signal,
                                                  stats_directory=stats_directory,
                                                  extractor_kwargs=extractor_kwargs,
                                                  naming_function=naming_function,
                                                  resample_frequency=resample_frequency,
                                                  subtract_channel_average=subtract_channel_average,
                                                  single_precision=single_precision))
                       for segment in segments]

            # get() re-raises any exception from the worker instead of waiting forever for it.
            for done, result in enumerate(pending, start=1):
                result.get()
                eeg_logger.info(f'[Status: {round(100 * done / len(segments), 2)}%] '
                                f'({done} segments out of {len(segments)})')
        finally:
            pool.close()
            pool.join()

    else:
        for segment in segments:
            worker_function(segment_path=segment,
                            extractor_function=extractor_function,
                            output_dir=output_dir,
                            matlab_segment_format=matlab_segment_format,
                            normalize_signal=normalize_signal,
                            stats_directory=stats_directory,
                            extractor_kwargs=extractor_kwargs,
                            naming_function=naming_function,
                            resample_frequency=resample_frequency,
                            subtract_channel_average=subtract_channel_average,
                            single_precision=single_precision)

    training_segments = [segment for segment in all_segments if '_test_' not in os.path.basename(segment)]
    for folder, folder_segments in itertools.groupby(
            training_segments,
            key=lambda segment: os.path.dirname(get_feature_path(segment, output_dir, extractor_function,
                                                                 extractor_kwargs, naming_function))):
        write_recordings(list(folder_segments), folder)


def write_recordings(segment_paths, output_dir):
    """
    Writes a table with the recording each training segment belongs to. An hour of recording is cut into six segments,
    numbered by their sequence. The segments of a recording are much alike, so they have to stay together when the data
    is split for validation.
    :param segment_paths: The sorted paths of the training segments of a subject.
    :param output_dir: The folder with the features of the subject.
    """
    rows = []
    previous_class, previous_sequence, recording = None, None, 0
    for segment_path in segment_paths:
        name = os.path.basename(segment_path)
        segment_class = name.split('_segment_')[0]
        sequence = sg.Segment(segment_path).get_sequence()
        # Some recordings aren't complete, so only the restart of the sequence shows where the next one begins
        if segment_class != previous_class or sequence <= previous_sequence:
            recording += 1
        rows.append([name, recording])
        previous_class, previous_sequence = segment_class, sequence

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, fu.RECORDINGS_FILE), 'w') as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(['segment', 'recording'])
        csv_writer.writerows(rows)


def worker_function(segment_path,
                    extractor_function,
                    output_dir,
                    matlab_segment_format=False,
                    normalize_signal=False,
                    stats_directory=sg.DEFAULT_STATS_GLOB,
                    extractor_kwargs=None,
                    naming_function=None,
                    resample_frequency=None,
                    subtract_channel_average=False,
                    single_precision=False):
    """
    Worker function for the feature extractor. Reads the segment from *segment_path* and uses it as the first
    argument to *extractor_function*.

    :param segment_path: A path to the segment file to work on.
    :param extractor_function: A function which accepts a segment object as its first positional argument.
    :param output_dir: The directory where the resulting features will be written to.
    :param matlab_segment_format: Toggles which class should be used to represent the segment. If True, a segment.Segment
    object is used, otherwise a segment.DFSegment object is used.
    :param normalize_signal: Whether to normalize the signal before performing the feature extraction
    :param stats_directory: Glob for the statistics CSV files produced by eeg-stats, used when normalizing
    :param extractor_kwargs: A dictionary of keyword arguments which will be sent to the extractor function as well as
    the naming function.
    :param naming_function: A function to use for generating the file name for this feature. It should accept a segment
    path and output dir as its first arguments. The extractor_kwargs dictionary will also be supplied as key-word
    arguments.
    :param resample_frequency: If this is not None, the segments will be resampled to this frequency.
    :param subtract_channel_average: See segment.load_segment.
    :param single_precision: See extract.
    :return: None. The features will be written to the file generated by *naming_function*,
             or *default_naming_function*.
    """

    eeg_logger.info("Starting worker for segment: {}".format(segment_path))

    if extractor_kwargs is None:
        extractor_kwargs = {}

    segment = sg.load_segment(segment_path,
                              matlab_segment_format=matlab_segment_format,
                              normalize_signal=normalize_signal,
                              stats_directory=stats_directory,
                              resample_frequency=resample_frequency,
                              subtract_channel_average=subtract_channel_average)

    features = extractor_function(segment, **extractor_kwargs)
    if single_precision:
        features = {frame: np.asarray(values, dtype='float32') for frame, values in features.items()}
    write_features(features, segment_path, extractor_function, output_dir, extractor_kwargs, naming_function)

    eeg_logger.info("Segment {} completed.".format(segment_path))


def write_features(features, segment_path, extractor_function, output_dir, extractor_kwargs, naming_function=None):
    """
    Creates the csv output files for the feature extraction

    :param features: The extracted features. Either a dict with the feature values of each frame, or a list with one
    dict per row, where the keys are the column names.
    :param segment_path: A path to the segment file for which the features were extracted.
    :param extractor_function: A function which accepts a segment object as its first positional argument.
    :param output_dir: The directory where the resulting features will be written to.
    :param extractor_kwargs: Keyword arguments for the extractor function
    :param naming_function: A function to use for generating the name of the feature file.
    :return: None. Creates the output csv files
    """
    csv_file_path = get_feature_path(segment_path, output_dir, extractor_function, extractor_kwargs, naming_function)

    # Several workers can get here at the same time, so the folder may already exist
    os.makedirs(os.path.dirname(csv_file_path), exist_ok=True)

    # Written under another name first, so that a run that is stopped doesn't leave half a file for ONLY_MISSING_FILES
    temporary_path = csv_file_path + '.part'
    with open(temporary_path, 'w') as csv_file:
        if isinstance(features, dict):
            csv_writer = csv.writer(csv_file)
            for _frame, feature_values in sorted(features.items()):
                csv_writer.writerow(feature_values)
        elif isinstance(features, list):
            csv_writer = csv.DictWriter(csv_file, fieldnames=features[0].keys(), delimiter='\t')
            csv_writer.writeheader()
            csv_writer.writerows(features)
    os.replace(temporary_path, csv_file_path)

    eeg_logger.info("Saved to {}.".format(csv_file_path))


def get_feature_path(segment_path, output_dir, extractor_function, extractor_kwargs, naming_function=None):
    """Returns the path of the feature file for a segment."""
    if naming_function is None:
        return default_naming_function(segment_path, output_dir, extractor_function)
    return naming_function(segment_path, output_dir, **extractor_kwargs)


def default_naming_function(segment_path, output_dir, extractor_function):
    """
    Creates the default names for the extracted feature csv files
    :param segment_path: The path to the segment being extracted
    :param output_dir: The directory where the resulting features will be written to.
    :param extractor_function: A function which accepts a segment object as its first positional argument.
    :return: A String containing the name of the feature file to be extracted
    """
    if fu.FileHelper.get_subject(output_dir) is None:
        subject = fu.FileHelper.get_subject(segment_path)
        output_dir = os.path.join(output_dir, subject)
    basename, ext = os.path.splitext(os.path.basename(segment_path))
    return os.path.join(output_dir, "{}_{}.csv".format(basename, extractor_function.__name__))
