"""Extracts features from many segments, in several processes."""

import csv
import functools
import itertools
import multiprocessing
import os.path
import random
import logging

import numpy as np

from eeg_machine import worker_init
from eeg_machine.datasets import segment as sg
from eeg_machine.util import file_utils as fu

eeg_logger = logging.getLogger(__name__)


def extract(segment_paths,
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
    Extracts the features of each segment to a csv file.
    :param segment_paths: A list of .mat files, or of folders with such files.
    :param extractor_function: A function that takes a segment and returns its features, see write_features.
    :param output_dir: The features go into a folder per subject below this one.
    :param matlab_segment_format, normalize_signal, stats_directory, resample_frequency, subtract_channel_average: See
           segment.load_segment.
    :param workers: The number of processes.
    :param naming_function: Returns the path of a feature file. It gets the path of the segment, *output_dir* and the
                            *extractor_kwargs*. By default the name of the extractor function is part of the file name.
    :param sample_size: Only use this many segments.
    :param only_missing_files: Skip the segments that have a feature file already, to continue after an interruption.
    :param single_precision: Round the features to float32, which halves the size of the files. The models use that
                             precision anyway. Only for extractors that return a dictionary.
    :param queue: The queue from setup_logging, so that the workers write to the same log.
    :param extractor_kwargs: More arguments for *extractor_function*.
    """
    eeg_logger.info("Starting Feature Extraction")

    segments = [segment_path
                for segment_path
                in sorted(fu.FileHelper.expand_paths(segment_paths))
                if segment_path.endswith('.mat')]

    all_segments = segments

    if sample_size is not None:
        if sample_size > len(segments):
            raise ValueError("The sample size {} is larger than the number of segments, {}"
                             .format(sample_size, len(segments)))
        # Always pick the same segments, so that every feature type covers the same ones
        segments = random.Random(0).sample(segments, sample_size)

    if only_missing_files:
        segments = [segment for segment in segments
                    if not os.path.exists(get_feature_path(segment, output_dir, extractor_function,
                                                           extractor_kwargs, naming_function))]

    work = functools.partial(worker_function,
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
    if workers > 1:
        with multiprocessing.Pool(workers, initializer=worker_init, initargs=[queue]) as pool:
            # An error in a worker is raised here
            for done, _ in enumerate(pool.imap_unordered(work, segments), start=1):
                eeg_logger.info("{} of {} segments done".format(done, len(segments)))
    else:
        for segment in segments:
            work(segment)

    training_segments = [segment for segment in all_segments if '_test_' not in os.path.basename(segment)]
    for folder, folder_segments in itertools.groupby(
            training_segments,
            key=lambda segment: os.path.dirname(get_feature_path(segment, output_dir, extractor_function,
                                                                 extractor_kwargs, naming_function))):
        write_recordings(list(folder_segments), folder)


@functools.lru_cache(maxsize=None)
def read_sequence(segment_path):
    """
    The place of a training segment in its hour of recording, from 1 to 6. It's kept in memory, because every feature
    type needs it and the whole file has to be loaded for it.
    """
    return sg.Segment(segment_path).get_sequence()


def write_recordings(segment_paths, output_dir):
    """
    Writes a table with the recording that each training segment is from. An hour of recording is cut into six segments,
    which are numbered by their sequence. They are much alike, so validation has to keep them together.
    :param segment_paths: The training segments of a subject, sorted.
    """
    rows = [['segment', 'recording']]
    previous_class, previous_sequence, recording = None, None, 0
    for segment_path in segment_paths:
        name = os.path.basename(segment_path)
        segment_class = name.split('_segment_')[0]
        sequence = read_sequence(segment_path)
        # Some recordings aren't complete, so only the restart of the sequence shows where the next one begins
        if segment_class != previous_class or sequence <= previous_sequence:
            recording += 1
        rows.append([name, str(recording)])
        previous_class, previous_sequence = segment_class, sequence

    path = os.path.join(output_dir, fu.RECORDINGS_FILE)
    if os.path.exists(path):
        with open(path) as csv_file:
            if list(csv.reader(csv_file)) == rows:
                return  # eeg-model trains everything again if a file in this folder has a new date
    os.makedirs(output_dir, exist_ok=True)
    with open(path, 'w') as csv_file:
        csv.writer(csv_file).writerows(rows)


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
    """Extracts the features of one segment. See extract for the arguments."""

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
    Writes the features of a segment to a csv file.
    :param features: A dictionary from the number of each frame to its features, or a list with a dictionary per row,
                     from the names of the columns to the values.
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
    """The path of the feature file of a segment."""
    if naming_function is None:
        return default_naming_function(segment_path, output_dir, extractor_function)
    return naming_function(segment_path, output_dir, **extractor_kwargs)


def default_naming_function(segment_path, output_dir, extractor_function):
    """The path with the name of the extractor function. A folder for the subject is added if *output_dir* has none."""
    if fu.FileHelper.get_subject(output_dir) is None:
        subject = fu.FileHelper.get_subject(segment_path)
        output_dir = os.path.join(output_dir, subject)
    basename, ext = os.path.splitext(os.path.basename(segment_path))
    return os.path.join(output_dir, "{}_{}.csv".format(basename, extractor_function.__name__))
