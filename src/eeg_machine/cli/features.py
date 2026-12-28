"""
Module for running the feature extraction.
"""

# Built-in/Generic Imports
import datetime
import logging
import os

# Own
from eeg_machine import setup_logging
from eeg_machine.datasets import segment as sg
from eeg_machine.features import (bands, cross_correlate, feature_extractor, fft, log_power, minute, relations,
                                  signal_descriptors, wavelets)
from eeg_machine.util import file_utils as fu
from eeg_machine.util import settings_util as su

# These cut each frame into windows of WINDOW_SIZE seconds
WINDOW_FEATURES = {'fft': fft, 'xcorr': cross_correlate, 'wavelets': wavelets, 'bands': bands}

# These always use a whole minute or the whole clip of the signal, without normalization
FRAME_FEATURES = {'minute': minute.extract_minute_features_for_segment,
                  'whole_clip': minute.extract_clip_features_for_segment,
                  'signal_descriptors': signal_descriptors.extract_signal_descriptors_for_segment,
                  'slow_loud_fast': signal_descriptors.extract_slow_loud_fast_features_for_segment,
                  'log_power': log_power.extract_log_power_features_for_segment,
                  'memory': relations.extract_memory_features_for_segment,
                  'spikes': relations.extract_spike_features_for_segment,
                  'lags': relations.extract_lag_features_for_segment,
                  'coupling': relations.extract_coupling_features_for_segment}

# For the settings that a file leaves out
DEFAULTS = {'STATS_FILES': sg.DEFAULT_STATS_GLOB, 'MATLAB_SEGMENT_FORMAT': True, 'LOG_PATH': fu.LOG_DIR, 'LOG_LEVEL': 20,
            'SAMPLE_SIZE': None, 'WORKERS': 1, 'ONLY_MISSING_FILES': True}
FEATURE_DEFAULTS = {'WINDOW_SIZE': 5.0, 'FRAME_LENGTH': 12, 'RESAMPLE_FREQUENCY': None, 'NORMALIZE_SIGNAL': False,
                    'SUBTRACT_CHANNEL_AVERAGE': False, 'SINGLE_PRECISION': False}


def extract_features(settings):
    """
    Extract features based on the dictionary *settings*. The type of features extracted depends on the key
    'FEATURE_TYPE'. It should be one of WINDOW_FEATURES and FRAME_FEATURES, a list of them, or 'combined' for fft, xcorr
    and wavelets.

    :param settings: A dictionary with settings. Usually created from a json file, see
                     configs/feature_settings.example.json. DEFAULTS and FEATURE_DEFAULTS are used for missing ones.
    :return: None. The features will be saved as csv files in the directory given by the key 'FEATURE_PATH' in the
             settings dictionary, in one folder per feature type. If the windows of fft or bands aren't 5 s long,
             their length is added to the name of the folder, like in 'fft_20s'.
    """
    settings = DEFAULTS | settings
    feature_settings = FEATURE_DEFAULTS | settings['FEATURE_SETTINGS']
    window_size = feature_settings['WINDOW_SIZE']

    eeg_logger = logging.getLogger('eeg_machine.main')
    eeg_logger.info("Starting extract_features with the following arguments:")
    for s, v in settings.items():
        eeg_logger.info("\t{} = {}".format(s, v))

    feature_types = settings['FEATURE_TYPE']
    if feature_types == 'combined':
        feature_types = ['fft', 'xcorr', 'wavelets']
    elif isinstance(feature_types, str):
        feature_types = [feature_types]
    known = [*WINDOW_FEATURES, *FRAME_FEATURES]
    for feature_type in feature_types:
        if feature_type not in known:
            raise ValueError("Unknown FEATURE_TYPE {!r}, use combined or some of {}"
                             .format(feature_type, ', '.join(known)))

    common = dict(workers=settings['WORKERS'],
                  sample_size=settings['SAMPLE_SIZE'],
                  only_missing_files=settings['ONLY_MISSING_FILES'],
                  resample_frequency=feature_settings['RESAMPLE_FREQUENCY'],
                  subtract_channel_average=feature_settings['SUBTRACT_CHANNEL_AVERAGE'])

    for feature_type in feature_types:
        output_dir = os.path.join(settings['FEATURE_PATH'], feature_type)
        if feature_type in FRAME_FEATURES:
            feature_extractor.extract(settings['TRAIN_DATA_PATH'], FRAME_FEATURES[feature_type], output_dir,
                                      matlab_segment_format=settings['MATLAB_SEGMENT_FORMAT'],
                                      single_precision=feature_settings['SINGLE_PRECISION'], **common)
            continue

        window_settings = dict(window_size=window_size, normalize_signal=feature_settings['NORMALIZE_SIGNAL'],
                               stats_glob=settings['STATS_FILES'])
        if feature_type != 'xcorr':
            window_settings.update(matlab_segment_format=settings['MATLAB_SEGMENT_FORMAT'],
                                   feature_length_seconds=window_size * feature_settings['FRAME_LENGTH'])
        if feature_type in ('fft', 'bands'):
            window_settings.update(single_precision=feature_settings['SINGLE_PRECISION'])
            if window_size != 5:
                output_dir += '_{:g}s'.format(window_size)
        WINDOW_FEATURES[feature_type].extract_features(settings['TRAIN_DATA_PATH'], output_dir, **window_settings,
                                                       **common)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Extracts the features configured in a settings file")
    parser.add_argument("settings", help="Path to the settings json file")

    args = parser.parse_args()

    settings = DEFAULTS | su.get_settings(args.settings)

    timestamp = datetime.datetime.now().replace(microsecond=0).isoformat()

    setup_logging('eeg-features', timestamp, settings['LOG_LEVEL'], settings['LOG_PATH'])
    eeg_logger = logging.getLogger('eeg_machine.main')

    eeg_logger.info("Extracting Features")
    extract_features(settings)


if __name__ == '__main__':
    main()
