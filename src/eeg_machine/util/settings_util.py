"""Reads settings from json files."""

import json
import os.path

from eeg_machine.util import file_utils as fu


def create_paths_if_necessary(settings):
    """Creates the folders of every setting whose key contains 'path'."""
    for key, setting in settings.items():
        if 'path' in key.lower():
            fu.create_path(setting)


def fix_settings(settings, root_dir):
    """Makes the settings whose key contains 'path' relative to *root_dir*."""
    fixed_settings = {}
    for key, setting in settings.items():
        if 'path' in key.lower():
            if isinstance(setting, str):
                setting = os.path.join(root_dir, setting)
            elif isinstance(setting, list):
                setting = [os.path.join(root_dir, path) for path in setting]
        fixed_settings[key] = setting
    return fixed_settings


def get_settings(settings_path):
    """Reads a json file. Its paths are relative to the folder of the file, and are created if they don't exist."""
    with open(settings_path) as settings_fp:
        settings = json.load(settings_fp)
    root_dir = os.path.dirname(settings_path)
    fixed_settings = fix_settings(settings, root_dir)

    create_paths_if_necessary(fixed_settings)

    return fixed_settings
