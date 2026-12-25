"""
Module holding some utilities for doing file related stuff
"""

# General
import os.path
import re
import json
import glob

from collections import defaultdict

OUTPUT_DIR = 'output'  # Everything the pipeline writes goes here by default, relative to the current directory
LOG_DIR = os.path.join(OUTPUT_DIR, 'logs')
RECORDINGS_FILE = 'recordings.csv'  # In each feature folder, tells which recording every training segment is from
TEST_SEGMENT_NAMES_FILE = os.path.join(OUTPUT_DIR, 'test_segment_names.json')
SUBJECTS = ('Dog_1', 'Dog_2', 'Dog_3', 'Dog_4', 'Dog_5', 'Patient_1', 'Patient_2')


class FileHelper:
    """Helper functions for finding the files and folders of the subjects."""

    @staticmethod
    def get_subject(string):
        """
        Extracts the subject string from the given string. The string must contain a substring matching a canonical
        folder name.

        :param string: The string to match subject name in.
        :return: The subject name if it is exists in the string. None if no match is found.
        """
        subject_pattern = r".*(Patient_[12]|Dog_[1-5]).*"
        subject = re.match(subject_pattern, string)
        if subject is not None:
            return subject.group(1)
        else:
            return None

    @staticmethod
    def expand_paths(file_names):
        """
        Goes through the list of *file_names* and expands any directory to all the files below it.

        :param file_names: A list of paths to expand. If any path is a directory, it will be replaced in the list with
        the contents of the directory.
        :return: A list of files.
        """

        new_files = []
        for fn in file_names:
            if os.path.isdir(fn):
                for dir_path, _, sub_file_names in os.walk(fn):
                    new_files.extend([os.path.join(dir_path, filename)
                                      for filename in sub_file_names])
            elif os.path.isfile(fn):
                new_files.append(fn)
        return new_files

    @staticmethod
    def expand_folders(feature_folders, canonical_folders=SUBJECTS):
        """
        Goes through the list of *feature_folders* and replaces any directory which contains the canonical subject
        folders with the path to those folders. Folders not containing any canonical feature folder is left as is.
        :param feature_folders: The list of folders to expand.
        :param canonical_folders: The list of canonical folder names to look for in the feature folders.
        :return: A list of paths where any folder in the original feature folders list containing canonical folders has
                 been replaced with the path to those folders.
        """
        canonical_folders = set(canonical_folders)
        new_folders = []
        for folder in feature_folders:
            sub_folders = set([sf for sf in os.listdir(folder) if os.path.isdir(os.path.join(folder, sf))])

            common_folders = sub_folders & canonical_folders
            if common_folders:
                new_folders.extend([os.path.join(folder, common)
                                    for common
                                    in common_folders])
            else:
                new_folders.append(folder)
        return new_folders

    @staticmethod
    def group_folders(feature_folders):
        """
        Groups the feature folder per subject. Returns a dictionary with subject to
        feature folders lists. If the subject of any of the folders can't be found,
        it will be excluded from the grouping.
        :param feature_folders: The list of folders paths to group.
        :return: A dictionary of subject to folder list mappings.
        """

        grouped_folders = defaultdict(list)
        for feature_folder in feature_folders:
            subject = FileHelper.get_subject(feature_folder)
            if subject is not None:
                grouped_folders[subject].append(feature_folder)
        return grouped_folders

    @staticmethod
    def generate_test_segment_names(name_file=TEST_SEGMENT_NAMES_FILE):
        """
        Generates a json file containing all the canonical test file names. The file is saved to the path denoted by
        the module constant TEST_SEGMENT_NAMES_FILE.

        :param name_file: A path to a file containing segment names.
        :return: A set of all canonical test segment names.
        """
        import subprocess
        filenames = subprocess.check_output(['find', 'data/', '-name', '*test*.mat']).split()
        decoded = [os.path.basename(name.decode()) for name in filenames]
        matched_names = [re.match(r'([DP][a-z]*_[1-5]_[a-z]*_segment_[0-9]{4}).*', name) for name in decoded]
        only_matches = [match.group(1) for match in matched_names if match]
        only_matches.sort()
        formatted_names = ["{}.mat".format(name) for name in only_matches]
        with open(name_file, 'w') as fp:
            json.dump(formatted_names, fp, indent=4, separators=(',', ': '))
        return set(formatted_names)

    @staticmethod
    def load_test_segment_names(name_file=TEST_SEGMENT_NAMES_FILE):
        """Loads the test segment names as a set of names.
        :param name_file: The file with names to load.
        :return: A set of test segment names, or None if the file doesn't exist. """
        if not os.path.exists(name_file):
            return None
        with open(name_file, 'r') as fp:
            return set(json.load(fp))


def get_feature_set_folder(feature_folder):
    """
    Returns the last two parts of the path of a feature folder, for example 'hills/Dog_1' for
    'output/features/hills/Dog_1'. The cache, models and scores of the features are kept in folders with this name.
    """
    parent, subject = os.path.split(os.path.abspath(feature_folder))
    return os.path.join(os.path.basename(parent), subject)


def create_path(p):
    """
    Creates the given folders if they don't exist.
    :param p: A path or a list of paths.
    """
    for path in p if isinstance(p, list) else [p]:
        try:
            os.makedirs(path, exist_ok=True)
        except OSError as e:
            print('Can\'t create path {}: {}'.format(path, e))


def generate_filename(prefix, suffix, components=None, optional_components=None, sep='-', timestamp=None):
    """
    Generates a filename given the arguments.

    :param prefix: A string giving the prefix of the generated filename.
    :param suffix: A string giving the suffix of the generated filename, usually includes the file extension.
    :param components: A list of strings which should be included in the filename.
    :param optional_components: A dictionary of string keys to boolean values. If a value is True, that string key will
                                be included in the filename.
    :param sep: The separator to use between the prefix, components, optional components and timestamp.
    :param timestamp: A timestamp to include as the last name component before the suffix.
    :return: A string with the given file name parts joined together.
    """

    if components is None:
        components = []

    name_components = [prefix]
    if timestamp is not None:
        name_components.append(timestamp)

    name_components += components

    if optional_components is not None:
        for optional_component, value in optional_components.items():
            if value:
                name_components.append("_".join((optional_component, str(value))))

    return sep.join(name_components) + suffix


def find_grouped_feature_files(feature_folders, class_name, file_pattern="*segment*.csv"):
    """
    Collects multiple feature files from *feature_folders* matching *class_name* and *file_pattern* and groups them
    based on the original segment name. The difference from *find_feature_files* is that this version can find multiple
    features for every original segment.

    :param feature_folders: A list of feature folder to search for files in.
    :param class_name: The class name of files to find, usually one of {'interictal', 'preictal', 'test'}.
    :param file_pattern: A unix shell style glob pattern to match the files in the feature folder.
    :return: A list of dictionaries, each dictionary corresponding to one original segment. The dictionaries has the
             keys 'segment' and 'files'. 'segment' is the original segment name and 'files' is a list of paths
             the feature files for this segment.
    """

    segments = defaultdict(list)
    for feature_folder in feature_folders:
        # First we locate the files with the canonical segment they
        # are derived from, using the usual find_feature_files
        feature_file_dicts = find_feature_files(feature_folder, class_name, file_pattern=file_pattern)

        # feature_file_dicts is a list of dictionaries, containing a
        # segment name key and a files key, we group this into our
        # segments dictionary
        for feature_file_dict in feature_file_dicts:
            segment = feature_file_dict['segment']
            filename = feature_file_dict['files']
            segments[segment].append(filename)

    return [dict(segment=segment, files=files)
            for segment, files
            in sorted(segments.items())]


def find_feature_files(feature_folder, class_name, file_pattern="*segment*.csv"):
    """
    Collects the files from *feature_folder* matching *class_name* and *file_pattern*.
    :param feature_folder: The folder to search for files in.
    :param class_name: The class name of files to find, usually one of {'interictal', 'preictal', 'test'}.
    :param file_pattern: A unix shell style glob pattern to match the files in the feature folder.
    :return: A list of dictionaries, each dictionary corresponding to one original segment. The dictionaries has the
             keys 'segment' and 'files'. 'segment' is the original segment name and 'files' is the path to the feature
             file for this segment.
    """

    full_pattern = "*{}*{}".format(class_name, file_pattern)
    glob_pattern = os.path.join(feature_folder, full_pattern)
    files = glob.glob(glob_pattern)
    return [{'segment': get_segment_name(filename), 'files': filename}
            for filename in sorted(files)]


def get_segment_name(name):
    """
    Returns the name of the original .mat segment file the name is based on, using a regular expression.

    :param name: A string to canonicalize.
    :return: Either the canonical name of the given string, or if no match is found the original string *name*.
    """

    pattern = r"([DP][a-z]*_[1-5]_[a-z]*_segment_[0-9]{4}).*"
    basename = os.path.basename(name)  # Remove any directories from the name
    match = re.match(pattern, basename)
    if match is None:
        return name
    else:
        return match.group(1) + '.mat'
