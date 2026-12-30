"""
Module holding some utilities for doing file related stuff
"""

# General
import os.path
import re
import glob

OUTPUT_DIR = 'output'  # Everything the pipeline writes goes here by default, relative to the current directory
LOG_DIR = os.path.join(OUTPUT_DIR, 'logs')
RECORDINGS_FILE = 'recordings.csv'  # In each feature folder, tells which recording every training segment is from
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


def generate_filename(prefix, suffix, components=None, sep='-', timestamp=None):
    """
    Generates a filename given the arguments.

    :param prefix: A string giving the prefix of the generated filename.
    :param suffix: A string giving the suffix of the generated filename, usually includes the file extension.
    :param components: A list of strings which should be included in the filename.
    :param sep: The separator to use between the prefix, components and timestamp.
    :param timestamp: A timestamp to include as the last name component before the suffix.
    :return: A string with the given file name parts joined together.
    """

    if components is None:
        components = []

    name_components = [prefix]
    if timestamp is not None:
        name_components.append(timestamp)

    name_components += components

    return sep.join(name_components) + suffix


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
