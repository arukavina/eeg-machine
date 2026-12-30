"""Names of files and folders."""

import os.path
import re
import glob

OUTPUT_DIR = 'output'  # For everything the pipeline writes, relative to the current directory
LOG_DIR = os.path.join(OUTPUT_DIR, 'logs')
RECORDINGS_FILE = 'recordings.csv'  # In each feature folder, the recording that every training segment is from
SUBJECTS = ('Dog_1', 'Dog_2', 'Dog_3', 'Dog_4', 'Dog_5', 'Patient_1', 'Patient_2')


class FileHelper:
    @staticmethod
    def get_subject(string):
        """The name of the subject in a path, for example 'Dog_1', or None if it has none."""
        subject_pattern = r".*(Patient_[12]|Dog_[1-5]).*"
        subject = re.match(subject_pattern, string)
        if subject is not None:
            return subject.group(1)
        else:
            return None

    @staticmethod
    def expand_paths(file_names):
        """Replaces the folders in a list of paths by all the files below them."""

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
    """Creates a folder, or each folder of a list."""
    for path in p if isinstance(p, list) else [p]:
        try:
            os.makedirs(path, exist_ok=True)
        except OSError as e:
            print('Can\'t create path {}: {}'.format(path, e))


def generate_filename(prefix, suffix, components=None, sep='-', timestamp=None):
    """
    Joins the parts of a file name: the prefix, the timestamp and the components, with *sep* between them, and then the
    suffix.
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
    Finds the feature files of a class.
    :param class_name: 'interictal', 'preictal' or 'test'.
    :return: A list of dictionaries with the name of the 'segment' and the path of its file in 'files', sorted by path.
    """

    full_pattern = "*{}*{}".format(class_name, file_pattern)
    glob_pattern = os.path.join(feature_folder, full_pattern)
    files = glob.glob(glob_pattern)
    return [{'segment': get_segment_name(filename), 'files': filename}
            for filename in sorted(files)]


def get_segment_name(name):
    """The name of the .mat file that a feature file was made from, or *name* itself if it doesn't contain one."""

    pattern = r"([DP][a-z]*_[1-5]_[a-z]*_segment_[0-9]{4}).*"
    basename = os.path.basename(name)
    match = re.match(pattern, basename)
    if match is None:
        return name
    else:
        return match.group(1) + '.mat'
