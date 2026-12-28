import importlib
import pkgutil
import subprocess
import sys
from pathlib import Path

import pytest

import eeg_machine

MODULES = sorted(m.name for m in pkgutil.walk_packages(eeg_machine.__path__, prefix="eeg_machine."))
SCRIPTS = ["eeg-experiment", "eeg-features", "eeg-model", "eeg-stats", "eeg-submissions"]


def test_version_comes_from_metadata():
    assert eeg_machine.__version__ != "0.0.0"


@pytest.mark.parametrize("module", MODULES)
def test_module_imports(module):
    importlib.import_module(module)


@pytest.mark.parametrize("script", SCRIPTS)
def test_cli_help(script):
    executable = Path(sys.executable).parent / script
    result = subprocess.run([executable, "--help"], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout
