import argparse

import pytest

from eeg_machine.cli.model import fix_model_params, parse_random_state


def test_model_params_accepts_dict_literal():
    assert fix_model_params("{'C': 1.0, 'penalty': 'l2'}") == {"C": 1.0, "penalty": "l2"}


@pytest.mark.parametrize("value", ["[1, 2]", "42", "'C'"])
def test_model_params_rejects_non_dict(value):
    with pytest.raises(ValueError):
        fix_model_params(value)


@pytest.mark.parametrize("value", ["__import__('os').system('true')", "{'C': open('x')}"])
def test_model_params_never_evaluates_code(value):
    with pytest.raises(ValueError):
        fix_model_params(value)


@pytest.mark.parametrize(("value", "expected"), [("42", 42), ("None", None), (None, None)])
def test_random_state(value, expected):
    assert parse_random_state(value) == expected


def test_random_state_rejects_garbage():
    with pytest.raises(argparse.ArgumentTypeError):
        parse_random_state("not-a-number")
