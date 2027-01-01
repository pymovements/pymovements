# Copyright (c) 2026-2027 The pymovements Project Authors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Test the hyperparameters and the registration of the GAN sample generator."""
import inspect
import math
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from pymovements.synthetic import GANSampleGenerator
from pymovements.synthetic import InputContractError
from pymovements.synthetic import SampleGeneratorRegistry

# The generator redefines the required sampling_rate field of its base class with a default,
# which pylint does not see, so it asks for the argument in every constructor call.
# pylint: disable=no-value-for-parameter

pytestmark = pytest.mark.filterwarnings(
    'ignore:Synthetic gaze generation is experimental:pymovements.ExperimentalWarning',
)


def test_import_pymovements_does_not_import_tensorflow():
    code = (
        'import sys\n'
        'import pymovements as pm\n'
        'pm.synthetic.GANSampleGenerator()\n'
        "print('tensorflow' in sys.modules)\n"
    )
    result = subprocess.run(
        [sys.executable, '-c', code], capture_output=True, text=True, check=True,
    )

    assert result.stdout.strip() == 'False'


@pytest.mark.parametrize(
    ('hyperparameters', 'expected'),
    [
        pytest.param({}, {}, id='defaults'),
        pytest.param(
            {'sampling_rate': 1000, 'weights': 'checkpoints'},
            {'weights': 'checkpoints'},
            id='int_sampling_rate_and_str_weights',
        ),
        pytest.param(
            {'weights': pathlib.Path('checkpoints')},
            {'weights': 'checkpoints'},
            id='path_weights_are_kept_as_str',
        ),
        pytest.param(
            {'saccade_candidates': np.int64(50), 'amplitude_tolerance': 1, 'max_attempts': 3},
            {'saccade_candidates': 50, 'amplitude_tolerance': 1.0, 'max_attempts': 3},
            id='numpy_and_int_search_hyperparameters',
        ),
    ],
)
def test_gan_sample_generator_returns(hyperparameters, expected):
    generator = GANSampleGenerator(**hyperparameters)

    defaults = {
        'sampling_rate': 1000.0, 'weights': None,
        'saccade_candidates': 1000, 'amplitude_tolerance': 0.1, 'max_attempts': 10,
    }
    assert generator.to_dict() == {**defaults, **expected}
    assert not any(isinstance(value, np.generic) for value in generator.to_dict().values())
    assert type(generator)(**generator.to_dict()) == generator


@pytest.mark.parametrize(
    ('hyperparameters', 'exception', 'msg_substrings'),
    [
        pytest.param(
            {'sampling_rate': 500.0}, InputContractError,
            ("generator 'gan': ", 'sampling_rate', '[1000.0]', '500.0'),
            id='other_sampling_rate_raises_input_contract_error',
        ),
        pytest.param(
            {'sampling_rate': math.nan}, ValueError, ('sampling_rate', 'finite', 'nan'),
            id='nan_sampling_rate_raises_value_error',
        ),
        pytest.param(
            {'weights': 5}, TypeError, ('weights', 'path', 'int'),
            id='int_weights_raise_type_error',
        ),
        pytest.param(
            {'saccade_candidates': 0}, ValueError, ('saccade_candidates', 'at least 1', '0'),
            id='no_saccade_candidates_raise_value_error',
        ),
        pytest.param(
            {'saccade_candidates': 10.0}, TypeError, ('saccade_candidates', 'integer', 'float'),
            id='float_saccade_candidates_raise_type_error',
        ),
        pytest.param(
            {'max_attempts': True}, TypeError, ('max_attempts', 'integer', 'bool'),
            id='bool_max_attempts_raise_type_error',
        ),
        pytest.param(
            {'max_attempts': -1}, ValueError, ('max_attempts', 'at least 1', '-1'),
            id='negative_max_attempts_raise_value_error',
        ),
        pytest.param(
            {'amplitude_tolerance': 0.0}, ValueError, ('amplitude_tolerance', 'greater than zero'),
            id='zero_amplitude_tolerance_raises_value_error',
        ),
        pytest.param(
            {'amplitude_tolerance': '0.1'}, TypeError, ('amplitude_tolerance', 'number', 'str'),
            id='string_amplitude_tolerance_raises_type_error',
        ),
        pytest.param(
            {'saccade_candiates': 5}, TypeError, ('GANSampleGenerator', "'saccade_candiates'"),
            id='misspelled_hyperparameter_raises_type_error',
        ),
    ],
)
def test_gan_sample_generator_raises_error(hyperparameters, exception, msg_substrings):
    with pytest.raises(exception) as excinfo:
        GANSampleGenerator(**hyperparameters)

    msg, = excinfo.value.args
    for msg_substring in msg_substrings:
        assert msg_substring in msg


def test_misspelled_run_parameter_raises_type_error(make_fixations, tmp_path):
    generator = GANSampleGenerator(weights=tmp_path)

    with pytest.raises(TypeError) as excinfo:
        generator.generate(evnets=make_fixations([100], [[0.0, 0.0]]), seed=1)

    msg, = excinfo.value.args
    for msg_substring in ('GANSampleGenerator.generate()', "'evnets'", "'events'"):
        assert msg_substring in msg


def test_sampling_rate_is_keyword_only():
    parameter = inspect.signature(GANSampleGenerator).parameters['sampling_rate']

    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY


def test_gan_sample_generator_is_registered():
    assert 'gan' in SampleGeneratorRegistry.names()
    assert SampleGeneratorRegistry.get('gan') is GANSampleGenerator
