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
"""Test the capability declaration of sample generators."""
import dataclasses
import math

import numpy as np
import pytest

from pymovements.synthetic import GANSampleGenerator
from pymovements.synthetic import GeometricalSampleGenerator
from pymovements.synthetic import SampleGeneratorCapabilities
from pymovements.synthetic import SignalRepresentation
from pymovements.synthetic import StatisticalSampleGenerator


@pytest.mark.parametrize(
    ('representation', 'value'),
    [
        pytest.param(SignalRepresentation.POSITION, 'position', id='position'),
        pytest.param(SignalRepresentation.VELOCITY_NORM, 'velocity_norm', id='velocity_norm'),
    ],
)
def test_signal_representation_has_value(representation, value):
    assert representation.value == value


def test_signal_representation_has_only_the_representations_in_use():
    assert [member.name for member in SignalRepresentation] == ['POSITION', 'VELOCITY_NORM']


@pytest.mark.parametrize(
    ('kwargs', 'expected'),
    [
        pytest.param(
            {
                'representation': SignalRepresentation.VELOCITY_NORM,
                'event_types': ['fixation', 'saccade', 'fixation'],
            },
            {
                'representation': SignalRepresentation.VELOCITY_NORM,
                'event_types': frozenset({'fixation', 'saccade'}),
                'sampling_rates': None,
                'gaps': True,
            },
            id='defaults_with_event_types_as_a_list',
        ),
        pytest.param(
            {
                'representation': SignalRepresentation.POSITION,
                'event_types': ('fixation',),
                'sampling_rates': (1000, 500.0),
                'gaps': False,
            },
            {
                'representation': SignalRepresentation.POSITION,
                'event_types': frozenset({'fixation'}),
                'sampling_rates': frozenset({1000.0, 500.0}),
                'gaps': False,
            },
            id='every_field',
        ),
        pytest.param(
            {
                'representation': SignalRepresentation.POSITION,
                'event_types': frozenset({'saccade'}),
                'sampling_rates': [np.int64(1000), np.float64(250.0)],
            },
            {
                'representation': SignalRepresentation.POSITION,
                'event_types': frozenset({'saccade'}),
                'sampling_rates': frozenset({1000.0, 250.0}),
                'gaps': True,
            },
            id='numpy_sampling_rates',
        ),
    ],
)
def test_sample_generator_capabilities_returns(kwargs, expected):
    capabilities = SampleGeneratorCapabilities(**kwargs)

    assert dataclasses.asdict(capabilities) == expected


def test_sample_generator_capabilities_stores_sampling_rates_as_plain_floats():
    capabilities = SampleGeneratorCapabilities(
        representation=SignalRepresentation.POSITION,
        event_types=('fixation',),
        sampling_rates=(np.int64(1000), np.float32(250.0)),
    )

    assert {type(rate) for rate in capabilities.sampling_rates} == {float}


@pytest.mark.parametrize(
    ('kwargs', 'exception', 'msg_substrings'),
    [
        pytest.param(
            {'representation': 'position'},
            TypeError,
            ('representation', 'SignalRepresentation', 'str', "'position'"),
            id='string_representation_raises_type_error',
        ),
        pytest.param(
            {'event_types': 'fixation'},
            TypeError,
            ('event_types', 'collection', 'str', "'fixation'"),
            id='string_event_types_raises_type_error',
        ),
        pytest.param(
            {'event_types': None},
            TypeError,
            ('event_types', 'collection', 'NoneType'),
            id='none_event_types_raises_type_error',
        ),
        pytest.param(
            {'event_types': ('fixation', 1)},
            TypeError,
            ('event_types', 'names', 'int', '1'),
            id='event_type_that_is_no_string_raises_type_error',
        ),
        pytest.param(
            {'event_types': ()},
            ValueError,
            ('event_types', 'empty'),
            id='empty_event_types_raises_value_error',
        ),
        pytest.param(
            {'sampling_rates': 1000},
            TypeError,
            ('sampling_rates', 'collection', 'None', 'int', '1000'),
            id='single_sampling_rate_raises_type_error',
        ),
        pytest.param(
            {'sampling_rates': ()},
            ValueError,
            ('sampling_rates', 'empty', 'None', 'any sampling rate'),
            id='empty_sampling_rates_raises_value_error',
        ),
        pytest.param(
            {'sampling_rates': (1000, 0)},
            ValueError,
            ('sampling_rates', 'greater than zero', '0.0'),
            id='zero_sampling_rate_raises_value_error',
        ),
        pytest.param(
            {'sampling_rates': (-250.0,)},
            ValueError,
            ('sampling_rates', 'greater than zero', '-250.0'),
            id='negative_sampling_rate_raises_value_error',
        ),
        pytest.param(
            {'sampling_rates': (math.inf,)},
            ValueError,
            ('sampling_rates', 'finite', 'inf'),
            id='infinite_sampling_rate_raises_value_error',
        ),
        pytest.param(
            {'sampling_rates': (math.nan,)},
            ValueError,
            ('sampling_rates', 'finite', 'nan'),
            id='nan_sampling_rate_raises_value_error',
        ),
        pytest.param(
            {'sampling_rates': ('1000',)},
            TypeError,
            ('sampling_rates', 'number', 'str'),
            id='string_sampling_rate_raises_type_error',
        ),
        pytest.param(
            {'sampling_rates': (True,)},
            TypeError,
            ('sampling_rates', 'number', 'bool'),
            id='bool_sampling_rate_raises_type_error',
        ),
        pytest.param(
            {'gaps': 1},
            TypeError,
            ('gaps', 'bool', 'int', '1'),
            id='gaps_that_is_no_bool_raises_type_error',
        ),
    ],
)
def test_sample_generator_capabilities_raises_error(kwargs, exception, msg_substrings):
    declaration = {
        'representation': SignalRepresentation.POSITION,
        'event_types': ('fixation',),
        **kwargs,
    }

    with pytest.raises(exception) as excinfo:
        SampleGeneratorCapabilities(**declaration)

    msg, = excinfo.value.args
    for msg_substring in msg_substrings:
        assert msg_substring in msg


def test_sample_generator_capabilities_is_immutable():
    capabilities = SampleGeneratorCapabilities(
        representation=SignalRepresentation.POSITION,
        event_types=('fixation',),
    )

    with pytest.raises(dataclasses.FrozenInstanceError) as excinfo:
        capabilities.gaps = False

    msg, = excinfo.value.args
    assert "'gaps'" in msg


@pytest.mark.parametrize(
    ('generator_class', 'expected'),
    [
        pytest.param(
            StatisticalSampleGenerator,
            {
                'representation': SignalRepresentation.VELOCITY_NORM,
                'event_types': frozenset({'fixation', 'saccade', 'smooth_pursuit'}),
                'sampling_rates': None,
                'gaps': False,
            },
            id='statistical',
        ),
        pytest.param(
            GeometricalSampleGenerator,
            {
                'representation': SignalRepresentation.POSITION,
                'event_types': frozenset({'fixation', 'saccade'}),
                'sampling_rates': None,
                'gaps': True,
            },
            id='geometrical',
        ),
        pytest.param(
            GANSampleGenerator,
            {
                'representation': SignalRepresentation.POSITION,
                'event_types': frozenset({'fixation', 'saccade'}),
                'sampling_rates': frozenset({1000.0}),
                'gaps': True,
            },
            id='gan',
        ),
    ],
)
def test_generator_declares_its_capabilities(generator_class, expected):
    assert dataclasses.asdict(generator_class.capabilities) == expected
