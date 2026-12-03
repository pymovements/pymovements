# Copyright (c) 2022-2026 The pymovements Project Authors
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
"""Test all functions in pymovements.events.microsaccades."""
import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from pymovements import Events
from pymovements.events import microsaccades
from pymovements.events.detection.microsaccades import compute_threshold
from pymovements.synthetic import step_function


@pytest.mark.parametrize(
    ('kwargs', 'expected_error', 'expected_message'),
    [
        pytest.param(
            {
                'sampling_rate': 1000,
                'velocities': pl.zeros(100, dtype=pl.Int64, eager=True),
                'threshold': 1.,
            },
            TypeError,
            'velocities dtype must be List but is Int64',
            id='velocities_1d_raises_value_error',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'velocities': pl.repeat((1, 2, 3), 100, eager=True),
                'threshold': 1.,
            },
            ValueError,
            r'velocities must be 2D list but list lengths are: \[3\]',
            id='velocities_3d_raises_value_error',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'velocities': pl.Series([[1], [1, 2], [1, 2, 3]]),
                'threshold': 1.,
            },
            ValueError,
            r'velocities must be 2D list but list lengths are: \[1, 2, 3\]',
            id='pixels_varying_dimensions_columns_raises_value_error',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'velocities': np.zeros(shape=(10, 2)),
                'threshold': (1, 1, 1),
            },
            ValueError,
            'threshold must be either string or two-dimensional',
            id='non_2d_tuple_threshold_raise_value_error',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'velocities': np.random.uniform(size=(10, 2)),
                'threshold': (0, 100),
            },
            ValueError,
            'threshold does not provide enough variance as required by min_threshold',
            id='low_variance_yaw_threshold_raise_runtime_error',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'velocities': np.random.uniform(size=(10, 2)),
                'threshold': (100, 0),
            },
            ValueError,
            'threshold does not provide enough variance as required by min_threshold',
            id='low_variance_pitch_threshold_raise_runtime_error',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'velocities': pl.repeat((1, 2), 100, eager=True),
                'threshold': 1.0,
                'timesteps': pl.repeat('b', 10, eager=True),
            },
            TypeError,
            r'timesteps dtype must be float or int but is String',
            id='timesteps_str_raises_type_error',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'velocities': pl.repeat((1, 2), 10, eager=True),
                'threshold': 1.0,
                'timesteps': [0, 1, 2, 3, 4, 9, 8, 7, 6, 5],
            },
            ValueError,
            r'timesteps must be in ascending order',
            id='timesteps_not_ascending_raises_value_error',
        ),
    ],
)
def test_microsaccades_raises_error(kwargs, expected_error, expected_message):
    with pytest.raises(expected_error, match=expected_message):
        microsaccades(**kwargs)


@pytest.mark.parametrize(
    ('kwargs', 'expected'),
    [
        pytest.param(
            {
                'sampling_rate': 1000,
                'velocities': pl.from_numpy(
                    step_function(
                        length=100,
                        steps=[40, 50],
                        values=[(9, 9), (0, 0)],
                        start_value=(0, 0),
                    ),
                    schema=['x', 'y'],
                ).select(pl.concat_list(['x', 'y']).alias('position'))['position'],
                'threshold': 10,
            },
            Events(),
            id='two_steps_one_saccade_high_threshold_no_events',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'velocities': step_function(
                    length=100,
                    steps=[40, 50],
                    values=[(9, 9), (0, 0)],
                    start_value=(0, 0),
                ),
                'threshold': 10,
            },
            Events(),
            id='two_steps_one_saccade_high_threshold_no_events_numpy',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'velocities': pl.from_numpy(
                    step_function(
                        length=100,
                        steps=[40, 50],
                        values=[(9, 9), (0, 0)],
                        start_value=(0, 0),
                    ),
                    schema=['x', 'y'],
                ).select(pl.concat_list(['x', 'y']).alias('position'))['position'],
                'threshold': 1e-5,
            },
            Events(
                name='saccade',
                onsets=[40],
                durations=[10],
                sampling_rate=1000,
            ),
            id='two_steps_one_saccade',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'velocities': step_function(
                    length=100,
                    steps=[40, 50],
                    values=[(9, 9), (0, 0)],
                    start_value=(0, 0),
                ),
                'threshold': 1e-5,
            },
            Events(
                name='saccade',
                onsets=[40],
                durations=[10],
                sampling_rate=1000,
            ),
            id='two_steps_one_saccade_numpy',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'velocities': pl.from_numpy(
                    step_function(
                        length=100,
                        steps=[40, 50],
                        values=[(9, 9), (0, 0)],
                        start_value=(0, 0),
                    ),
                    schema=['x', 'y'],
                ).select(pl.concat_list(['x', 'y']).alias('position'))['position'],
                'threshold': 1e-5,
                'name': 'custom_saccade',
            },
            Events(
                name='custom_saccade',
                onsets=[40],
                durations=[10],
                sampling_rate=1000,
            ),
            id='two_steps_one_saccade_custom_name',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'velocities': step_function(
                    length=100,
                    steps=[40, 50],
                    values=[(9, 9), (0, 0)],
                    start_value=(0, 0),
                ),
                'threshold': 1e-5,
                'name': 'custom_saccade',
            },
            Events(
                name='custom_saccade',
                onsets=[40],
                durations=[10],
                sampling_rate=1000,
            ),
            id='two_steps_one_saccade_custom_name_numpy',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'velocities': pl.from_numpy(
                    step_function(
                        length=100,
                        steps=[20, 30, 70, 80],
                        values=[(9, 9), (0, 0), (9, 9), (0, 0)],
                        start_value=(0, 0),
                    ),
                    schema=['x', 'y'],
                ).select(pl.concat_list(['x', 'y']).alias('position'))['position'],
                'threshold': 1e-5,
            },
            Events(
                name='saccade',
                onsets=[20, 70],
                durations=[10, 10],
                sampling_rate=1000,
            ),
            id='four_steps_two_saccades',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'velocities': step_function(
                    length=100,
                    steps=[20, 30, 70, 80],
                    values=[(9, 9), (0, 0), (9, 9), (0, 0)],
                    start_value=(0, 0),
                ),
                'threshold': 1e-5,
            },
            Events(
                name='saccade',
                onsets=[20, 70],
                durations=[10, 10],
                sampling_rate=1000,
            ),
            id='four_steps_two_saccades_numpy',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'velocities': pl.from_numpy(
                    step_function(
                        length=100,
                        steps=[20, 25, 28, 30, 70, 80],
                        values=[(9, 9), (np.nan, np.nan), (9, 9), (0, 0), (9, 9), (0, 0)],
                        start_value=(0, 0),
                    ),
                    schema=['x', 'y'],
                ).select(pl.concat_list(['x', 'y']).alias('position'))['position'],
                'threshold': 1,
                'include_nan': True,
            },
            Events(
                name='saccade',
                onsets=[20, 70],
                durations=[10, 10],
                sampling_rate=1000,
            ),
            id='two_saccades_nan_delete_ending_leading_nan',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'velocities': step_function(
                    length=100,
                    steps=[20, 25, 28, 30, 70, 80],
                    values=[(9, 9), (np.nan, np.nan), (9, 9), (0, 0), (9, 9), (0, 0)],
                    start_value=(0, 0),
                ),
                'threshold': 1,
                'include_nan': True,
            },
            Events(
                name='saccade',
                onsets=[20, 70],
                durations=[10, 10],
                sampling_rate=1000,
            ),
            id='two_saccades_nan_delete_ending_leading_nan_numpy',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'velocities': pl.from_numpy(
                    step_function(
                        length=100,
                        steps=[20, 25, 28, 30, 70, 80],
                        values=[(9, 9), (np.nan, np.nan), (9, 9), (0, 0), (9, 9), (0, 0)],
                        start_value=(0, 0),
                    ),
                    schema=['x', 'y'],
                ).select(pl.concat_list(['x', 'y']).alias('position'))['position'],
                'threshold': 1,
                'minimum_duration': 1,
            },
            Events(
                name='saccade',
                onsets=[20, 28, 70],
                durations=[5, 2, 10],
                sampling_rate=1000,
            ),
            id='three_saccades_nan_delete_ending_leading_nan',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'velocities': step_function(
                    length=100,
                    steps=[20, 25, 28, 30, 70, 80],
                    values=[(9, 9), (np.nan, np.nan), (9, 9), (0, 0), (9, 9), (0, 0)],
                    start_value=(0, 0),
                ),
                'threshold': 1,
                'minimum_duration': 1,
            },
            Events(
                name='saccade',
                onsets=[20, 28, 70],
                durations=[5, 2, 10],
                sampling_rate=1000,
            ),
            id='three_saccades_nan_delete_ending_leading_nan_numpy',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'velocities': pl.from_numpy(
                    step_function(
                        length=100,
                        steps=[40, 50],
                        values=[(9, 9), (0, 0)],
                        start_value=(0, 0),
                    ),
                    schema=['x', 'y'],
                ).select(pl.concat_list(['x', 'y']).alias('position'))['position'],
                'threshold': 'std',
            },
            Events(),
            id='string_based_threshold',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'velocities': step_function(
                    length=100,
                    steps=[40, 50],
                    values=[(9, 9), (0, 0)],
                    start_value=(0, 0),
                ),
                'threshold': 'std',
            },
            Events(),
            id='string_based_threshold_numpy',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'velocities': pl.from_numpy(
                    step_function(
                        length=100,
                        steps=[40, 50],
                        values=[(9, 9), (0, 0)],
                        start_value=(0, 0),
                    ),
                    schema=['x', 'y'],
                ).select(pl.concat_list(['x', 'y']).alias('position'))['position'],
                'timesteps': np.arange(1000, 1100, dtype=int),
                'threshold': 1e-5,
            },
            Events(
                name='saccade',
                onsets=[1040],
                durations=[10],
                sampling_rate=1000,
            ),
            id='two_steps_one_saccade_timesteps',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'velocities': step_function(
                    length=100,
                    steps=[40, 50],
                    values=[(9, 9), (0, 0)],
                    start_value=(0, 0),
                ),
                'timesteps': np.arange(1000, 1100, dtype=int),
                'threshold': 1e-5,
            },
            Events(
                name='saccade',
                onsets=[1040],
                durations=[10],
                sampling_rate=1000,
            ),
            id='two_steps_one_saccade_timesteps_numpy',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'velocities': step_function(
                    length=100,
                    steps=[40, 50],
                    values=[(9, 9), (0, 0)],
                    start_value=(0, 0),
                ),
                'timesteps': pl.Series(np.arange(1000, 1100)).cast(pl.Duration('ms')),
                'threshold': 1e-5,
            },
            Events(
                name='saccade',
                onsets=[1040],
                durations=[10],
                sampling_rate=1000,
            ),
            id='two_steps_one_saccade_with_duration_timesteps',
        ),
        pytest.param(
            {
                'sampling_rate': 2000,
                'velocities': step_function(
                    length=100,
                    steps=[40, 50],
                    values=[(9, 9), (0, 0)],
                    start_value=(0, 0),
                ),
                'timesteps': pl.Series(np.arange(0, 50_000, 500)).cast(pl.Duration('us')),
                'threshold': 1e-5,
                'minimum_duration': 4,
            },
            Events(
                name='saccade',
                onsets=[20],
                durations=[5],
                sampling_rate=2000,
            ),
            id='two_steps_one_saccade_with_2khz_duration_timesteps',
        ),
    ],
)
def test_microsaccades_detects_saccades(kwargs, expected):
    events = microsaccades(**kwargs)

    assert_frame_equal(events.frame, expected.frame)


@pytest.mark.parametrize(
    'method',
    [
        pytest.param('engbert2015', id='engbert2015'),
        pytest.param('engbert2003', id='engbert2003'),
        pytest.param('mad', id='mad'),
    ],
)
def test_microsaccades_zero_noise_estimate_warns_and_returns_empty_events(method):
    # Quantised samples: more than half of the velocities are zero, so the
    # median-based threshold methods estimate a threshold of [0., 0.], even
    # though the velocity signal itself clearly varies (std is non-zero).
    velocities = np.zeros((200, 2))
    velocities[150:, 0] = 10.0
    velocities[150:, 1] = 20.0
    assert np.all(compute_threshold(velocities, method=method) == 0)
    assert np.all(np.std(velocities, axis=0) != 0)

    with pytest.warns(
        UserWarning,
        match=rf'Threshold method "{method}" estimated a threshold of \[0\. 0\.\]',
    ):
        events = microsaccades(velocities, threshold=method, sampling_rate=1000)

    expected = Events(name='saccade', sampling_rate=1000)
    assert_frame_equal(events.frame, expected.frame)
    assert events.metadata == expected.metadata


@pytest.mark.parametrize(
    ('params', 'expected'),
    [
        pytest.param(
            {'method': 'invalid'},
            {'exception': ValueError},
            id='invalid_method_raises_value_error',
        ),
        pytest.param(
            {'method': 'std'},
            {'value': (1.16619038, 1.16619038)},
            id='std',
        ),
        pytest.param(
            {'method': 'mad'},
            {'value': (1, 1)},
            id='mad',
        ),
        pytest.param(
            {'method': 'engbert2003'},
            {'value': np.array((1., 1.))},
            id='engbert2003',
        ),
        pytest.param(
            {'method': 'engbert2015'},
            {'value': np.array((1., 1.))},
            id='engbert2015',
        ),
    ],
)
def test_compute_threshold(params, expected):
    v = np.empty((101, 2))
    v[:, 0] = np.linspace(-2, 2, 101)
    v[:, 1] = np.linspace(-2, 2, 101)

    if 'exception' in expected:
        with pytest.raises(expected['exception']):
            compute_threshold(arr=v, **params)
    else:
        result = compute_threshold(arr=v, **params)
        assert np.allclose(result, expected['value'])
