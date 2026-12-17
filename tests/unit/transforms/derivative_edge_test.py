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
"""Check NumPy and Polars derivatives over complete series."""
import numpy as np
import polars as pl
import pytest

from pymovements import transforms
from pymovements.transforms import numpy as numpy_transforms


@pytest.mark.parametrize(
    ('method', 'scale'),
    [
        ('smooth', [0, 1, 1, 1, 1, 1, 1, 0]),
        ('smooth', [0, 1, 1, 1, 0]),
        ('fivepoint', [np.nan, np.nan, 1, 1, 1, 1, np.nan, np.nan]),
        ('neighbors', [np.nan, 1, 1, 1, 1, 1, 1, np.nan]),
        ('preceding', [np.nan, 1, 1, 1, 1, 1, 1, 1]),

        ('smooth', []),
        ('smooth', [0]),
        ('smooth', [0, 0]),
        ('smooth', [0, 1, 0]),
        ('smooth', [0, 1, 1, 0]),
        ('fivepoint', [np.nan]),
        ('fivepoint', [np.nan, np.nan, np.nan, np.nan]),
        ('neighbors', [np.nan, np.nan]),
        ('preceding', [np.nan]),
    ],
)
def test_fixed_window_velocity_edges_match(method, scale):
    sampling_rate = 500
    velocity = np.array([20., -10.])
    positions = np.arange(len(scale))[:, None] * velocity / sampling_rate
    expected = np.array(scale)[:, None] * velocity
    frame = pl.DataFrame(
        {'position': positions.tolist()}, schema={'position': pl.List(pl.Float64)},
    )

    numpy_velocity = numpy_transforms.pos2vel(positions, sampling_rate, method)
    polars_velocity = frame.select(
        transforms.pos2vel(sampling_rate=sampling_rate, n_components=2, method=method),
    ).get_column('velocity').to_list()

    np.testing.assert_allclose(numpy_velocity, expected)
    np.testing.assert_allclose(
        np.array(polars_velocity, dtype=float).reshape(expected.shape), expected,
    )
    assert [row == [None, None] for row in polars_velocity] == np.isnan(expected[:, 0]).tolist()


def test_smooth_uses_trial_boundaries_without_filling_interior_nulls():
    frame = pl.DataFrame(
        {
            'trial': ['a', 'b'] * 6,
            'position': [[float(i)] for i in range(12)],
        },
    ).with_columns(
        pl.when(pl.int_range(0, pl.len()) == 4).then([None]).otherwise(pl.col('position'))
        .alias('position'),
    )

    result = frame.select(
        transforms.pos2vel(sampling_rate=1, n_components=1, method='smooth').over('trial'),
    ).get_column('velocity').to_list()

    assert result == [
        [0.], [0.], [None], [2.], [2.], [2.], [None], [2.], [2.], [2.], [0.], [0.],
    ]


def test_polynomial_derivatives_match_at_edges():
    sampling_rate = 500
    time = np.arange(12) / sampling_rate
    linear = np.array([20., -10.])
    quadratic = np.array([4., -8.])
    positions = time[:, None] * linear + time[:, None] ** 2 * quadratic
    expected_velocity = linear + 2 * time[:, None] * quadratic
    expected_acceleration = np.broadcast_to(2 * quadratic, positions.shape)
    frame = pl.DataFrame({'position': positions.tolist()})

    polars = frame.select(
        transforms.pos2vel(
            method='savitzky_golay', sampling_rate=sampling_rate, n_components=2,
            degree=2, window_length=5,
        ),
        transforms.pos2acc(sampling_rate=sampling_rate, n_components=2, window_length=5),
    )
    numpy_velocity = numpy_transforms.pos2vel(
        positions, sampling_rate, 'savitzky_golay', window_length=5, polyorder=2,
    )
    numpy_acceleration = numpy_transforms.pos2acc(positions, sampling_rate, window_length=5)

    np.testing.assert_allclose(numpy_velocity, expected_velocity, atol=1e-9)
    np.testing.assert_allclose(numpy_acceleration, expected_acceleration, atol=1e-9)
    np.testing.assert_allclose(
        polars.get_column('velocity').to_list(), expected_velocity, atol=1e-9,
    )
    np.testing.assert_allclose(
        polars.get_column('acceleration').to_list(), expected_acceleration, atol=1e-9,
    )


@pytest.mark.parametrize(
    ('derivative', 'output_column'),
    [(1, 'velocity'), (2, 'acceleration')],
)
def test_polynomial_edge_missingness_is_local_to_channel(derivative, output_column):
    sampling_rate = 500
    time = np.arange(15) / sampling_rate
    linear = np.array([20., -10.])
    quadratic = np.array([4., -8.])
    positions = time[:, None] * linear + time[:, None] ** 2 * quadratic
    expected_velocity = linear + 2 * time[:, None] * quadratic
    expected_acceleration = np.broadcast_to(2 * quadratic, positions.shape)
    expected = (expected_velocity if derivative == 1 else expected_acceleration).copy()
    expected[:4, 0] = expected[-4:, 1] = np.nan
    positions[1, 0] = positions[-2, 1] = np.nan
    polars_positions = positions.tolist()
    polars_positions[1][0] = polars_positions[-2][1] = None
    frame = pl.DataFrame({'position': polars_positions})
    polars = frame.select(
        transforms.savitzky_golay(
            sampling_rate=sampling_rate, n_components=2, degree=2, window_length=5,
            input_column='position', output_column=output_column, derivative=derivative,
            padding=None,
        ),
    ).get_column(output_column).to_list()

    if derivative == 1:
        numpy = numpy_transforms.pos2vel(
            positions, sampling_rate, 'savitzky_golay', window_length=5, polyorder=2,
        )
    else:
        numpy = numpy_transforms.pos2acc(positions, sampling_rate, window_length=5)

    np.testing.assert_allclose(numpy, expected, atol=1e-9)
    np.testing.assert_allclose(polars, expected, atol=1e-9)


def test_polynomial_fits_handle_missing_values_in_python_lists():
    positions = [0., None, 4., 9., 16., 25., 36., 49., 64.]
    actual = numpy_transforms.pos2vel(
        positions, 1, 'savitzky_golay', window_length=5, polyorder=2, axis=-1,
    )
    np.testing.assert_allclose(actual, [np.nan, np.nan, np.nan, np.nan, 8, 10, 12, 14, 16])


def test_single_sample_polynomial_windows_preserve_missing_derivatives():
    positions = [1., np.nan, 4.]
    expected = [0., np.nan, 0.]

    velocity = numpy_transforms.pos2vel(
        positions, 500, 'savitzky_golay', window_length=1, polyorder=0,
    )
    acceleration = numpy_transforms.pos2acc(positions, 500, window_length=1, degree=0)

    np.testing.assert_allclose(velocity, expected)
    np.testing.assert_allclose(acceleration, expected)


def test_short_polynomial_trials_leave_other_trials_unchanged():
    sampling_rate = 500
    xy = np.array([4., -8.])
    short = np.arange(3)[:, None] * xy / sampling_rate
    full = np.arange(5)[:, None] * xy / sampling_rate
    frame = pl.DataFrame({
        'trial': [0] * len(short) + [1] * len(full),
        'position': np.concatenate([short, full]).tolist(),
    })

    velocity = transforms.pos2vel(
        sampling_rate=sampling_rate, n_components=2, method='savitzky_golay',
        degree=2, window_length=5,
    )
    acceleration = transforms.pos2acc(
        sampling_rate=sampling_rate, n_components=2, window_length=5,
    )
    result = frame.select(velocity.over('trial'), acceleration.over('trial'))
    expected_velocity = np.vstack((np.full(short.shape, np.nan), np.broadcast_to(xy, full.shape)))
    expected_acceleration = np.vstack((np.full(short.shape, np.nan), np.zeros(full.shape)))
    np.testing.assert_allclose(result['velocity'].to_list(), expected_velocity, atol=1e-9)
    np.testing.assert_allclose(result['acceleration'].to_list(), expected_acceleration, atol=1e-9)
    np.testing.assert_allclose(
        numpy_transforms.pos2vel(
            short, sampling_rate, 'savitzky_golay', window_length=5, polyorder=2,
        ),
        expected_velocity[:len(short)],
    )
    np.testing.assert_allclose(
        numpy_transforms.pos2acc(short, sampling_rate, window_length=5),
        expected_acceleration[:len(short)],
    )
