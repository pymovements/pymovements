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
"""Test that the NumPy and the Polars transforms agree inside complete windows."""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy import signal

import pymovements as pm
from pymovements.transforms import numpy as transforms_numpy

N_SAMPLES = 64
N_COMPONENTS = 2
SCREEN_RESOLUTION = (1280, 1024)
SCREEN_SIZE = (38.0, 30.0)
DISTANCE = 68.0


def make_positions(sampling_rate):
    """Build a two component signal with a ramp and two sinusoids of different frequency."""
    time = np.arange(N_SAMPLES) / sampling_rate
    x = 10 * time + np.sin(2 * np.pi * 3 * time)
    y = np.cos(2 * np.pi * 5 * time) - 4 * time
    return np.column_stack([x, y])


def polars_transform(expression, input_column, values, output_column):
    """Run a Polars transform expression on an array and return the result as a float array.

    Null entries become NaN, so incomplete windows can be asserted with ``np.isnan``.
    """
    frame = pl.DataFrame({input_column: values.tolist()})
    series = frame.select(expression)[output_column]
    return np.array(series.to_list(), dtype=float)


def assert_interior_equal(numpy_result, polars_result, start, stop):
    """Assert equality inside the complete windows and that Polars has no null there."""
    assert not np.isnan(polars_result[start:stop]).any()
    np.testing.assert_allclose(
        polars_result[start:stop], numpy_result[start:stop], rtol=1e-10, atol=1e-10,
    )


@pytest.mark.parametrize('origin', ['center', 'upper left'])
def test_pix2deg_numpy_and_polars_agree(origin):
    pixels = np.column_stack([
        np.linspace(0, SCREEN_RESOLUTION[0] - 1, N_SAMPLES),
        np.linspace(SCREEN_RESOLUTION[1] - 1, 0, N_SAMPLES),
    ])

    numpy_result = transforms_numpy.pix2deg(
        pixels,
        screen_px=SCREEN_RESOLUTION,
        screen_cm=SCREEN_SIZE,
        distance_cm=DISTANCE,
        origin=origin,
    )
    polars_result = polars_transform(
        pm.transforms.pix2deg(
            screen_resolution=SCREEN_RESOLUTION,
            screen_size=SCREEN_SIZE,
            distance=DISTANCE,
            n_components=N_COMPONENTS,
            origin=origin,
        ),
        'pixel', pixels, 'position',
    )

    assert_interior_equal(numpy_result, polars_result, 0, N_SAMPLES)


@pytest.mark.parametrize('sampling_rate', [250, 500, 1000, 2000])
class TestDerivativeTransformsAgree:
    """Compare the NumPy and the Polars derivative transforms on the same positions."""

    def test_pos2vel_smooth(self, sampling_rate):
        positions = make_positions(sampling_rate)

        numpy_result = transforms_numpy.pos2vel(positions, sampling_rate, method='smooth')
        polars_result = polars_transform(
            pm.transforms.pos2vel(
                sampling_rate=sampling_rate, method='smooth', n_components=N_COMPONENTS,
            ),
            'position', positions, 'velocity',
        )

        assert_interior_equal(numpy_result, polars_result, 2, N_SAMPLES - 2)

        # NumPy fills the first and last two samples from shorter differences.
        np.testing.assert_allclose(
            numpy_result[0], (positions[1] - positions[0]) * sampling_rate / 2,
        )
        np.testing.assert_allclose(
            numpy_result[1], (positions[2] - positions[0]) * sampling_rate / 2,
        )
        np.testing.assert_allclose(
            numpy_result[-2], (positions[-1] - positions[-3]) * sampling_rate / 2,
        )
        np.testing.assert_allclose(
            numpy_result[-1], (positions[-1] - positions[-2]) * sampling_rate / 2,
        )
        # Polars leaves the incomplete windows null.
        assert np.isnan(polars_result[:2]).all()
        assert np.isnan(polars_result[-2:]).all()

    def test_pos2vel_neighbors(self, sampling_rate):
        positions = make_positions(sampling_rate)

        numpy_result = transforms_numpy.pos2vel(positions, sampling_rate, method='neighbors')
        polars_result = polars_transform(
            pm.transforms.pos2vel(
                sampling_rate=sampling_rate, method='neighbors', n_components=N_COMPONENTS,
            ),
            'position', positions, 'velocity',
        )

        assert_interior_equal(numpy_result, polars_result, 1, N_SAMPLES - 1)

        # NumPy fills the first and last sample with zero.
        np.testing.assert_array_equal(numpy_result[[0, -1]], 0)
        # Polars leaves the incomplete windows null.
        assert np.isnan(polars_result[[0, -1]]).all()

    def test_pos2vel_preceding(self, sampling_rate):
        positions = make_positions(sampling_rate)

        numpy_result = transforms_numpy.pos2vel(positions, sampling_rate, method='preceding')
        polars_result = polars_transform(
            pm.transforms.pos2vel(
                sampling_rate=sampling_rate, method='preceding', n_components=N_COMPONENTS,
            ),
            'position', positions, 'velocity',
        )

        assert_interior_equal(numpy_result, polars_result, 1, N_SAMPLES)

        # NumPy fills the first sample with zero.
        np.testing.assert_array_equal(numpy_result[0], 0)
        # Polars leaves the incomplete window null.
        assert np.isnan(polars_result[0]).all()

    @pytest.mark.parametrize('window_length', [5, 7, 11])
    def test_pos2vel_savitzky_golay(self, sampling_rate, window_length):
        positions = make_positions(sampling_rate)
        degree = 2
        half_window = window_length // 2

        numpy_result = transforms_numpy.pos2vel(
            positions, sampling_rate, method='savitzky_golay',
            window_length=window_length, polyorder=degree,
        )
        polars_result = polars_transform(
            pm.transforms.pos2vel(
                sampling_rate=sampling_rate, method='savitzky_golay',
                n_components=N_COMPONENTS, window_length=window_length, degree=degree,
            ),
            'position', positions, 'velocity',
        )

        assert_interior_equal(numpy_result, polars_result, half_window, N_SAMPLES - half_window)

        # NumPy evaluates the polynomial fit of the edge window at the incomplete positions.
        reference_interp = signal.savgol_filter(
            positions, window_length, degree, deriv=1, delta=1 / sampling_rate,
            axis=0, mode='interp',
        )
        np.testing.assert_allclose(numpy_result[:half_window], reference_interp[:half_window])
        np.testing.assert_allclose(numpy_result[-half_window:], reference_interp[-half_window:])
        # Polars pads the edges with the nearest sample by default.
        reference_nearest = signal.savgol_filter(
            positions, window_length, degree, deriv=1, delta=1 / sampling_rate,
            axis=0, mode='nearest',
        )
        np.testing.assert_allclose(polars_result[:half_window], reference_nearest[:half_window])
        np.testing.assert_allclose(polars_result[-half_window:], reference_nearest[-half_window:])

    @pytest.mark.parametrize('window_length', [5, 7, 11])
    def test_pos2acc(self, sampling_rate, window_length):
        positions = make_positions(sampling_rate)
        degree = 2
        half_window = window_length // 2

        numpy_result = transforms_numpy.pos2acc(
            positions, sampling_rate, window_length=window_length, degree=degree,
        )
        polars_result = polars_transform(
            pm.transforms.pos2acc(
                sampling_rate=sampling_rate, n_components=N_COMPONENTS,
                window_length=window_length, degree=degree,
            ),
            'position', positions, 'acceleration',
        )

        assert_interior_equal(numpy_result, polars_result, half_window, N_SAMPLES - half_window)

        # NumPy evaluates the polynomial fit of the edge window at the incomplete positions.
        reference_interp = signal.savgol_filter(
            positions, window_length, degree, deriv=2, delta=1 / sampling_rate,
            axis=0, mode='interp',
        )
        np.testing.assert_allclose(numpy_result[:half_window], reference_interp[:half_window])
        np.testing.assert_allclose(numpy_result[-half_window:], reference_interp[-half_window:])
        # Polars pads the edges with the nearest sample by default.
        reference_nearest = signal.savgol_filter(
            positions, window_length, degree, deriv=2, delta=1 / sampling_rate,
            axis=0, mode='nearest',
        )
        np.testing.assert_allclose(polars_result[:half_window], reference_nearest[:half_window])
        np.testing.assert_allclose(polars_result[-half_window:], reference_nearest[-half_window:])
