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
from numpy.polynomial import polynomial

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


def assert_results_agree(numpy_result, polars_result, start, stop):
    """Assert equality between ``start`` and ``stop`` and that Polars has no null there."""
    assert not np.isnan(polars_result[start:stop]).any()
    np.testing.assert_allclose(
        polars_result[start:stop], numpy_result[start:stop], rtol=1e-10, atol=1e-10,
    )


def fit_derivative(offsets, values, evaluate_at, degree, deriv):
    """Fit one polynomial per component to a window and evaluate its derivative.

    This is the least squares fit that a Savitzky-Golay filter computes, built from numpy
    polynomials instead of ``scipy.signal.savgol_filter`` so that the expected edge values do not
    come from the helper both implementations call.
    """
    coefficients = polynomial.polyfit(offsets, values, degree)
    return polynomial.polyval(evaluate_at, polynomial.polyder(coefficients, deriv)).T


def interp_edges(positions, half_window, degree, deriv):
    """Edge derivatives from the polynomial fit of the first and the last complete window."""
    window_length = 2 * half_window + 1
    offsets = np.arange(window_length)
    head = fit_derivative(offsets, positions[:window_length], offsets[:half_window], degree, deriv)
    tail = fit_derivative(
        offsets, positions[-window_length:],
        offsets[-half_window:], degree, deriv,
    )
    return head, tail


def nearest_edges(positions, half_window, degree, deriv):
    """Edge derivatives from windows that repeat the edge sample to complete themselves."""
    padded = np.pad(positions, ((half_window, half_window), (0, 0)), mode='edge')
    offsets = np.arange(-half_window, half_window + 1)
    window_length = len(offsets)
    fits = [
        fit_derivative(offsets, padded[start:start + window_length], [0], degree, deriv)
        for start in (*range(half_window), *range(N_SAMPLES - half_window, N_SAMPLES))
    ]
    return np.vstack(fits[:half_window]), np.vstack(fits[half_window:])


def assert_savitzky_golay_edges(
        numpy_result, polars_result, positions, sampling_rate, half_window, degree, deriv,
):
    """Assert the edge behaviour of the two Savitzky-Golay based implementations.

    NumPy evaluates the polynomial fit of the edge window at the incomplete positions, Polars pads
    the edges with the nearest sample by default.
    """
    scale = sampling_rate ** deriv
    head, tail = interp_edges(positions, half_window, degree, deriv)
    np.testing.assert_allclose(numpy_result[:half_window], head * scale)
    np.testing.assert_allclose(numpy_result[-half_window:], tail * scale)
    head, tail = nearest_edges(positions, half_window, degree, deriv)
    np.testing.assert_allclose(polars_result[:half_window], head * scale)
    np.testing.assert_allclose(polars_result[-half_window:], tail * scale)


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

    assert_results_agree(numpy_result, polars_result, 0, N_SAMPLES)


@pytest.mark.parametrize('sampling_rate', [250, 500, 1000, 2000])
class TestDerivativeTransformsAgree:
    """Compare the NumPy and the Polars derivative transforms on the same positions."""

    @pytest.mark.parametrize(
        ('numpy_method', 'polars_method', 'start', 'stop'),
        [
            ('smooth', 'smooth', 2, N_SAMPLES - 2),
            ('smooth', 'fivepoint', 2, N_SAMPLES - 2),
            ('neighbors', 'neighbors', 1, N_SAMPLES - 1),
            ('preceding', 'preceding', 1, N_SAMPLES),
        ],
    )
    def test_pos2vel_fixed_window(self, sampling_rate, numpy_method, polars_method, start, stop):
        positions = make_positions(sampling_rate)

        numpy_result = transforms_numpy.pos2vel(positions, sampling_rate, method=numpy_method)
        polars_result = polars_transform(
            pm.transforms.pos2vel(
                sampling_rate=sampling_rate, method=polars_method, n_components=N_COMPONENTS,
            ),
            'position', positions, 'velocity',
        )

        assert_results_agree(numpy_result, polars_result, start, stop)
        # Polars leaves the incomplete windows null.
        assert np.isnan(polars_result[:start]).all()
        assert np.isnan(polars_result[stop:]).all()

    def test_pos2vel_smooth_numpy_edges(self, sampling_rate):
        positions = make_positions(sampling_rate)

        numpy_result = transforms_numpy.pos2vel(positions, sampling_rate, method='smooth')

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

    def test_pos2vel_neighbors_numpy_edges(self, sampling_rate):
        positions = make_positions(sampling_rate)

        numpy_result = transforms_numpy.pos2vel(positions, sampling_rate, method='neighbors')

        # NumPy fills the first and last sample with zero.
        np.testing.assert_array_equal(numpy_result[[0, -1]], 0)

    def test_pos2vel_preceding_numpy_edges(self, sampling_rate):
        positions = make_positions(sampling_rate)

        numpy_result = transforms_numpy.pos2vel(positions, sampling_rate, method='preceding')

        # NumPy fills the first sample with zero.
        np.testing.assert_array_equal(numpy_result[0], 0)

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

        assert_results_agree(numpy_result, polars_result, half_window, N_SAMPLES - half_window)
        assert_savitzky_golay_edges(
            numpy_result, polars_result, positions, sampling_rate, half_window, degree, deriv=1,
        )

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

        assert_results_agree(numpy_result, polars_result, half_window, N_SAMPLES - half_window)
        assert_savitzky_golay_edges(
            numpy_result, polars_result, positions, sampling_rate, half_window, degree, deriv=2,
        )
