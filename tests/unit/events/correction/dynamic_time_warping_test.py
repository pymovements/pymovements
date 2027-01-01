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
"""Tests for the dynamic time warping used by the drift correction algorithms."""
from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import pytest

from pymovements.events.correction.compare import compare
from pymovements.events.correction.warp import warp


def _make_word_points() -> list[list[float]]:
    """Return a three line text layout with eight words per line."""
    return [
        [float(x), float(line_y)]
        for line_y in (100, 200, 300)
        for x in np.linspace(100, 700, 8)
    ]


def _make_fixation_points() -> list[list[float]]:
    """Return a drifting fixation sequence with one gaze line per text line."""
    locations = []
    for line_y in (100, 200, 300):
        for x in (100, 180, 260, 340, 420, 500, 580, 660):
            locations.append([float(x + 3), float(line_y + 4)])
    return locations


def _corrected_y(
    algorithm: Any,
    word_points: list[list[float]],
    fixation_points: list[list[float]],
    **kwargs: Any,
) -> list[float]:
    """Run a correction algorithm through its public expression API."""
    word_locations = pl.Series(
        'word_location', word_points, dtype=pl.List(pl.Float64),
    )
    frame = pl.DataFrame({'location': fixation_points})
    return frame.select(algorithm(word_locations, **kwargs)).to_series().to_list()


@pytest.mark.parametrize(
    ('word_points', 'fixation_points', 'expected_y'),
    [
        pytest.param(
            [[0.0, 100.0], [10.0, 100.0], [20.0, 100.0]],
            [[0.0, 105.0], [10.0, 105.0], [20.0, 105.0]],
            [100.0] * 3,
            id='single_line',
        ),
        pytest.param(
            [[0.0, 100.0], [10.0, 100.0], [0.0, 200.0], [10.0, 200.0]],
            [[0.0, 105.0], [10.0, 105.0], [0.0, 205.0], [10.0, 205.0]],
            [100.0, 100.0, 200.0, 200.0],
            id='two_lines',
        ),
        pytest.param(
            [[0.0, 100.0], [10.0, 100.0], [20.0, 100.0]],
            [[0.0, 100.0], [20.0, 100.0]],
            [100.0, 100.0],
            id='fewer_fixations_than_words',
        ),
        pytest.param(
            [[10.0, 20.0], [10.0, 20.0], [30.0, 40.0], [30.0, 40.0]],
            [[10.0, 20.0]] * 5,
            [20.0, 20.0, 20.0, 40.0, 40.0],
            id='repeated_points_backtracking_tie',
        ),
        pytest.param(
            [[0.0, 100.0], [0.0, 200.0]],
            [[0.0, 100.0], [0.0, 100.0]],
            [100.0, 200.0],
            id='equidistant_word_tie',
        ),
    ],
)
def test_warp(word_points, fixation_points, expected_y):
    corrected_y = _corrected_y(warp, word_points, fixation_points)
    assert corrected_y == expected_y


@pytest.mark.parametrize(
    ('word_points', 'fixation_points', 'x_thresh', 'expected_y'),
    [
        pytest.param(
            [[0.0, 100.0], [100.0, 100.0], [200.0, 100.0]],
            [[0.0, 105.0], [100.0, 105.0], [200.0, 105.0]],
            50.0,
            [100.0] * 3,
            id='single_line',
        ),
        pytest.param(
            [[0.0, 100.0], [100.0, 100.0], [0.0, 200.0], [100.0, 200.0]],
            [[0.0, 105.0], [100.0, 105.0], [0.0, 205.0], [100.0, 205.0]],
            50.0,
            [100.0, 100.0, 200.0, 200.0],
            id='two_lines_with_line_break',
        ),
    ],
)
def test_compare(word_points, fixation_points, x_thresh, expected_y):
    corrected_y = _corrected_y(
        compare, word_points, fixation_points, x_thresh=x_thresh,
    )
    assert corrected_y == expected_y


def test_warp_three_line_layout():
    corrected_y = _corrected_y(warp, _make_word_points(), _make_fixation_points())
    assert corrected_y == [100.0] * 8 + [200.0] * 8 + [300.0] * 8


def test_compare_three_line_layout():
    corrected_y = _corrected_y(compare, _make_word_points(), _make_fixation_points())
    assert corrected_y == [100.0] * 8 + [200.0] * 8 + [300.0] * 8
