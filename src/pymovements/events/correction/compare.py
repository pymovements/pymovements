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
"""Provides the compare drift correction algorithm."""
from __future__ import annotations

import math
from functools import partial
from typing import cast

import polars as pl

from pymovements.events.correction._dynamic_time_warping import dynamic_time_warping_points
from pymovements.events.correction._utils import Axis
from pymovements.events.correction._utils import locations_to_lists
from pymovements.events.correction._utils import map_locations


def compare(
    word_locations: pl.Series,
    *,
    x_thresh: float = 512,
    n_nearest_lines: int = 3,
    line_axis: Axis = 'y',
    location: str | pl.Expr = 'location',
) -> pl.Expr:
    """Match fixation lines to candidate text lines using Dynamic Time Warping (DTW).

    The fixation sequence is segmented into gaze lines at large leftward saccades. Each
    gaze line is assigned to the candidate text line with the lowest warping cost.

    Reference: :cite:p:`LimaSanches2015,Carr2022`.

    Parameters
    ----------
    word_locations: pl.Series
        Series of [x, y] word center coordinates, where y is the line position of the
        word's line.
    x_thresh: float
        Threshold for detecting line breaks. (default: 512)
    n_nearest_lines: int
        Number of candidate nearest lines to evaluate with DTW. Values larger than the
        number of text lines are clamped. (default: 3)
    line_axis: Axis
        Axis along which text lines are stacked: 'y' for horizontal text, 'x' for
        vertical text. (default: 'y')
    location: str | pl.Expr
        Column name or expression of [x, y] fixation locations. The returned expression
        operates on the full fixation sequence of a single trial, so it must be evaluated
        per trial. (default: 'location')

    Returns
    -------
    pl.Expr
        Expression computing the corrected y-coordinates.

    Raises
    ------
    ValueError
        If n_nearest_lines is smaller than 1.
    """
    if n_nearest_lines < 1:
        raise ValueError('n_nearest_lines must be at least 1.')
    word_x_values, word_y_values = locations_to_lists(word_locations)
    word_points = list(zip(word_x_values, word_y_values))
    line_index = 0 if line_axis == 'x' else 1
    reading_index = 1 - line_index
    word_line_values = [point[line_index] for point in word_points]
    line_values = sorted(set(word_line_values))
    word_reading_per_line = {
        line_value: [
            point[reading_index] for point in word_points
            if point[line_index] == line_value
        ]
        for line_value in line_values
    }
    # Clamping only extends behavior to inputs on which the reference implementation of
    # Carr et al. raises an IndexError. Outputs are unchanged otherwise.
    n_candidates = min(n_nearest_lines, len(line_values))

    core = partial(
        _compare_core,
        x_thresh=x_thresh,
        line_values=line_values,
        word_reading_per_line=word_reading_per_line,
        line_axis=line_axis,
        n_candidates=n_candidates,
    )
    return map_locations(location, core, 'y_compare')


def _compare_core(
    locations: pl.Series,
    *,
    x_thresh: float,
    line_values: list[float],
    word_reading_per_line: dict[float, list[float]],
    line_axis: Axis,
    n_candidates: int,
) -> pl.Series:
    """Assign the gaze lines of a single trial to text lines by lowest DTW cost."""
    x_values, y_values = locations_to_lists(locations)
    reading_values = x_values if line_axis == 'y' else y_values
    line_coordinates = y_values if line_axis == 'y' else x_values
    frame = pl.DataFrame(
        {'reading': reading_values, 'line': line_coordinates},
    ).with_row_index()
    frame = frame.with_columns(
        (pl.col('reading').diff() < -x_thresh)
        .fill_null(value=False)
        .cum_sum()
        .alias('gaze_line'),
    )

    # Assign each gaze line to the candidate text line with the lowest DTW cost.
    gaze_line_lines = {}
    for (gaze_line_value,), gaze_line in frame.group_by('gaze_line'):
        mean_line = cast(float, gaze_line['line'].mean())
        distances = sorted(
            (abs(line_value - mean_line), index)
            for index, line_value in enumerate(line_values)
        )
        candidate_lines = [line_values[index] for _, index in distances[:n_candidates]]

        gaze_reading = [[value] for value in gaze_line['reading'].to_list()]
        best_line = candidate_lines[0]
        best_cost = math.inf
        for line_value in candidate_lines:
            text_reading = [[value] for value in word_reading_per_line[line_value]]
            cost, _ = dynamic_time_warping_points(gaze_reading, text_reading)
            if cost < best_cost:
                best_cost = cost
                best_line = line_value
        gaze_line_lines[gaze_line_value] = best_line

    return (
        frame.with_columns(
            pl.col('gaze_line')
            .replace_strict(gaze_line_lines, return_dtype=pl.Float64)
            .alias('y_corrected'),
        )
        .sort('index')['y_corrected']
    )
