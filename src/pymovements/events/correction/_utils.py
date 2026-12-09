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
"""Provides shared helpers for the drift correction algorithms."""
from __future__ import annotations

from collections.abc import Callable
from collections.abc import Sequence
from typing import Literal

import polars as pl

from pymovements._utils.expressions import as_expr

Axis = Literal['x', 'y']


def location_expr(location: str | pl.Expr) -> pl.Expr:
    """Resolve a location argument to an expression of [x, y] lists."""
    return as_expr(location).cast(pl.List(pl.Float64))


def location_x(location: str | pl.Expr) -> pl.Expr:
    """Extract the x-coordinate from [x, y] locations."""
    return location_expr(location).list.get(0)


def location_y(location: str | pl.Expr) -> pl.Expr:
    """Extract the y-coordinate from [x, y] locations."""
    return location_expr(location).list.get(1)


def location_coordinate(location: str | pl.Expr, axis: Axis) -> pl.Expr:
    """Extract the coordinate along ``axis`` from [x, y] locations."""
    return location_x(location) if axis == 'x' else location_y(location)


def compose_location(reading: pl.Expr, line: pl.Expr, line_axis: Axis) -> pl.Expr:
    """Compose [x, y] locations from a reading and a line coordinate."""
    if line_axis == 'y':
        return pl.concat_list([reading, line])
    return pl.concat_list([line, reading])


def other_axis(axis: Axis) -> Axis:
    """Return the coordinate axis perpendicular to ``axis``."""
    return 'y' if axis == 'x' else 'x'


def to_line_values(line_ys: pl.Series | Sequence[float]) -> list[float]:
    """Normalize line y-coordinates to a list of floats."""
    if isinstance(line_ys, pl.Series):
        return [float(line_y) for line_y in line_ys.to_list()]
    return [float(line_y) for line_y in line_ys]


def nearest_line_index(y_expr: pl.Expr, line_values: list[float]) -> pl.Expr:
    """Return an expression giving the index of the nearest text line for each y-value."""
    distances = pl.concat_list([(y_expr - line_y).abs() for line_y in line_values])
    return distances.list.arg_min()


def nearest_line_y(y_expr: pl.Expr, line_values: list[float]) -> pl.Expr:
    """Return an expression giving the y-coordinate of the nearest text line."""
    return nearest_line_index(y_expr, line_values).replace_strict(
        dict(enumerate(line_values)), return_dtype=pl.Float64,
    )


def line_index_to_y(index_expr: pl.Expr, line_values: list[float]) -> pl.Expr:
    """Return an expression mapping line indices to line y-coordinates."""
    return index_expr.replace_strict(
        dict(enumerate(line_values)), return_dtype=pl.Float64,
    )


def locations_to_lists(locations: pl.Series) -> tuple[list[float], list[float]]:
    """Split a series of [x, y] locations into lists of x and y values."""
    points = locations.cast(pl.List(pl.Float64)).to_list()
    x_values = [point[0] for point in points]
    y_values = [point[1] for point in points]
    return x_values, y_values


def map_locations(
    location: str | pl.Expr,
    core: Callable[[pl.Series], pl.Series],
    alias: str,
) -> pl.Expr:
    """Return an expression piping the [x, y] locations through core as one batch.

    The core treats its input as a single reading sequence, so the caller must evaluate
    the returned expression per trial.
    """
    return (
        location_expr(location)
        .map_batches(core, return_dtype=pl.Float64)
        .alias(alias)
    )


def nearest_index(values: Sequence[float], target: float) -> int:
    """Return the index of the value closest to target, ties favoring the first."""
    return min(range(len(values)), key=lambda index: abs(values[index] - target))


def resolve_directionality(directionality: str) -> tuple[Axis, bool]:
    """Resolve a reading direction to its axis and whether it runs descending.

    Parameters
    ----------
    directionality: str
        Reading direction of the text, either 'left-to-right', 'right-to-left' or
        'top-to-bottom'.

    Returns
    -------
    tuple[Axis, bool]
        The reading axis ('x' or 'y') and whether reading runs along decreasing
        coordinates. 'left-to-right' reads along increasing x, 'right-to-left' along
        decreasing x, and 'top-to-bottom' along increasing y (the screen y-axis points
        downward).

    Raises
    ------
    ValueError
        If the directionality is not a known value.
    """
    if directionality == 'left-to-right':
        return 'x', False
    if directionality == 'right-to-left':
        return 'x', True
    if directionality == 'top-to-bottom':
        return 'y', False
    raise ValueError(
        f"Unknown directionality '{directionality}'. Valid values are: "
        "'left-to-right', 'right-to-left', 'top-to-bottom'.",
    )


def resolve_lining(lining: str) -> tuple[Axis, bool]:
    """Resolve a line-stacking direction to its axis and whether it runs descending.

    Parameters
    ----------
    lining: str
        Direction in which lines of text are stacked, either 'top-to-bottom',
        'left-to-right' or 'right-to-left'.

    Returns
    -------
    tuple[Axis, bool]
        The line axis ('x' or 'y') and whether lines are stacked along decreasing
        coordinates. 'top-to-bottom' stacks along increasing y, 'left-to-right' along
        increasing x, and 'right-to-left' along decreasing x.

    Raises
    ------
    ValueError
        If the lining is not a known value.
    """
    if lining == 'top-to-bottom':
        return 'y', False
    if lining == 'left-to-right':
        return 'x', False
    if lining == 'right-to-left':
        return 'x', True
    raise ValueError(
        f"Unknown lining '{lining}'. Valid values are: "
        "'top-to-bottom', 'left-to-right', 'right-to-left'.",
    )


def resolve_orientation(directionality: str, lining: str) -> tuple[Axis, bool, bool]:
    """Resolve a writing system orientation to its line axis, order and reading sign.

    Parameters
    ----------
    directionality: str
        Reading direction of the text.
    lining: str
        Direction in which lines of text are stacked.

    Returns
    -------
    tuple[Axis, bool, bool]
        The line axis, whether lines are stacked in descending coordinate order, and
        whether reading runs in descending coordinate order.

    Raises
    ------
    ValueError
        If directionality or lining is unknown, or if they do not describe perpendicular
        axes.
    """
    reading_axis, reading_descending = resolve_directionality(directionality)
    line_axis, line_descending = resolve_lining(lining)
    if reading_axis == line_axis:
        raise ValueError(
            f"directionality '{directionality}' and lining '{lining}' both operate on "
            f"the {reading_axis}-axis. Reading flow and line stacking must be "
            'perpendicular.',
        )
    return line_axis, line_descending, reading_descending


def is_right_to_left(directionality: str) -> bool:
    """Validate a directionality value and resolve it to a right-to-left flag.

    Parameters
    ----------
    directionality: str
        Reading direction of the text, either 'left-to-right' or 'right-to-left'.

    Returns
    -------
    bool
        True if the directionality is 'right-to-left', False otherwise.

    Raises
    ------
    ValueError
        If the directionality is not a known value.
    """
    _, descending = resolve_directionality(directionality)
    return descending
