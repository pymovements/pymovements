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
"""Provides the regress drift correction algorithm."""
from __future__ import annotations

import importlib
from collections.abc import Callable
from collections.abc import Sequence
from functools import partial

import numpy as np
import polars as pl

from pymovements.events.correction._utils import Axis
from pymovements.events.correction._utils import locations_to_lists
from pymovements.events.correction._utils import map_locations
from pymovements.events.correction._utils import to_line_values


def regress(
    line_ys: pl.Series | Sequence[float],
    *,
    k_bounds: tuple[float, float] = (-0.1, 0.1),
    o_bounds: tuple[float, float] = (-50, 50),
    s_bounds: tuple[float, float] = (1, 20),
    line_axis: Axis = 'y',
    location: str | pl.Expr = 'location',
) -> pl.Expr:
    """Fit linear regression parameters (slope, offset, std) to align fixations to lines.

    Each fixation is assigned to the text line with the highest likelihood under the
    fitted regression model.

    Reference: :cite:p:`Cohen2013,Carr2022`.

    Parameters
    ----------
    line_ys: pl.Series | Sequence[float]
        Vertical y-coordinates (midlines) of lines of text.
    k_bounds: tuple[float, float]
        Slope bounds. (default: (-0.1, 0.1))
    o_bounds: tuple[float, float]
        Offset bounds. (default: (-50, 50))
    s_bounds: tuple[float, float]
        Standard deviation bounds. (default: (1, 20))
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

    Examples
    --------
    Correcting fixations of a single trial that drift away from two lines of text with
    their centers at y = 100 and 200 assigns each fixation to its likeliest line under
    the fitted regression model:

    >>> import polars as pl
    >>> from pymovements.events.correction import regress
    >>> fixations = pl.DataFrame({
    ...     'location': [[100.0, 108.0], [150.0, 95.0], [100.0, 210.0], [150.0, 195.0]],
    ... })
    >>> fixations.select(regress([100.0, 200.0]))
    shape: (4, 1)
    ┌───────────┐
    │ y_regress │
    │ ---       │
    │ f64       │
    ╞═══════════╡
    │ 100.0     │
    │ 100.0     │
    │ 200.0     │
    │ 200.0     │
    └───────────┘
    """
    line_values = to_line_values(line_ys)
    core = partial(
        _regress_core,
        line_values=line_values,
        line_axis=line_axis,
        k_bounds=k_bounds,
        o_bounds=o_bounds,
        s_bounds=s_bounds,
    )
    return map_locations(location, core, 'y_regress')


def _regress_core(
    locations: pl.Series,
    *,
    line_values: list[float],
    line_axis: Axis,
    k_bounds: tuple[float, float],
    o_bounds: tuple[float, float],
    s_bounds: tuple[float, float],
) -> pl.Series:
    """Fit the regression parameters for a single trial and pick the likeliest lines."""
    scipy_optimize = importlib.import_module('scipy.optimize')

    x_values, y_values = locations_to_lists(locations)
    if line_axis == 'x':
        x_values, y_values = y_values, x_values
    densities_of = partial(
        _line_log_densities,
        x_values=x_values,
        y_values=y_values,
        line_values=line_values,
        k_bounds=k_bounds,
        o_bounds=o_bounds,
        s_bounds=s_bounds,
    )
    objective = partial(_negative_log_likelihood, densities_of=densities_of)
    best_fit = scipy_optimize.minimize(objective, [0, 0, 0])
    densities = densities_of(best_fit.x)
    corrected_y = [
        line_values[max(range(len(line_values)), key=list(fixation).__getitem__)]
        for fixation in zip(*densities)
    ]
    return pl.Series(corrected_y)


def _line_log_densities(
    params: Sequence[float],
    *,
    x_values: list[float],
    y_values: list[float],
    line_values: list[float],
    k_bounds: tuple[float, float],
    o_bounds: tuple[float, float],
    s_bounds: tuple[float, float],
) -> list[np.ndarray]:
    """Per-line log-densities of observing the fixation y-values."""
    scipy_stats = importlib.import_module('scipy.stats')

    slope = k_bounds[0] + (k_bounds[1] - k_bounds[0]) * scipy_stats.norm.cdf(params[0])
    offset = o_bounds[0] + (o_bounds[1] - o_bounds[0]) * scipy_stats.norm.cdf(params[1])
    deviation = s_bounds[0] + (s_bounds[1] - s_bounds[0]) * scipy_stats.norm.cdf(params[2])
    predicted_y = [x * slope for x in x_values]
    return [
        scipy_stats.norm.logpdf(
            y_values,
            [predicted + line_y + offset for predicted in predicted_y],
            deviation,
        )
        for line_y in line_values
    ]


def _negative_log_likelihood(
    params: Sequence[float],
    *,
    densities_of: Callable[[Sequence[float]], list[np.ndarray]],
) -> float:
    """Negative log-likelihood of the fixation y-values under the fitted parameters."""
    densities = densities_of(params)
    return -sum(max(fixation) for fixation in zip(*densities))
