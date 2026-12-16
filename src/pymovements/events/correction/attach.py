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
"""Provides the attach drift correction algorithm."""
from __future__ import annotations

from collections.abc import Sequence

import polars as pl

from pymovements.events.correction._utils import Axis
from pymovements.events.correction._utils import location_coordinate
from pymovements.events.correction._utils import nearest_line_y
from pymovements.events.correction._utils import to_line_values


def attach(
    line_ys: pl.Series | Sequence[float],
    *,
    line_axis: Axis = 'y',
    location: str | pl.Expr = 'location',
) -> pl.Expr:
    """Attach each fixation to the closest text line center.

    Each fixation is corrected in isolation, making attach the most basic of the drift
    correction algorithms.

    Reference: :cite:p:`Carr2022`.

    Parameters
    ----------
    line_ys: pl.Series | Sequence[float]
        Vertical y-coordinates (midlines) of lines of text.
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
    their centers at y = 100 and 200 snaps each y-coordinate onto its closest line
    center:

    >>> import polars as pl
    >>> from pymovements.events.correction import attach
    >>> fixations = pl.DataFrame({
    ...     'location': [[100.0, 108.0], [150.0, 95.0], [100.0, 210.0], [150.0, 195.0]],
    ... })
    >>> fixations.select(attach([100.0, 200.0]))
    shape: (4, 1)
    ┌──────────┐
    │ y_attach │
    │ ---      │
    │ f64      │
    ╞══════════╡
    │ 100.0    │
    │ 100.0    │
    │ 200.0    │
    │ 200.0    │
    └──────────┘
    """
    line_values = to_line_values(line_ys)
    return nearest_line_y(
        location_coordinate(location, line_axis), line_values,
    ).alias('y_attach')
