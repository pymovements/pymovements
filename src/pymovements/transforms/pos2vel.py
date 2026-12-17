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
"""Module for py:func:`pymovements.transforms.pos2vel`."""
from __future__ import annotations

import polars as pl

from pymovements.transforms.library import register_transform
from pymovements.transforms.savitzky_golay import savitzky_golay


@register_transform
def pos2vel(
        *,
        sampling_rate: float,
        method: str,
        n_components: int,
        degree: int | None = None,
        window_length: int | None = None,
        padding: str | float | int | None = None,
        position_column: str = 'position',
        velocity_column: str = 'velocity',
) -> pl.Expr:
    """Compute velocity data from positional data.

    Parameters
    ----------
    sampling_rate: float
        Sampling rate of input time series in Hz.
    method: str
        The method to use for velocity calculation.
    n_components: int
        Number of components in the input column.
    degree: int | None
        The degree of the polynomial to use. This has only an effect if using ``savitzky_golay`` as
        calculation method. (default: None)
    window_length: int | None
        The window size to use in number of samples. This has only an effect if using
        ``savitzky_golay`` as calculation method. (default: None)
    padding: str | float | int | None
        Only used by ``savitzky_golay``. The default fits the polynomial at each edge and requires
        at least ``window_length`` samples per series. Pass ``'nearest'`` to repeat edge values.
    position_column: str
        The input position column name. (default: 'position')
    velocity_column: str
        The output velocity column name. (default: 'velocity')

    Returns
    -------
    pl.Expr
        The respective polars expression computing velocities in input position units per second
        (e.g., deg/s or px/s).

    Notes
    -----
    Velocity is computed using ``sampling_rate`` (in Hz), so the resulting time unit is seconds
    regardless of the unit of any ``time`` column.

    The available methods are:

    * ``savitzky_golay``: Fit a polynomial over a window of fixed length. See
      :py:func:`~pymovements.transforms.savitzky_golay`.
    * ``fivepoint``: Use the two preceding and two subsequent samples. The first and last two
      samples are null.
    * ``smooth``: Use the five-point calculation with Microsaccade Toolbox 0.9 boundaries.
      The first and last samples are zero. The second and second-to-last use ``neighbors``.
    * ``neighbors``: Use the preceding and subsequent samples. The first and last are null.
    * ``preceding``: Use the current and preceding sample. The first is null.
    """
    if method == 'preceding':
        return pl.concat_list(
            [
                pl.col(position_column).list.get(component)
                .diff(n=1, null_behavior='ignore') * sampling_rate
                for component in range(n_components)
            ],
        ).alias(velocity_column)

    if method == 'neighbors':
        return pl.concat_list(
            [
                (
                    pl.col(position_column).shift(n=-1).list.get(component)
                    - pl.col(position_column).shift(n=1).list.get(component)
                ) * (sampling_rate / 2)
                for component in range(n_components)
            ],
        ).alias(velocity_column)

    if method in {'fivepoint', 'smooth'}:
        positions = pl.col(position_column)
        index = pl.int_range(0, pl.len())
        components = []
        for component in range(n_components):
            position = positions.list.get(component)
            previous = position.shift(1)
            following = position.shift(-1)
            # The means of the two pairs are three samples apart.
            velocity = (position.shift(-2) + following - previous - position.shift(2)) * (
                sampling_rate / 6
            )
            if method == 'smooth':
                velocity = (
                    pl.when((index == 0) | (index == pl.len() - 1)).then(0.0)
                    .when((index == 1) | (index == pl.len() - 2))
                    .then((following - previous) * (sampling_rate / 2))
                    .otherwise(velocity)
                )
            components.append(velocity)
        return pl.concat_list(components).alias(velocity_column)

    if method == 'savitzky_golay':
        if window_length is None:
            raise TypeError("'window_length' must not be none for method 'savitzky_golay'")
        if degree is None:
            raise TypeError("'degree' must not be none for method 'savitzky_golay'")

        return savitzky_golay(
            window_length=window_length,
            degree=degree,
            sampling_rate=sampling_rate,
            padding=padding,
            derivative=1,
            n_components=n_components,
            input_column=position_column,
            output_column=velocity_column,
        )

    supported_methods = ['preceding', 'neighbors', 'fivepoint', 'smooth', 'savitzky_golay']
    raise ValueError(
        f"Unknown method '{method}'. Supported methods are: {supported_methods}",
    )
