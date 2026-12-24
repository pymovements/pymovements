# Copyright (c) 2026 The pymovements Project Authors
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
"""Provides helpers for ``polars.Duration`` time columns and scalar duration thresholds."""
from __future__ import annotations

import math
from datetime import timedelta
from numbers import Real

import numpy as np
import polars as pl


def duration_to_ms(column: str | pl.Series | pl.Expr) -> pl.Series | pl.Expr:
    """Convert a ``polars.Duration`` column to fractional milliseconds.

    This is the single source of truth for the Duration to millisecond conversion. Passing a
    :py:class:`polars.Series` returns a ``Float64`` series; passing a column name or an
    expression returns a :py:class:`polars.Expr`.

    Parameters
    ----------
    column: str | pl.Series | pl.Expr
        A Duration column, given as a series, an expression, or a column name.

    Returns
    -------
    pl.Series | pl.Expr
        The column expressed as fractional milliseconds. A series in, a series out;
        an expression or column name in, an expression out.
    """
    expr = pl.col(column) if isinstance(column, str) else column
    return expr.dt.total_microseconds() / 1000


def event_times_to_ms(frame: pl.DataFrame) -> pl.DataFrame:
    """Convert the ``onset`` and ``duration`` columns of an events frame to fractional milliseconds.

    Numeric time columns are returned as they are.

    Parameters
    ----------
    frame: pl.DataFrame
        An events frame with ``polars.Duration`` or numeric time columns.

    Returns
    -------
    pl.DataFrame
        The dataframe with ``onset`` and ``duration`` expressed as fractional milliseconds for
        ``polars.Duration`` columns.
    """
    if not isinstance(frame.schema['onset'], pl.Duration):
        return frame
    return frame.with_columns(duration_to_ms(pl.col('onset', 'duration')))


def numeric_to_duration_us(column: str | pl.Expr, time_unit: str) -> pl.Expr:
    """Return an expression converting a numeric time column to ``polars.Duration('us')``.

    Numeric values are interpreted according to ``time_unit`` and cast to microsecond
    ``polars.Duration``. Sub-microsecond fractions are rounded to the nearest microsecond
    rather than truncated, with exact half-microsecond ties rounded to the nearest even
    microsecond (polars ``round`` semantics). ``NaN`` values are mapped to null:
    ``polars.Duration`` has no NaN, so a missing time point is represented as null.

    Parameters
    ----------
    column: str | pl.Expr
        A numeric time column, given as an expression or a column name.
    time_unit: str
        The unit the numeric values are given in: ``'s'`` for seconds, ``'ms'`` for
        milliseconds or ``'us'`` for microseconds. Callers are expected to validate the unit
        up front (both :py:class:`~pymovements.Events` and :py:class:`~pymovements.Gaze` do),
        so it is not re-checked here.

    Returns
    -------
    pl.Expr
        The column converted to ``polars.Duration('us')``, with ``NaN`` mapped to null.
    """
    us_per_unit = {'s': 1_000_000, 'ms': 1_000, 'us': 1}
    expr = pl.col(column) if isinstance(column, str) else column
    # Map NaN to null before casting: Duration cannot hold NaN, and a NaN cast would raise.
    # Infinite values are left untouched so they still surface as an error rather than a null.
    return (
        expr.cast(pl.Float64).fill_nan(None) * us_per_unit[time_unit]
    ).round().cast(pl.Duration('us'))


def normalize_duration_to_us(column: str | pl.Expr, dtype: pl.Duration) -> pl.Expr:
    """Return an expression normalizing a ``polars.Duration`` column to microseconds.

    Millisecond and microsecond input is converted exactly. Nanosecond input is rounded to the
    nearest microsecond rather than truncated, with exact half-microsecond ties rounded to the
    nearest even microsecond. The rounding is exact over the whole nanosecond range.

    Parameters
    ----------
    column: str | pl.Expr
        A Duration column, given as an expression or a column name.
    dtype: pl.Duration
        The dtype of the input column, as found in the frame schema. It carries the unit the
        values are stored in.

    Returns
    -------
    pl.Expr
        The column cast to ``polars.Duration('us')`` with sub-microsecond values rounded.
    """
    expr = pl.col(column) if isinstance(column, str) else column
    if dtype.time_unit != 'ns':
        # Coarser units hold whole microseconds, so a plain cast is exact.
        return expr.cast(pl.Duration('us'))
    # Round half to even in integer arithmetic: a float division would lose precision beyond
    # 2**53 microseconds. The nanosecond count is the stored value, so it cannot overflow.
    nanoseconds = expr.dt.total_nanoseconds()
    whole_us = nanoseconds // 1000
    remainder_ns = nanoseconds - whole_us * 1000
    round_up = (remainder_ns > 500) | ((remainder_ns == 500) & (whole_us % 2 == 1))
    return (whole_us + round_up.cast(pl.Int64)).cast(pl.Duration('us'))


def time_column_to_duration_us(frame: pl.DataFrame, time_unit: str = 'ms') -> pl.DataFrame:
    """Return ``frame`` with its ``time`` column converted to ``polars.Duration('us')``.

    A numeric ``time`` column is interpreted according to ``time_unit``; a ``time`` column that
    already holds ``polars.Duration`` values is normalized to microseconds and ``time_unit`` is
    ignored. The frame must contain a ``time`` column.

    Parameters
    ----------
    frame: pl.DataFrame
        DataFrame carrying a ``time`` column to convert.
    time_unit: str
        The unit numeric ``time`` values are given in: ``'s'``, ``'ms'`` or ``'us'``.
        (default: ``'ms'``)

    Returns
    -------
    pl.DataFrame
        DataFrame whose ``time`` column is ``polars.Duration('us')``.
    """
    dtype = frame.schema['time']
    if isinstance(dtype, pl.Duration):
        if dtype != pl.Duration('us'):
            return frame.with_columns(normalize_duration_to_us('time', dtype))
        return frame
    return frame.with_columns(numeric_to_duration_us('time', time_unit))


def timesteps_to_numpy(timesteps: pl.Series) -> np.ndarray:
    """Convert a timesteps series to a numpy array of numeric time values.

    ``polars.Duration`` series are converted to fractional milliseconds, so detection
    functions receive the same millisecond-based timesteps as when called through
    :py:meth:`pymovements.Gaze.detect`. Numeric series are returned unchanged.

    Parameters
    ----------
    timesteps: pl.Series
        The timesteps series to convert.

    Returns
    -------
    np.ndarray
        The timesteps as a numpy array of numeric time values.

    Raises
    ------
    TypeError
        If the series is neither a Duration nor a numeric dtype.
    """
    if isinstance(timesteps.dtype, pl.Duration):
        return duration_to_ms(timesteps).to_numpy()

    numeric_dtypes = (pl.datatypes.FloatType, pl.datatypes.IntegerType)
    if not isinstance(timesteps.dtype, numeric_dtypes):
        raise TypeError(f'timesteps dtype must be float or int but is {timesteps.dtype}')
    return timesteps.to_numpy()


def normalize_timesteps(
        timesteps: list[int] | list[float] | np.ndarray | pl.Series | None,
        length: int,
        sampling_rate: float,
) -> np.ndarray:
    """Convert the timesteps input of a detection function to a flat numpy array.

    A ``polars.Series`` is converted with :py:func:`timesteps_to_numpy`, so ``polars.Duration``
    series arrive as fractional milliseconds. Any other array-like input is flattened as given.
    If ``timesteps`` is None, a grid of ``length`` samples spaced by the nominal interval of
    ``sampling_rate`` is returned, in milliseconds and starting at ``0``.
    The timesteps must be numeric and in ascending order. Repeated timesteps are allowed.

    Parameters
    ----------
    timesteps: list[int] | list[float] | np.ndarray | pl.Series | None
        The timesteps input of a detection function.
    length: int
        The number of samples, used for the grid if ``timesteps`` is None.
    sampling_rate: float
        The sampling rate in Hz, used for the grid if ``timesteps`` is None.

    Returns
    -------
    np.ndarray
        The timesteps as a flat numpy array of numeric time values.

    Raises
    ------
    TypeError
        If the timesteps are neither a Duration series nor of a numeric dtype.
    ValueError
        If the timesteps are not in ascending order, or if ``timesteps`` is None and the
        sampling rate is not positive.
    """
    if timesteps is None:
        return np.arange(length) * sampling_interval_ms(sampling_rate)
    if isinstance(timesteps, pl.Series):
        timesteps = timesteps_to_numpy(timesteps)
    timesteps = np.array(timesteps).flatten()
    if not np.issubdtype(timesteps.dtype, np.number):
        raise TypeError(f'timesteps dtype must be float or int but is {timesteps.dtype}')
    if np.any(np.diff(timesteps) < 0):
        raise ValueError('timesteps must be in ascending order')
    return timesteps


def sampling_interval_ms(sampling_rate: float) -> float:
    """Return the nominal interval between two samples in milliseconds.

    Parameters
    ----------
    sampling_rate: float
        The sampling rate in Hz.

    Returns
    -------
    float
        The nominal sampling interval ``1000 / sampling_rate`` in milliseconds.

    Raises
    ------
    ValueError
        If the sampling rate is not a number, or not a finite positive one.
    """
    # bool is a Real, so True would pass as a sampling rate of 1 Hz.
    if isinstance(sampling_rate, bool) or not isinstance(sampling_rate, Real):
        raise ValueError(f'sampling_rate must be a number, but is {sampling_rate!r}.')
    rate = float(sampling_rate)
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError(
            f'sampling_rate must be a finite positive number, but is {sampling_rate}.',
        )
    return 1000 / rate


def sampling_interval_us(sampling_rate: float) -> int:
    """Return the nominal interval between two samples in whole microseconds.

    This is the interval the ``polars.Duration('us')`` time columns of an events frame carry,
    rounded once so that every derivation from it agrees.

    Parameters
    ----------
    sampling_rate: float
        The sampling rate in Hz.

    Returns
    -------
    int
        The nominal sampling interval ``1_000_000 / sampling_rate``, rounded to microseconds.

    Raises
    ------
    ValueError
        If the sampling rate is not a number, or not a finite positive one.
    """
    return round(sampling_interval_ms(sampling_rate) * 1000)


def duration_threshold_to_ms(
        value: float | timedelta | np.timedelta64 | pl.Expr,
        name: str,
) -> float:
    """Return a duration threshold in milliseconds.

    Plain numbers are taken as milliseconds and returned unchanged. A
    :py:class:`datetime.timedelta` or :py:class:`numpy.timedelta64` is converted by its physical
    unit. A polars expression is evaluated and must yield a duration, as ``pl.duration(...)``
    does.

    Parameters
    ----------
    value: float | timedelta | np.timedelta64 | pl.Expr
        The threshold as a number of milliseconds, a timedelta or a polars duration expression.
    name: str
        The parameter name, used in error messages.

    Returns
    -------
    float
        The threshold in milliseconds. Numbers are returned as given.

    Raises
    ------
    TypeError
        If ``value`` is a bool, or neither a number, a timedelta nor a polars expression, or if
        the expression cannot be evaluated on its own or does not evaluate to a single duration.
    ValueError
        If ``value`` is a ``numpy.timedelta64`` not-a-time or a null duration.
    """
    if isinstance(value, bool):
        raise TypeError(f'{name} must be a number, not a bool: {value}')
    if isinstance(value, np.timedelta64):
        if np.isnat(value):
            raise ValueError(f'{name} must not be NaT')
        return float(value / np.timedelta64(1, 'ms'))
    # numpy registers timedelta64 as an integer type, so the number check comes after it.
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, pl.Expr):
        try:
            evaluated = pl.select(value).to_series()
        except pl.exceptions.PolarsError as error:
            raise TypeError(
                f'{name} expression must be a duration literal such as pl.duration(...) but '
                f'cannot be evaluated on its own: {error}',
            ) from error
        if not isinstance(evaluated.dtype, pl.Duration) or len(evaluated) != 1:
            raise TypeError(
                f'{name} expression must evaluate to a single duration but evaluates to '
                f'{evaluated.dtype} of length {len(evaluated)}: {evaluated.to_list()}',
            )
        # Reading nanoseconds keeps the resolution a Python timedelta would truncate.
        nanoseconds = evaluated.dt.total_nanoseconds().item()
        if nanoseconds is None:
            raise ValueError(f'{name} must not be null')
        return nanoseconds / 1_000_000
    if isinstance(value, timedelta):
        return value / timedelta(milliseconds=1)
    raise TypeError(
        f'{name} must be a number, a timedelta or a polars duration expression but is of type '
        f'{type(value).__name__}: {value}',
    )


def durations_to_ms(frame: pl.DataFrame) -> pl.DataFrame:
    """Convert all Duration columns of a dataframe to numeric milliseconds.

    Duration columns are converted to Float64 millisecond values. Columns
    holding only whole milliseconds are narrowed to Int64 afterwards.

    Parameters
    ----------
    frame: pl.DataFrame
        DataFrame whose Duration columns should be converted.

    Returns
    -------
    pl.DataFrame
        DataFrame with Duration columns converted to numeric milliseconds.
    """
    duration_columns = [
        column for column in frame.columns
        if isinstance(frame.schema[column], pl.Duration)
    ]
    if not duration_columns:
        return frame

    frame = frame.with_columns(
        [
            duration_to_ms(column).alias(column)
            for column in duration_columns
        ],
    )

    # Convert to int if possible.
    for column in duration_columns:
        all_whole = frame.select(
            pl.col(column).round().eq(pl.col(column)).all(),
        ).item()
        if all_whole:
            frame = frame.with_columns(pl.col(column).cast(pl.Int64))

    return frame
