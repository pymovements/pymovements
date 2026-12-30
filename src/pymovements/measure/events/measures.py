# Copyright (c) 2023-2026 The pymovements Project Authors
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
"""Provides functions for calculating event properties."""
from __future__ import annotations

from collections.abc import Callable

import polars as pl

from pymovements._utils.time import sampling_interval_us

EVENT_MEASURES: dict[str, Callable] = {}


def register_event_measure(function: Callable) -> Callable:
    """Register an event measure.

    Parameters
    ----------
    function: Callable
        Function to be registered as a valid property.

    Returns
    -------
    Callable
        The function that was passed as an argument.
    """
    EVENT_MEASURES[function.__name__] = function
    return function


@register_event_measure
def duration(*, offsets_inclusive: bool, sampling_rate: float | None = None) -> pl.Expr:
    """Duration of an event, derived from its onset and offset.

    The duration is ``offset - onset``, plus one sampling interval when the offset is the
    timestamp of the last sample. It is written as a ``polars.Duration('us')`` column from the
    onset and offset columns of an events frame, overwriting a stored duration. With the same
    convention on both, :py:func:`offset` followed by this measure returns the stored durations
    for every event lasting at least one sampling interval. An impulse has no inclusive offset,
    so its ``null`` inclusive offset gives a ``null`` duration.

    Parameters
    ----------
    offsets_inclusive: bool
        The convention of the offset column, as declared on
        :py:class:`~pymovements.Events`: ``True`` if the offset is the timestamp of the last
        sample, which needs the sampling rate, ``False`` if it is the end of the event.
    sampling_rate: float | None
        The sampling rate in Hz. Required with ``offsets_inclusive=True``, ignored otherwise.
        (default: None)

    Returns
    -------
    pl.Expr
        The duration of the event.

    Raises
    ------
    ValueError
        If ``offsets_inclusive`` is ``True`` and no ``sampling_rate`` is given.

    Examples
    --------
    Two events on a 1 kHz grid whose offsets are the timestamps of their last samples. Under the
    inclusive convention the duration is one sampling interval longer than the span from onset
    to offset. Under the exclusive convention the offsets are read as the end of each event, so
    the durations come out one interval short:

    >>> import polars as pl
    >>> from pymovements.measure.events import duration
    >>> events = pl.DataFrame(
    ...     {'onset': [0, 10_000], 'offset': [4_000, 12_000]},
    ... ).cast(pl.Duration('us'))
    >>> events.with_columns(duration(offsets_inclusive=True, sampling_rate=1000))
    shape: (2, 3)
    ┌──────────────┬──────────────┬──────────────┐
    │ onset        ┆ offset       ┆ duration     │
    │ ---          ┆ ---          ┆ ---          │
    │ duration[μs] ┆ duration[μs] ┆ duration[μs] │
    ╞══════════════╪══════════════╪══════════════╡
    │ 0µs          ┆ 4ms          ┆ 5ms          │
    │ 10ms         ┆ 12ms         ┆ 3ms          │
    └──────────────┴──────────────┴──────────────┘
    >>> events.with_columns(duration(offsets_inclusive=False))
    shape: (2, 3)
    ┌──────────────┬──────────────┬──────────────┐
    │ onset        ┆ offset       ┆ duration     │
    │ ---          ┆ ---          ┆ ---          │
    │ duration[μs] ┆ duration[μs] ┆ duration[μs] │
    ╞══════════════╪══════════════╪══════════════╡
    │ 0µs          ┆ 4ms          ┆ 4ms          │
    │ 10ms         ┆ 12ms         ┆ 2ms          │
    └──────────────┴──────────────┴──────────────┘
    """
    result = pl.col('offset') - pl.col('onset')
    if offsets_inclusive:
        if sampling_rate is None:
            raise ValueError(
                'offsets_inclusive=True requires a sampling_rate: '
                'duration = offset - onset + 1 / sampling_rate.',
            )
        result = result + pl.duration(microseconds=sampling_interval_us(sampling_rate))
    return result.alias('duration')


@register_event_measure
def offset(*, inclusive: bool, sampling_rate: float | None = None) -> pl.Expr:
    """Offset of an event, derived from its onset and duration.

    The offset is the timestamp of the last sample of the event, ``onset + duration`` minus one
    sampling interval, or the end of the event, ``onset + duration``, one past the last sample.
    Both are written as a ``polars.Duration('us')`` column from the onset and duration columns
    of an events frame.

    Parameters
    ----------
    inclusive: bool
        If ``True``, the offset is the timestamp of the last sample, which needs the sampling
        rate. An event with a duration of ``0`` or ``null`` has no last sample, so its offset
        is ``null``. If ``False``, the offset is the end of the event, which is the onset
        itself for a duration of ``0`` and needs no sampling rate. Use ``inclusive=False``
        for exact-boundary events, whose start and end times are exact and not tied to
        samples.
    sampling_rate: float | None
        The sampling rate in Hz. Required with ``inclusive=True``, ignored otherwise.
        (default: None)

    Returns
    -------
    pl.Expr
        The offset of the event.

    Raises
    ------
    ValueError
        If ``inclusive`` is ``True`` and no ``sampling_rate`` is given.

    Examples
    --------
    A 5 ms event and an event of zero duration on a 1 kHz grid. The inclusive offset is the
    timestamp of the last sample. An event of zero duration has no last sample, so its inclusive
    offset is null. The exclusive offset is the end of the event, which for zero duration is the
    onset:

    >>> import polars as pl
    >>> from pymovements.measure.events import offset
    >>> events = pl.DataFrame(
    ...     {'onset': [0, 10_000], 'duration': [5_000, 0]},
    ... ).cast(pl.Duration('us'))
    >>> events.with_columns(offset(inclusive=True, sampling_rate=1000))
    shape: (2, 3)
    ┌──────────────┬──────────────┬──────────────┐
    │ onset        ┆ duration     ┆ offset       │
    │ ---          ┆ ---          ┆ ---          │
    │ duration[μs] ┆ duration[μs] ┆ duration[μs] │
    ╞══════════════╪══════════════╪══════════════╡
    │ 0µs          ┆ 5ms          ┆ 4ms          │
    │ 10ms         ┆ 0µs          ┆ null         │
    └──────────────┴──────────────┴──────────────┘
    >>> events.with_columns(offset(inclusive=False))
    shape: (2, 3)
    ┌──────────────┬──────────────┬──────────────┐
    │ onset        ┆ duration     ┆ offset       │
    │ ---          ┆ ---          ┆ ---          │
    │ duration[μs] ┆ duration[μs] ┆ duration[μs] │
    ╞══════════════╪══════════════╪══════════════╡
    │ 0µs          ┆ 5ms          ┆ 5ms          │
    │ 10ms         ┆ 0µs          ┆ 10ms         │
    └──────────────┴──────────────┴──────────────┘
    """
    end = pl.col('onset') + pl.col('duration')
    if not inclusive:
        return end.alias('offset')
    if sampling_rate is None:
        raise ValueError(
            'inclusive=True requires a sampling_rate: the inclusive offset is '
            'onset + duration - 1 / sampling_rate.',
        )
    # The same rounded interval the constructor adds, so the round trip through the duration
    # measure is exact.
    sampling_interval = pl.duration(microseconds=sampling_interval_us(sampling_rate))
    result = (
        pl.when(pl.col('duration') > pl.duration(microseconds=0))
        .then(end - sampling_interval)
        .otherwise(None)
    )
    return result.alias('offset')
