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
"""Provides gap bridging for event sequences."""
from __future__ import annotations

import datetime

import numpy as np
import polars as pl

from pymovements._utils.time import duration_threshold_to_ms
from pymovements.events.events import Events
from pymovements.synthetic._utils import check_not_negative
from pymovements.synthetic._utils import ordered_frame
from pymovements.synthetic._utils import previous_end


def bridge_gaps(
        events: Events,
        *,
        max_gap: float | datetime.timedelta | np.timedelta64 | pl.Expr | None = None,
) -> Events:
    """Return the events with each gap between two consecutive events filled by a saccade.

    A detected fixation sequence has gaps, since the saccades between the fixations are not part
    of it. Bridging is opt-in, because not every gap is a saccade: a long gap is more likely a
    blink or data loss, and ``max_gap`` leaves such gaps untouched. Events with trial columns are
    bridged per trial, so no saccade spans two trials.

    Parameters
    ----------
    events: Events
        The events to bridge. They are not modified.
    max_gap: float | datetime.timedelta | np.timedelta64 | pl.Expr | None
        The longest gap that is bridged, or ``None`` to bridge every gap. A plain number is in
        milliseconds. A :py:class:`datetime.timedelta`, a :py:class:`numpy.timedelta64` or a
        polars duration expression such as ``pl.duration(milliseconds=100)`` is converted to
        milliseconds. (default: None)

    Returns
    -------
    Events
        The events sorted by trial and onset, with a ``'saccade'`` for each bridged gap. Columns
        beyond name, onset, duration and trial are null for the inserted saccades, ``offset``
        included.

    Raises
    ------
    TypeError
        If ``max_gap`` is neither a number, a timedelta nor a polars duration expression.
    ValueError
        If ``max_gap`` is negative, not finite, or a not-a-time or null duration, or if two
        events of a trial overlap.

    Examples
    --------
    >>> import pymovements as pm
    >>> fixations = pm.Events(
    ...     name=['fixation', 'fixation', 'fixation'],
    ...     onsets=[0, 300, 2400],
    ...     durations=[250, 260, 300],
    ... )
    >>> pm.synthetic.bridge_gaps(fixations, max_gap=100).frame['name'].to_list()
    ['fixation', 'saccade', 'fixation', 'fixation']

    The threshold can also be a ``timedelta`` or a polars duration literal:

    >>> import polars as pl
    >>> bridged = pm.synthetic.bridge_gaps(fixations, max_gap=pl.duration(milliseconds=100))
    >>> bridged.frame['name'].to_list()
    ['fixation', 'saccade', 'fixation', 'fixation']
    """
    if max_gap is not None:
        max_gap = duration_threshold_to_ms(max_gap, 'max_gap')
        max_gap = check_not_negative(max_gap, 'max_gap')

    trial_columns = events.trial_columns or []
    frame = ordered_frame(events)

    gap = pl.col('onset') - pl.col('previous_end')
    bridged = gap > pl.duration(microseconds=0)
    if max_gap is not None:
        bridged = bridged & (gap <= pl.duration(microseconds=round(max_gap * 1000)))

    frame_with_previous = frame.with_columns(previous_end=previous_end(trial_columns))
    saccades = frame_with_previous.filter(bridged).select(
        *trial_columns,
        name=pl.lit('saccade'),
        onset=pl.col('previous_end'),
        duration=gap,
    )

    combined = pl.concat([frame, saccades], how='diagonal_relaxed').sort(
        [*trial_columns, 'onset'], maintain_order=True,
    )

    return Events._rebuild(  # pylint: disable=protected-access
        combined,
        trial_columns=events.trial_columns,
        metadata=events.metadata,
    )
