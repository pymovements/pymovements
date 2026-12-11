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
"""Validation checks for individual :py:class:`~pymovements.Events` objects."""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from pymovements.validation import CheckResult

if TYPE_CHECKING:
    from pymovements.events.events import Events


def check_onsets_sorted(
        events: Events | pl.DataFrame,
        source_path: str = '',
        *,
        partition_columns: list[str] | None = None,
) -> CheckResult:
    """Check that onsets are non-decreasing within each event sequence.

    Parameters
    ----------
    events : Events | pl.DataFrame
        Events to check, or a frame with an ``onset`` column.
    source_path : str
        Optional file path to include in the result.
    partition_columns : list[str] | None
        Columns identifying independent sequences. The default uses
        :attr:`~pymovements.Events.trial_columns` for an ``Events`` object and
        treats a frame as one sequence. Pass an empty list to check one sequence.

    Returns
    -------
    CheckResult
        Severity ``'fail'`` if onset order decreases in a sequence, ``'error'`` if
        required columns are missing, and ``'pass'`` otherwise.
    """
    if isinstance(events, pl.DataFrame):
        frame = events
    else:
        frame = events.frame
        if partition_columns is None:
            partition_columns = events.trial_columns

    columns = partition_columns or []
    code = 'onsets_sorted'
    sources = [source_path] if source_path else []
    missing = [column for column in ('onset', *columns) if column not in frame.columns]
    if missing:
        return CheckResult(code, 'error', f'Required columns missing: {missing!r}.', sources)
    if frame.is_empty():
        return CheckResult(code, 'pass', 'The event frame is empty.', sources)

    decreasing = pl.col('onset').diff() < 0
    if columns:
        offending = (
            frame.filter(decreasing.over(columns))
            .select(columns)
            .unique(maintain_order=True)
            .to_dicts()
        )
        if offending:
            message = f'Onsets not sorted in {len(offending)} sequence(s): {offending!r}.'
            return CheckResult(code, 'fail', message, sources)
    elif frame.select(decreasing.any()).item():
        return CheckResult(code, 'fail', 'Onsets not sorted in the event sequence.', sources)

    return CheckResult(code, 'pass', 'Onsets are sorted within each event sequence.', sources)
