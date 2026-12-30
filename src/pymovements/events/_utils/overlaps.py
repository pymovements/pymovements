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
"""Resolve overlaps between event names in priority order."""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from operator import itemgetter

import polars

_Interval = tuple[int, int]
_IndexedInterval = tuple[int, int, int]


def _union(intervals: list[_Interval]) -> list[_Interval]:
    """Return disjoint, sorted bounds for the combined interval coverage."""
    merged: list[_Interval] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            previous_start, previous_end = merged[-1]
            merged[-1] = previous_start, max(previous_end, end)
        else:
            merged.append((start, end))
    return merged


def _subtract(start: int, end: int, covered: list[_Interval]) -> list[_Interval]:
    """Subtract sorted and disjoint higher-priority bounds from one interval."""
    fragments: list[_Interval] = []
    first = bisect_right(covered, start, key=itemgetter(1))
    for index in range(first, len(covered)):
        covered_start, covered_end = covered[index]
        if covered_start >= end:
            break
        if start < covered_start:
            fragments.append((start, covered_start))
        start = max(start, covered_end)
        if start >= end:
            break
    if start < end:
        fragments.append((start, end))
    return fragments


def priority_trims(
        frame: polars.DataFrame,
        priority: Sequence[str],
        trial_columns: Sequence[str],
        minimum_ms: float,
) -> dict[int, list[_Interval]]:
    """Map changed row indices to the surviving half-open bounds in microseconds."""
    indexed = frame.select(
        'name',
        polars.col('onset', 'duration').cast(polars.Int64),
        *([polars.struct(trial_columns).alias('trial')] if trial_columns else []),
    ).with_row_index()
    trials = indexed.partition_by('trial') if trial_columns else [indexed]

    trims: dict[int, list[_Interval]] = {}
    for trial in trials:
        by_name: dict[str, list[_IndexedInterval]] = {name: [] for name in priority}
        rows = trial.select('index', 'name', 'onset', 'duration').iter_rows()
        for row, name, start, duration in rows:
            if name in by_name and start is not None and duration is not None and duration > 0:
                by_name[name].append((row, start, start + duration))

        covered: list[_Interval] = []
        for intervals in by_name.values():
            surviving: list[_Interval] = []
            for row, start, end in intervals:
                fragments = _subtract(start, end, covered)
                if fragments != [(start, end)]:
                    fragments = [
                        (left, right) for left, right in fragments
                        if (right - left) / 1000 >= minimum_ms
                    ]
                    trims[row] = fragments
                surviving.extend(fragments)
            # Only earlier names can mask the current name, even if its own events overlap.
            covered = _union(covered + surviving)
    return trims
