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
"""Provides detection of blinks from the pupil signal."""
from __future__ import annotations

import datetime
import math
from collections.abc import Sequence

import numpy
import polars

from pymovements._utils import checks
from pymovements._utils.time import duration_threshold_to_ms
from pymovements._utils.time import normalize_timesteps
from pymovements._utils.time import sampling_interval_ms
from pymovements.events.detection.library import register_event_detection
from pymovements.events.events import Events
from pymovements.transforms.numpy import consecutive


@register_event_detection
def blink(
        pupil: list[float] | numpy.ndarray | polars.Series,
        *,
        timesteps: list[int] | numpy.ndarray | polars.Series | None = None,
        delta: float | None = None,
        minimum_duration: float | datetime.timedelta | numpy.timedelta64 | polars.Expr = 50,
        maximum_duration: float | datetime.timedelta | numpy.timedelta64 | polars.Expr | None = 500,
        minimum_gap: float | datetime.timedelta | numpy.timedelta64 | polars.Expr = 5,
        minimum_candidates_around_gap: tuple[int, int] | int = 2,
        name: str = 'blink',
        sampling_rate: float,
) -> Events:
    """Detect blinks from the pupil signal.

    The blink detection algorithm consists of three main stages. The implementation is inspired by
    :cite:p:`PupilPre`, which adapts the velocity-based method described in :cite:p:`Hershman2018`.

    **Stage 1 — Flag pupil loss:** All samples where the pupil value is NaN or zero (common
    blink indicators in eye-tracking data) are candidate_mask as blink candidates.

    **Stage 2 — Flag abrupt pupil changes:**: Each sample i+1 is masked as blink candidate if the
    absolute difference between consecutive pupil samples i, i+1 exceeds a ``delta`` threshold.
    If ``delta`` is ``None``, it is automatically estimated as 5 times the 95th percentile of valid
    absolute differences (non-zero, not NaN) .

    **Stage 3 — Combine blink candidates:** Combine consecutive blink candidates if the unflagged
    gap between them spans at most ``minimum_gap``. Candidates are only combined if at least
    ``minimum_candidates_around_gap`` flagged samples lie on each side of the gap.

    Blink events shorter than ``minimum_duration`` and longer than ``maximum_duration`` are
    discarded. Following :cite:p:`Nystrom2024` typical blinks last 50–500 ms.

    Parameters
    ----------
    pupil: list[float] | numpy.ndarray | polars.Series
        shape (N,)
        Continuous 1D pupil size time series (e.g., diameter or area).
    timesteps: list[int] | numpy.ndarray | polars.Series | None
        shape (N,)
        Corresponding continuous 1D timestep time series. If None, the timesteps are built
        from ``sampling_rate`` as a grid in milliseconds starting at ``0``.
        (default: None)
    delta: float | None
        Threshold on absolute pupil difference for flagging rapid changes, in the same unit as
        ``pupil``. If None, it is auto-estimated as ``5 * numpy.nanpercentile(abs_diff, 95)`` from
        valid absolute differences.
        (default: None)
    minimum_duration: float | datetime.timedelta | numpy.timedelta64 | polars.Expr
        Minimum blink duration. A plain number is in the units used in ``timesteps``, which are
        milliseconds for a ``polars.Duration`` timesteps series and for ``timesteps=None``. A
        :py:class:`datetime.timedelta`, a :py:class:`numpy.timedelta64` or a polars duration
        expression such as ``pl.duration(milliseconds=50)`` is converted to milliseconds, which
        presumes millisecond ``timesteps``.
        (default: 50)
    maximum_duration: float | datetime.timedelta | numpy.timedelta64 | polars.Expr | None
        Maximum blink duration, in the same forms and units as ``minimum_duration``.
        Set to None to disable the upper bound.
        (default: 500)
    minimum_gap: float | datetime.timedelta | numpy.timedelta64 | polars.Expr
        Minimum gap in-between two blinks in milliseconds, as a plain number or in one of the
        duration forms of ``minimum_duration``. The gap is in milliseconds for ``timesteps`` in any
        unit. Unflagged runs spanning at most this long are absorbed into the surrounding blink.
        Set to 0 to disable the merging.
        (default: 5)
    minimum_candidates_around_gap: tuple[int, int] | int
        Minimum number of candidate samples required on each side of a gap for it to be absorbed. If
        a tuple is provided the values are used for the number of left and right candidates
        respectively. If an integer is provided the number of candidate samples required is
        symmetric.
        (default: (2, 2))
    name: str
        Name for detected events in Events. (default: 'blink')
    sampling_rate: float
        Sampling rate of the signal in Hz. Each sample covers the nominal interval
        ``1000 / sampling_rate`` milliseconds, which is added to the duration of every event
        and written to the sampling-rate entry of the events metadata.

    Returns
    -------
    Events
        A dataframe with detected blink events as rows.

    Raises
    ------
    TypeError
        If minimum_candidates_around_gap is neither an int nor a sequence of int.
        If timesteps is neither a Duration series nor of a numeric dtype
        If minimum_duration, maximum_duration or minimum_gap is neither a number, a timedelta
        nor a polars duration expression.
    ValueError
        If pupil is not 1D.
        If pupil and timesteps have different lengths.
        If timesteps are not in ascending order.
        If sampling_rate is not positive.
        If delta is not positive.
        If minimum_duration, maximum_duration or minimum_gap is a not-a-time or null duration.
        If minimum_duration is not positive.
        If maximum_duration is not positive or less than minimum_duration.
        If minimum_gap is negative or NaN.
    """
    minimum_duration = duration_threshold_to_ms(minimum_duration, 'minimum_duration')
    if maximum_duration is not None:
        maximum_duration = duration_threshold_to_ms(maximum_duration, 'maximum_duration')
    minimum_gap = duration_threshold_to_ms(minimum_gap, 'minimum_gap')
    numeric_dtypes = polars.datatypes.FloatType, polars.datatypes.IntegerType

    if isinstance(pupil, polars.Series):
        if not isinstance(pupil.dtype, numeric_dtypes):
            raise TypeError(f'pupil dtype must be float or int but is {pupil.dtype}')
        pupil = pupil.to_numpy()
    pupil = numpy.array(pupil, dtype=float)

    if pupil.ndim != 1:
        raise ValueError(
            f'pupil must be a 1D array, but got array with shape {pupil.shape}',
        )

    timesteps = normalize_timesteps(timesteps, length=len(pupil), sampling_rate=sampling_rate)
    checks.check_is_length_matching(pupil=pupil, timesteps=timesteps)

    sampling_interval = sampling_interval_ms(sampling_rate)

    if delta is not None and delta <= 0:
        raise ValueError(
            f'delta must be positive, but got {delta}',
        )

    if minimum_duration < 0:
        raise ValueError(
            f'minimum_duration must not be negative, but got {minimum_duration}',
        )

    if maximum_duration is not None:
        if maximum_duration < 1:
            raise ValueError(
                f'maximum_duration must be positive or None, but got {maximum_duration}',
            )
        if maximum_duration < minimum_duration:
            raise ValueError(
                f'maximum_duration must be >= minimum_duration, but got '
                f'maximum_duration={maximum_duration} < minimum_duration={minimum_duration}',
            )

    # The negated comparison also rejects NaN, which would compare false against every run length.
    if not minimum_gap >= 0:
        raise ValueError(
            f'minimum_gap must not be negative or NaN, but got {minimum_gap}',
        )

    if isinstance(minimum_candidates_around_gap, int):
        minimum_candidates_around_gap = (
            minimum_candidates_around_gap, minimum_candidates_around_gap,
        )
    elif isinstance(minimum_candidates_around_gap, Sequence):
        if not all(isinstance(d, int) for d in minimum_candidates_around_gap):
            raise TypeError(
                'minimum_candidates_around_gap must be an int or a sequence of int'
                f' but is {repr(minimum_candidates_around_gap)}',
            )
        if len(minimum_candidates_around_gap) != 2:
            raise ValueError(
                'minimum_candidates_around_gap must be an int or a sequence of length 2'
                f' but is {len(minimum_candidates_around_gap)}',
            )
    else:
        raise TypeError(
            'minimum_candidates_around_gap must be an int or a sequence of int'
            f' but is {repr(minimum_candidates_around_gap)}',
        )

    if len(pupil) == 0:
        return Events(
            name=name, onsets=[], durations=[],
            sampling_rate=sampling_rate,
        )

    # Stage 1: Flag all samples with pupil loss as blink candidates.
    candidate_mask = numpy.isnan(pupil) | (pupil == 0)

    # Stage 2: Flag pupil changes that exceed delta threshold.
    # Compute absolute sample differences. Prepend nan sample to preserve array shape.
    abs_diff = numpy.abs(numpy.diff(pupil, prepend=numpy.nan))

    # NaN diff values (from NaN pupil values) are ignored for calculating delta.
    valid_diff = abs_diff[~numpy.isnan(abs_diff)]
    if delta is None and len(valid_diff) > 0:
        delta = 5.0 * numpy.nanpercentile(valid_diff, 95)

    if delta is not None and len(valid_diff) > 0:
        # Flag sample i+1 if abs(pupil[i+1] - pupil[i]) > delta
        exceeds_mask = abs_diff > delta
        candidate_mask = candidate_mask | exceeds_mask

    # Stage 3: Combine blink candidates with a gap of at most the minimum gap in-between.
    if minimum_gap:
        minimum_gap_samples = minimum_gap / sampling_interval
        candidate_mask = _merge_blink_candidates(
            candidate_mask, minimum_gap_samples, minimum_candidates_around_gap,
        )

    # Group consecutive candidate_mask samples into events
    candidate_indices = numpy.where(candidate_mask)[0]

    if len(candidate_indices) == 0:
        return Events(
            name=name, onsets=[], durations=[],
            sampling_rate=sampling_rate,
        )

    candidates = consecutive(arr=candidate_indices)

    # Filter all candidates by duration (in unit of timesteps array), each sample covering
    # the nominal interval.
    if minimum_duration:
        candidates = [
            c_indices for c_indices in candidates
            if minimum_duration
            <= timesteps[c_indices[-1]] - timesteps[c_indices[0]] + sampling_interval
        ]
    if maximum_duration:
        candidates = [
            c_indices for c_indices in candidates
            if timesteps[c_indices[-1]] - timesteps[c_indices[0]] + sampling_interval
            <= maximum_duration
        ]

    if len(candidates) == 0:
        return Events(
            name=name, onsets=[], durations=[],
            sampling_rate=sampling_rate,
        )

    onsets = timesteps[[c[0] for c in candidates]].flatten()
    offsets = timesteps[[c[-1] for c in candidates]].flatten()
    durations = offsets - onsets + sampling_interval

    return Events(
        name=name, onsets=onsets, durations=durations,
        sampling_rate=sampling_rate,
    )


def _merge_blink_candidates(
        candidate_mask: numpy.ndarray,
        minimum_gap_samples: float,
        minimum_candidate_duration_to_absorb_gap: tuple[int, int],
) -> numpy.ndarray:
    """Absorb short unflagged runs surrounded by masked samples.

    Parameters
    ----------
    candidate_mask: numpy.ndarray
        Boolean array of flagged samples.
    minimum_gap_samples: float
        Maximum length in samples of an unflagged run to absorb. A run whose length equals this
        value up to floating point rounding is absorbed.
    minimum_candidate_duration_to_absorb_gap: tuple[int, int]
        Minimum flagged samples required on each side.

    Returns
    -------
    numpy.ndarray
        Updated blink candidate mask where minimum gaps are absorbed by surrounding blinks.
    """
    candidate_mask = candidate_mask.copy()
    n = len(candidate_mask)

    # Find runs of unflagged samples
    unflagged_indices = numpy.where(~candidate_mask)[0]
    if len(unflagged_indices) == 0:
        return candidate_mask

    runs = consecutive(arr=unflagged_indices)

    for run in runs:
        run_len = len(run)
        # A gap given as a time can land just below a whole number of samples after the division
        # by the sampling interval, so a run of that many samples counts as covered.
        if run_len > minimum_gap_samples and not math.isclose(run_len, minimum_gap_samples):
            continue

        start = run[0]
        end = run[-1]

        # Count candidate_mask samples before this run
        before_start = max(0, start - minimum_candidate_duration_to_absorb_gap[0])
        flagged_before = numpy.sum(candidate_mask[before_start:start])

        # Count candidate_mask samples after this run
        after_end = min(n, end + 1 + minimum_candidate_duration_to_absorb_gap[1])
        flagged_after = numpy.sum(candidate_mask[end + 1:after_end])

        if (
                flagged_before >= minimum_candidate_duration_to_absorb_gap[0]
                and flagged_after >= minimum_candidate_duration_to_absorb_gap[1]
        ):
            candidate_mask[run] = True

    return candidate_mask
