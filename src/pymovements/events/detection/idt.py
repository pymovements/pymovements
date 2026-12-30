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
"""Provides the implementation for I-DT algorithm."""
from __future__ import annotations

import datetime

import numpy
import polars

from pymovements._utils import checks
from pymovements._utils.time import duration_threshold_to_ms
from pymovements._utils.time import normalize_timesteps
from pymovements._utils.time import sampling_interval_ms
from pymovements.events._utils.filters import events_split_nans
from pymovements.events._utils.filters import filter_candidates_remove_nans
from pymovements.events.detection.library import register_event_detection
from pymovements.events.events import Events


def dispersion(positions: list[list[float]] | numpy.ndarray) -> float:
    """Compute the dispersion of a group of consecutive points in a 2D position time series.

    The dispersion is defined as the sum of the differences between
    the points' maximum and minimum x and y values

    Parameters
    ----------
    positions: list[list[float]] | numpy.ndarray
        Continuous 2D position time series.

    Returns
    -------
    float
        Dispersion of the group of points, in the same unit as ``positions``.
    """
    return sum(numpy.nanmax(positions, axis=0) - numpy.nanmin(positions, axis=0))


@register_event_detection
def idt(
        positions: list[list[float]] | list[tuple[float, float]] | numpy.ndarray | polars.Series,
        timesteps: list[int] | list[float] | numpy.ndarray | polars.Series | None = None,
        minimum_duration: float | datetime.timedelta | numpy.timedelta64 | polars.Expr = 100,
        dispersion_threshold: float = 1.0,
        include_nan: bool = False,
        name: str = 'fixation',
        *,
        sampling_rate: float,
) -> Events:
    """Fixation identification based on a dispersion threshold (I-DT).

    The algorithm identifies fixations by grouping consecutive points
    within a maximum separation (dispersion) threshold and a minimum duration threshold.
    The algorithm uses a moving window to check the dispersion of the points in the window.
    If the dispersion is within the threshold, the window represents a fixation,
    and the window grows while its dispersion stays within the threshold.
    The sample that would exceed the threshold starts the next window.
    The window grows by elapsed time, so the interval between timesteps may be fractional
    and need not be constant. For the minimum-duration check, the window covers at most one
    nominal sampling interval after its last sample.

    The implementation and its default parameter values are based on the description and pseudocode
    from Salvucci and Goldberg :cite:p:`SalvucciGoldberg2000`.

    Parameters
    ----------
    positions: list[list[float]] | list[tuple[float, float]] | numpy.ndarray | polars.Series
        shape (N, 2)
        Continuous 2D position time series in position units (e.g., degrees of visual angle or
        pixels).
    timesteps: list[int] | list[float] | numpy.ndarray | polars.Series | None
        shape (N, )
        Corresponding continuous 1D timestep time series. Fractional (float) timesteps are
        accepted. If None, the timesteps are built from ``sampling_rate`` as a grid in milliseconds
        starting at ``0``. (default: None)
    minimum_duration: float | datetime.timedelta | numpy.timedelta64 | polars.Expr
        Minimum fixation duration. Each sample covers the interval to its successor, so a
        fixation is measured from its first sample to the sample after its last one. The last
        sample covers the nominal interval of ``sampling_rate``. A plain number is in the units
        used in ``timesteps``, which are milliseconds for a ``polars.Duration`` timesteps series
        and for ``timesteps=None``. A :py:class:`datetime.timedelta`, a
        :py:class:`numpy.timedelta64` or a polars duration expression such as
        ``pl.duration(milliseconds=100)`` is converted to milliseconds, which presumes
        millisecond ``timesteps``. (default: 100)
    dispersion_threshold: float
        Threshold for dispersion for a group of consecutive samples to be identified as fixation,
        in the same unit as ``positions`` (typically degrees of visual angle). (default: 1.0)
    include_nan: bool
        Indicator, whether we want to split events on missing/corrupt value (numpy.nan).
        (default: False)
    name: str
        Name for detected events in Events. (default: 'fixation')
    sampling_rate: float
        Sampling rate of the signal in Hz. Each sample covers the nominal interval
        ``1000 / sampling_rate`` milliseconds, which is added to the duration of every event
        and written to the sampling-rate entry of the events metadata.

    Returns
    -------
    Events
        A dataframe with detected fixations as rows.

    Raises
    ------
    TypeError
        If positions is a polars Series and dtype not List
        If timesteps is neither a Duration series nor of a numeric dtype
        If minimum_duration is neither a number, a timedelta nor a polars duration expression
    ValueError
        If sampling_rate is not positive
        If positions is not shaped (N, 2)
        If positions and timesteps differ in length
        If timesteps are not in ascending order
        If dispersion_threshold is not greater than 0
        If minimum_duration is not greater than 0
        If minimum_duration is a not-a-time or null duration

    Examples
    --------
    Create a synthetic step signal representing gaze segments.

    >>> import numpy as np
    >>> from pymovements.synthetic import step_function
    >>> from pymovements.gaze import from_numpy
    >>> positions = step_function(
    ...     length=200, steps=[2, 5, 9, 111, 150],
    ...     values=[(1., 2.), (2., 3.), (3., 4.), (1., 1.), (2., 2.)],
    ...     start_value=(0., 0.),
    ... )
    >>> positions.shape
    (200, 2)

    Apply event detection algorithm on numpy array:

    >>> idt(positions, sampling_rate=1000)
    shape: (1, 3)
    ┌──────────────┬──────────────┬──────────┐
    │ onset        ┆ duration     ┆ name     │
    │ ---          ┆ ---          ┆ ---      │
    │ duration[μs] ┆ duration[μs] ┆ str      │
    ╞══════════════╪══════════════╪══════════╡
    │ 9ms          ┆ 102ms        ┆ fixation │
    └──────────────┴──────────────┴──────────┘

    Run fixation detection with custom parameters:

    >>> idt(positions, minimum_duration = 50, dispersion_threshold = 0.5, sampling_rate=1000)
    shape: (2, 3)
    ┌──────────────┬──────────────┬──────────┐
    │ onset        ┆ duration     ┆ name     │
    │ ---          ┆ ---          ┆ ---      │
    │ duration[μs] ┆ duration[μs] ┆ str      │
    ╞══════════════╪══════════════╪══════════╡
    │ 9ms          ┆ 102ms        ┆ fixation │
    │ 150ms        ┆ 50ms         ┆ fixation │
    └──────────────┴──────────────┴──────────┘

    Polars series are also supported as input. Let's create a nested position series from our numpy
    array:

    >>> df = polars.from_numpy(positions, schema=['x', 'y'])
    >>> position_series = df.select(polars.concat_list(('x', 'y')).alias('position'))['position']
    >>> position_series
    shape: (200,)
    Series: 'position' [list[f64]]
    [
        [0.0, 0.0]
        [0.0, 0.0]
        [1.0, 2.0]
        [1.0, 2.0]
        [1.0, 2.0]
        …
        [2.0, 2.0]
        [2.0, 2.0]
        [2.0, 2.0]
        [2.0, 2.0]
        [2.0, 2.0]
    ]

    Apply event detection algorithm on polars series:

    >>> idt(position_series, sampling_rate=1000)
    shape: (1, 3)
    ┌──────────────┬──────────────┬──────────┐
    │ onset        ┆ duration     ┆ name     │
    │ ---          ┆ ---          ┆ ---      │
    │ duration[μs] ┆ duration[μs] ┆ str      │
    ╞══════════════╪══════════════╪══════════╡
    │ 9ms          ┆ 102ms        ┆ fixation │
    └──────────────┴──────────────┴──────────┘

    We can also apply the detection on a :py:class:`~pymovements.Gaze` object.

    >>> from pymovements import Experiment
    >>> gaze = from_numpy(
    ...    position=positions.T,
    ...    time=np.arange(len(positions)),
    ...    experiment=Experiment(sampling_rate=1000),
    ... )
    >>> gaze
    Experiment(screen=Screen(resolution=None, size=None, distance_cm=None, origin=None),
      eyetracker=EyeTracker(sampling_rate=1000, left=None, right=None, model=None, version=None,
      vendor=None, mount=None))
    shape: (200, 2)
    ┌──────────────┬────────────┐
    │ time         ┆ position   │
    │ ---          ┆ ---        │
    │ duration[μs] ┆ list[f64]  │
    ╞══════════════╪════════════╡
    │ 0µs          ┆ [0.0, 0.0] │
    │ 1ms          ┆ [0.0, 0.0] │
    │ 2ms          ┆ [1.0, 2.0] │
    │ 3ms          ┆ [1.0, 2.0] │
    │ 4ms          ┆ [1.0, 2.0] │
    │ …            ┆ …          │
    │ 195ms        ┆ [2.0, 2.0] │
    │ 196ms        ┆ [2.0, 2.0] │
    │ 197ms        ┆ [2.0, 2.0] │
    │ 198ms        ┆ [2.0, 2.0] │
    │ 199ms        ┆ [2.0, 2.0] │
    └──────────────┴────────────┘

    Run fixation detection by using the :py:meth:`~pymovements.Gaze.detect` method.

    >>> gaze.detect('idt')
    >>> gaze.events
    shape: (1, 3)
    ┌──────────────┬──────────────┬──────────┐
    │ onset        ┆ duration     ┆ name     │
    │ ---          ┆ ---          ┆ ---      │
    │ duration[μs] ┆ duration[μs] ┆ str      │
    ╞══════════════╪══════════════╪══════════╡
    │ 9ms          ┆ 102ms        ┆ fixation │
    └──────────────┴──────────────┴──────────┘

    Passing parameters to :py:meth:`~pymovements.Gaze.detect`:

    >>> gaze.detect('idt', minimum_duration = 50, dispersion_threshold = 0.5, name='fixation_idt')
    >>> gaze.events.filter_by_name('fixation_idt')
    shape: (2, 3)
    ┌──────────────┬──────────────┬──────────────┐
    │ onset        ┆ duration     ┆ name         │
    │ ---          ┆ ---          ┆ ---          │
    │ duration[μs] ┆ duration[μs] ┆ str          │
    ╞══════════════╪══════════════╪══════════════╡
    │ 9ms          ┆ 102ms        ┆ fixation_idt │
    │ 150ms        ┆ 50ms         ┆ fixation_idt │
    └──────────────┴──────────────┴──────────────┘
    """
    minimum_duration = duration_threshold_to_ms(minimum_duration, 'minimum_duration')
    if isinstance(positions, polars.Series):
        if not isinstance(positions.dtype, polars.List):
            raise TypeError(f'positions dtype must be List but is {positions.dtype}')
        if not (positions.list.len() == 2).all():
            list_lengths = positions.list.len().unique().to_list()
            raise ValueError(f'positions must be 2D list but list lengths are: {list_lengths}')
        positions = numpy.vstack([positions.list.get(0), positions.list.get(1)]).transpose()
    positions = numpy.array(positions)
    checks.check_shapes(positions=positions)

    timesteps = normalize_timesteps(timesteps, length=len(positions), sampling_rate=sampling_rate)
    checks.check_is_length_matching(positions=positions, timesteps=timesteps)

    sampling_interval = sampling_interval_ms(sampling_rate)

    if dispersion_threshold <= 0:
        raise ValueError('dispersion_threshold must be greater than 0')
    if minimum_duration <= 0:
        raise ValueError('minimum_duration must be greater than 0')

    # A window must hold at least two samples for a fixation.
    if len(timesteps) < 2:
        return Events(
            name=name, onsets=[], durations=[],
            sampling_rate=sampling_rate,
        )
    end_times = numpy.append(timesteps, timesteps[-1] + sampling_interval)

    def covered_duration(start: int, stop: int) -> float:
        return min(
            end_times[stop] - timesteps[start],
            timesteps[stop - 1] - timesteps[start] + sampling_interval,
        )

    onsets = []
    offsets = []

    win_start = 0
    win_end = 0

    while win_start < len(timesteps) - 1:

        # Extend the window from its start until it covers the minimum duration.
        win_end = max(win_end, win_start + 2)
        while (
                win_end < len(timesteps)
                and covered_duration(win_start, win_end) < minimum_duration
        ):
            win_end += 1
        if covered_duration(win_start, win_end) < minimum_duration:
            # The remaining samples are too short for a fixation.
            break

        if dispersion(positions[win_start:win_end]) <= dispersion_threshold:
            # Add points to the window while its dispersion stays within the threshold. The point
            # that would exceed it is left out and starts the next window.
            while (
                    win_end < len(timesteps)
                    and dispersion(positions[win_start:win_end + 1]) <= dispersion_threshold
            ):
                win_end += 1

            # check for numpy.nan values
            if numpy.sum(numpy.isnan(positions[win_start:win_end])) > 0:
                tmp_candidates = [numpy.arange(win_start, win_end, 1)]
                tmp_candidates = filter_candidates_remove_nans(
                    candidates=tmp_candidates,
                    values=positions,
                )
                # split events if include_nan == False
                if not include_nan:
                    tmp_candidates = events_split_nans(
                        candidates=tmp_candidates,
                        values=positions,
                    )

                # Filter all candidates by minimum duration.
                tmp_candidates = [
                    candidate for candidate in tmp_candidates
                    if len(candidate) >= 2
                    and covered_duration(candidate[0], candidate[-1] + 1) >= minimum_duration
                ]
                for candidate in tmp_candidates:
                    onsets.append(timesteps[candidate[0]])
                    offsets.append(timesteps[candidate[-1]])

            else:
                # The window holds no NaN and is one fixation.
                onsets.append(timesteps[win_start])
                offsets.append(timesteps[win_end - 1])

            # Remove window points from points.
            # Initialize new window excluding the previous window
            win_start = win_end
        else:
            # Remove first point from points.
            # Move window start one step further without modifying window end.
            win_start += 1

    # Create proper flat numpy arrays.
    onsets_arr = numpy.array(onsets).flatten()
    offsets_arr = numpy.array(offsets).flatten()
    # Each sample covers the nominal interval, so the duration reaches past the last sample.
    durations_arr = offsets_arr - onsets_arr + sampling_interval

    events = Events(
        name=name, onsets=onsets_arr, durations=durations_arr,
        sampling_rate=sampling_rate,
    )
    return events
