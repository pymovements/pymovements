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
"""Provides the implementation for the Engbert microsaccades algorithm."""
from __future__ import annotations

import warnings
from collections.abc import Sized

import numpy
import polars

from pymovements._utils import checks
from pymovements._utils.time import normalize_timesteps
from pymovements._utils.time import sampling_interval_ms
from pymovements.events._utils.filters import filter_candidates_remove_nans
from pymovements.events.detection.library import register_event_detection
from pymovements.events.events import Events
from pymovements.transforms.numpy import consecutive


@register_event_detection
def microsaccades(
        velocities: list[list[float]] | list[tuple[float, float]] | numpy.ndarray | polars.Series,
        timesteps: list[int] | list[float] | numpy.ndarray | polars.Series | None = None,
        minimum_duration: int = 6,
        threshold: numpy.ndarray | tuple[float, float] | str = 'engbert2015',
        threshold_factor: float = 6,
        minimum_threshold: float = 1e-10,
        include_nan: bool = False,
        name: str = 'saccade',
        *,
        sampling_rate: float,
) -> Events:
    """Detect micro-saccades from velocity gaze sequence.

    This algorithm has a noise-adaptive velocity threshold parameter, which can also be set
    explicitly.

    The implementation and its default parameter values are based on the description from
    Engbert & Kliegl :cite:p:`EngbertKliegl2003` and is adopted from the Microsaccade Toolbox 0.9
    originally implemented in R :cite:p:`Engbert2015`.

    Parameters
    ----------
    velocities: list[list[float]] | list[tuple[float, float]] | numpy.ndarray | polars.Series
        shape (N, 2)
        x and y velocities of N samples in chronological order (e.g., in deg/s or px/s).
    timesteps: list[int] | list[float] | numpy.ndarray | polars.Series | None
        shape (N, )
        Corresponding continuous 1D timestep time series. Fractional (float) timesteps are
        accepted. If None, the timesteps are built from ``sampling_rate`` as a grid in milliseconds
        starting at ``0``. (default: None)
    minimum_duration: int
        Minimum saccade duration. The duration is specified in the units used in ``timesteps``;
        for a ``polars.Duration`` timesteps series the unit is milliseconds. If ``timesteps`` is
        None, the unit is milliseconds. (default: 6)
    threshold: numpy.ndarray | tuple[float, float] | str
        If tuple of floats then use this as explicit elliptic threshold in the same unit as
        ``velocities``. If str, then use a data-driven velocity threshold method. Refer to
        :func:`~pymovements.events.detection.microsaccades.compute_threshold`
        for valid methods. (default: 'engbert2015')
        For data with little variation in the velocity signal, e.g. samples quantised to
        whole pixels, the median-based methods ('engbert2015', 'engbert2003', 'mad') may
        estimate a threshold of zero. In that case a warning is issued and empty events
        are returned. Use 'std' or an explicit threshold if a data-driven median-based
        threshold is not suitable for the data.
    threshold_factor: float
        factor for relative velocity threshold computation. (default: 6)
    minimum_threshold: float
        minimal threshold value in the same unit as ``velocities``. If a data-driven
        threshold method estimates a threshold below this value, a warning is issued
        and empty events are returned instead of raising an error. An explicitly
        passed threshold below this value still raises a ValueError. (default: 1e-10)
    include_nan: bool
        Indicator, whether we want to split events on missing/corrupt value (numpy.nan)
        (default: False)
    name: str
        Name for detected events in Events. (default: 'saccade')
    sampling_rate: float
        Sampling rate of the signal in Hz. Each sample covers the nominal interval
        ``1000 / sampling_rate`` milliseconds, which is added to the duration of every event
        and written to the sampling-rate entry of the events metadata.

    Returns
    -------
    Events
        A dataframe with detected saccades as rows.

    Raises
    ------
    TypeError
        If velocities is a polars Series and dtype not List
        If timesteps is neither a Duration series nor of a numeric dtype
    ValueError
        If sampling_rate is not positive.
        If timesteps are not in ascending order.
        If an explicitly passed `threshold` value is below `minimum_threshold`.
        If passed `threshold` is either not two-dimensional or not a supported method.

    Examples
    --------
    Create a synthetic velocity signal representing micro-saccades.

    >>> import numpy as np
    >>> from pymovements.synthetic import step_function
    >>> from pymovements.gaze import from_numpy
    >>> velocities = step_function(
    ...     length=200, steps=[2, 5, 9, 111, 150],
    ...     values=[(0.5, 0.5), (11.0, 12.0), (0.2, 0.2), (10.0, 20.0), (0.1, 0.1)],
    ...     start_value=(0., 0.),
    ...     noise=0.001,
    ... )
    >>> velocities.shape
    (200, 2)

    Apply event detection algorithm on numpy array:

    >>> microsaccades(velocities, sampling_rate=1000)
    shape: (1, 3)
    ┌──────────────┬──────────────┬─────────┐
    │ onset        ┆ duration     ┆ name    │
    │ ---          ┆ ---          ┆ ---     │
    │ duration[μs] ┆ duration[μs] ┆ str     │
    ╞══════════════╪══════════════╪═════════╡
    │ 2ms          ┆ 198ms        ┆ saccade │
    └──────────────┴──────────────┴─────────┘

    Run saccade detection with custom parameters:

    >>> microsaccades(velocities, minimum_duration=10, threshold=0.1, sampling_rate=1000)
    shape: (1, 3)
    ┌──────────────┬──────────────┬─────────┐
    │ onset        ┆ duration     ┆ name    │
    │ ---          ┆ ---          ┆ ---     │
    │ duration[μs] ┆ duration[μs] ┆ str     │
    ╞══════════════╪══════════════╪═════════╡
    │ 111ms        ┆ 39ms         ┆ saccade │
    └──────────────┴──────────────┴─────────┘

    Polars series are also supported as input. Let's create a nested position series from our numpy
    array:

    >>> df = polars.from_numpy(velocities, schema=['x', 'y'])
    >>> velocity_series = df.select(polars.concat_list(('x', 'y')).alias('velocity'))['velocity']
    >>> velocity_series  # doctest: +SKIP
    shape: (200,)
    Series: 'velocity' [list[f64]]
    [
        [-0.000628, 0.000055]
        [-0.000818, -0.000694]
        [0.50097, 0.498064]
        [0.500475, 0.500865]
        [0.498559, 0.499092]
        …
        [0.100042, 0.100217]
        [0.099627, 0.099812]
        [0.101374, 0.098537]
        [0.099669, 0.100079]
        [0.098491, 0.101448]
    ]

    Apply event detection algorithm on polars series:

    >>> microsaccades(velocity_series, sampling_rate=1000)
    shape: (1, 3)
    ┌──────────────┬──────────────┬─────────┐
    │ onset        ┆ duration     ┆ name    │
    │ ---          ┆ ---          ┆ ---     │
    │ duration[μs] ┆ duration[μs] ┆ str     │
    ╞══════════════╪══════════════╪═════════╡
    │ 2ms          ┆ 198ms        ┆ saccade │
    └──────────────┴──────────────┴─────────┘

    We can also apply the detection on a :py:class:`~pymovements.Gaze` object.

    >>> from pymovements import Experiment
    >>> gaze = from_numpy(
    ...    velocity=velocities.T,
    ...    time=np.arange(len(velocities)),
    ...    experiment=Experiment(sampling_rate=1000),
    ... )
    >>> gaze  # doctest: +SKIP
    shape: (200, 2)
    ┌──────────────┬────────────────────────┐
    │ time         ┆ velocity               │
    │ ---          ┆ ---                    │
    │ duration[μs] ┆ list[f64]              │
    ╞══════════════╪════════════════════════╡
    │ 0µs          ┆ [-0.000628, 0.000055]  │
    │ 1ms          ┆ [-0.000818, -0.000694] │
    │ 2ms          ┆ [0.50097, 0.498064]    │
    │ 3ms          ┆ [0.500475, 0.500865]   │
    │ 4ms          ┆ [0.498559, 0.499092]   │
    │ …            ┆ …                      │
    │ 195ms        ┆ [0.100042, 0.100217]   │
    │ 196ms        ┆ [0.099627, 0.099812]   │
    │ 197ms        ┆ [0.101374, 0.098537]   │
    │ 198ms        ┆ [0.099669, 0.100079]   │
    │ 199ms        ┆ [0.098491, 0.101448]   │
    └──────────────┴────────────────────────┘

    Run saccade detection by using the :py:meth:`~pymovements.Gaze.detect` method.

    >>> gaze.detect('microsaccades')
    >>> gaze.events
    shape: (1, 3)
    ┌──────────────┬──────────────┬─────────┐
    │ onset        ┆ duration     ┆ name    │
    │ ---          ┆ ---          ┆ ---     │
    │ duration[μs] ┆ duration[μs] ┆ str     │
    ╞══════════════╪══════════════╪═════════╡
    │ 2ms          ┆ 198ms        ┆ saccade │
    └──────────────┴──────────────┴─────────┘

    Passing parameters to :py:meth:`~pymovements.Gaze.detect`:

    >>> gaze.detect('microsaccades', minimum_duration=10, threshold=0.1, name='microsaccade')
    >>> gaze.events.filter_by_name('microsaccade')
    shape: (1, 3)
    ┌──────────────┬──────────────┬──────────────┐
    │ onset        ┆ duration     ┆ name         │
    │ ---          ┆ ---          ┆ ---          │
    │ duration[μs] ┆ duration[μs] ┆ str          │
    ╞══════════════╪══════════════╪══════════════╡
    │ 111ms        ┆ 39ms         ┆ microsaccade │
    └──────────────┴──────────────┴──────────────┘

    """
    if isinstance(velocities, polars.Series):
        if not isinstance(velocities.dtype, polars.List):
            raise TypeError(f'velocities dtype must be List but is {velocities.dtype}')
        if not (velocities.list.len() == 2).all():
            list_lengths = velocities.list.len().unique().to_list()
            raise ValueError(f'velocities must be 2D list but list lengths are: {list_lengths}')
        velocities = numpy.vstack([velocities.list.get(0), velocities.list.get(1)]).transpose()
    velocities = numpy.array(velocities)
    checks.check_shapes(velocities=velocities)

    timesteps = normalize_timesteps(
        timesteps, length=len(velocities), sampling_rate=sampling_rate,
    )
    checks.check_is_length_matching(velocities=velocities, timesteps=timesteps)

    sampling_interval = sampling_interval_ms(sampling_rate)

    if isinstance(threshold, str):
        threshold_method = threshold
        threshold = compute_threshold(velocities, method=threshold)
    else:
        threshold_method = None
        if isinstance(threshold, Sized) and len(threshold) != 2:
            raise ValueError('threshold must be either string or two-dimensional')
        threshold = numpy.array(threshold)

    if (threshold < minimum_threshold).any():
        if threshold_method is not None:
            warnings.warn(
                f'Threshold method "{threshold_method}" estimated a threshold of '
                f'{threshold} which is below the minimum threshold of {minimum_threshold}. '
                'No microsaccades can be detected reliably; returning empty events.',
                UserWarning,
                stacklevel=2,
            )
            return Events(name=name, sampling_rate=sampling_rate)
        raise ValueError(
            'threshold does not provide enough variance as required by min_threshold'
            f' ({threshold} < {minimum_threshold})',
        )

    # Radius of elliptic threshold.
    radius = threshold * threshold_factor

    # If value is greater than 1, point lies outside the ellipse.
    candidate_mask = numpy.greater(numpy.sum(numpy.power(velocities / radius, 2), axis=1), 1)

    # Add nans to candidates if desired.
    if include_nan:
        candidate_mask = numpy.logical_or(candidate_mask, numpy.isnan(velocities).any(axis=1))

    # Get indices of true values in candidate mask.
    candidate_indices = numpy.where(candidate_mask)[0]

    # Get all saccade candidates by grouping all consecutive indices.
    candidates = consecutive(arr=candidate_indices)

    # Remove leading and trailing nan values from candidates.
    if include_nan:
        candidates = filter_candidates_remove_nans(candidates=candidates, values=velocities)

    # Filter all candidates by minimum duration, each sample covering the nominal interval.
    candidates = [
        candidate for candidate in candidates
        if len(candidate) > 0
        and timesteps[candidate[-1]] - timesteps[candidate[0]] + sampling_interval
        >= minimum_duration
    ]

    # Onset of each event candidate is first index in candidate indices.
    onsets = timesteps[[candidate_indices[0] for candidate_indices in candidates]].flatten()
    # Offset of each event candidate is last event in candidate indices.
    offsets = timesteps[[candidate_indices[-1] for candidate_indices in candidates]].flatten()
    # Each sample covers the nominal interval, so the duration reaches past the last sample.
    durations = offsets - onsets + sampling_interval

    events = Events(
        name=name, onsets=onsets, durations=durations,
        sampling_rate=sampling_rate,
    )
    return events


def compute_threshold(arr: numpy.ndarray, method: str = 'engbert2015') -> numpy.ndarray:
    """Determine threshold by computing variation.

    The following methods are supported:

    - `std`: This is the channel-wise standard deviation.
    - `mad`: This is the channel-wise median absolute deviation.
    - `engbert2003`: This is the threshold method as described in :cite:p:`EngbertKliegl2003`.
    - `engbert2015`: This is the threshold method as described in :cite:p:`Engbert2015`.

    Parameters
    ----------
    arr : numpy.ndarray
        Array for which threshold is to be computed.
    method : str
        Method for threshold computation. (default: 'engbert2015')

    Returns
    -------
    numpy.ndarray
        Threshold values for horizontal and vertical direction, in the same unit as ``arr``.

    Raises
    ------
    ValueError
        If passed method is not supported.
    """
    if method == 'std':
        thx = numpy.nanstd(arr[:, 0])
        thy = numpy.nanstd(arr[:, 1])

    elif method == 'mad':
        thx = numpy.nanmedian(numpy.absolute(arr[:, 0] - numpy.nanmedian(arr[:, 0])))
        thy = numpy.nanmedian(numpy.absolute(arr[:, 1] - numpy.nanmedian(arr[:, 1])))

    elif method == 'engbert2003':
        thx = numpy.sqrt(
            numpy.nanmedian(numpy.power(arr[:, 0], 2)) - numpy.power(numpy.nanmedian(arr[:, 0]), 2),
        )
        thy = numpy.sqrt(
            numpy.nanmedian(numpy.power(arr[:, 1], 2)) - numpy.power(numpy.nanmedian(arr[:, 1]), 2),
        )

    elif method == 'engbert2015':
        thx = numpy.sqrt(numpy.nanmedian(numpy.power(arr[:, 0] - numpy.nanmedian(arr[:, 0]), 2)))
        thy = numpy.sqrt(numpy.nanmedian(numpy.power(arr[:, 1] - numpy.nanmedian(arr[:, 1]), 2)))

    else:
        valid_methods = ['std', 'mad', 'engbert2003', 'engbert2015']
        raise ValueError(f'Method "{method}" not implemented. Valid methods: {valid_methods}')

    return numpy.array([thx, thy])
