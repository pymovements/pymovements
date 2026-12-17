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
"""Module for py:func:`pymovements.transforms."""
from __future__ import annotations

import importlib
from functools import partial
from typing import Any

import numpy as np

from pymovements._utils import checks


def _check_window_length(window_length: Any) -> None:
    """Check that window length is an integer and greater than zero.

    Parameters
    ----------
    window_length: Any
        The window length to check.
    """
    checks.check_is_not_none(window_length=window_length)
    checks.check_is_int(window_length=window_length)
    checks.check_is_greater_than_zero(degree=window_length)


def _check_padding(padding: Any) -> None:
    """Check if padding argument is valid.

    Parameters
    ----------
    padding: Any
        The padding to check.

    """
    if not isinstance(padding, (float, int, str)) and padding is not None:
        raise TypeError(
            f"'padding' must be of type 'str', 'int', 'float' or None"
            f"' but is of type '{type(padding).__name__}'",
        )

    if isinstance(padding, str):
        supported_padding_modes = ['nearest', 'mirror', 'wrap']
        if padding not in supported_padding_modes:
            raise ValueError(
                f"Invalid 'padding' value '{padding}'."
                'Choose a valid padding string, a scalar, or None.'
                f' Valid padding strings are: {supported_padding_modes}',
            )


def _check_distance(distance: float) -> None:
    """Check if all screen values are scalars and are greater than zero.

    Parameters
    ----------
    distance: float
        The distance to check.
    """
    checks.check_is_scalar(distance=distance)
    checks.check_is_greater_than_zero(distance=distance)


def _check_screen_resolution(screen_resolution: tuple[int, int]) -> None:
    """Check screen resolution value.

    Parameters
    ----------
    screen_resolution: tuple[int, int]
        The screen resolution to check.
    """
    if screen_resolution is None:
        raise TypeError('screen_resolution must not be None')

    if not isinstance(screen_resolution, (tuple, list)):
        raise TypeError(
            'screen_resolution must be of type tuple[int, int],'
            f' but is of type {type(screen_resolution).__name__}',
        )

    if len(screen_resolution) != 2:
        raise ValueError(
            f'screen_resolution must have length of 2, but is of length {len(screen_resolution)}',
        )

    for element in screen_resolution:
        checks.check_is_scalar(screen_resolution=element)
        checks.check_is_greater_than_zero(screen_resolution=element)


def _check_screen_size(screen_size: tuple[float, float]) -> None:
    """Check screen size value.

    Parameters
    ----------
    screen_size: tuple[float, float]
        The screen size to check.
    """
    if screen_size is None:
        raise TypeError('screen_size must not be None')

    if not isinstance(screen_size, (tuple, list)):
        raise TypeError(
            'screen_size must be of type tuple[int, int],'
            f' but is of type {type(screen_size).__name__}',
        )

    if len(screen_size) != 2:
        raise ValueError(f'screen_size must have length of 2, but is of length {len(screen_size)}')

    for element in screen_size:
        checks.check_is_scalar(screen_size=element)
        checks.check_is_greater_than_zero(screen_size=element)


def _savgol_filter(
        x: np.ndarray,
        window_length: int,
        polyorder: int,
        deriv: int = 0,
        delta: float = 1.0,
        axis: int = 0,
        mode: str = 'interp',
        cval: float = 0.0,
) -> np.ndarray:
    """Fit finite edge windows independently when an edge contains missing samples."""
    scipy_signal = importlib.import_module('scipy.signal')
    filter_signal = partial(
        scipy_signal.savgol_filter,
        window_length=window_length,
        polyorder=polyorder,
        deriv=deriv,
        delta=delta,
        axis=axis,
        cval=cval,
    )
    if mode != 'interp' or axis not in (0, -x.ndim):
        return filter_signal(x, mode=mode)

    if len(x) < window_length:
        if deriv > 0 and len(x) > 0:
            # Validate the filter parameters even though no complete window is available.
            scipy_signal.savgol_coeffs(window_length, polyorder, deriv=deriv, delta=delta)
            return np.full(x.shape, np.nan)
        return filter_signal(x, mode=mode)

    width = window_length // 2
    if not width:
        return filter_signal(x, mode=mode)

    # Each column is an independent series. Keep unavailable edge fits local to that column.
    if x.dtype not in (np.float32, np.float64):
        x = x.astype(np.float64)
    channels = x.reshape(len(x), -1)
    edges = (slice(0, width), slice(-width, None))
    windows = (channels[:window_length], channels[-window_length:])
    finite = tuple(np.isfinite(window).all(axis=0) for window in windows)
    if all(valid.all() for valid in finite):
        return filter_signal(x, mode=mode)

    # Padding has no effect inside a full window. Replace only the fitted edge samples.
    filtered = filter_signal(channels, mode='nearest', axis=0)
    for window, edge, valid in zip(windows, edges, finite):
        filtered[edge, ~valid] = np.nan
        if valid.any():
            filtered[edge, valid] = filter_signal(window[:, valid], mode=mode, axis=0)[edge]

    return filtered.reshape(x.shape)
