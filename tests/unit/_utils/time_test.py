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
"""Tests for the time helpers."""
from __future__ import annotations

import math
from datetime import timedelta
from numbers import Real

import numpy as np
import polars as pl
import pytest

from pymovements._utils.time import duration_threshold_to_ms
from pymovements._utils.time import sampling_interval_ms
from pymovements._utils.time import sampling_interval_us


@pytest.mark.parametrize(
    ('value', 'expected'),
    [
        pytest.param(100, 100, id='int_passes_through'),
        pytest.param(12.5, 12.5, id='float_passes_through'),
        pytest.param(np.int64(100), 100, id='numpy_int_passes_through'),
        pytest.param(np.float32(12.5), 12.5, id='numpy_float_passes_through'),
        pytest.param(timedelta(milliseconds=100), 100.0, id='timedelta_ms'),
        pytest.param(timedelta(seconds=1, microseconds=500), 1000.5, id='timedelta_mixed'),
        pytest.param(np.timedelta64(100, 'ms'), 100.0, id='timedelta64_ms'),
        pytest.param(np.timedelta64(2500, 'us'), 2.5, id='timedelta64_us'),
        pytest.param(np.timedelta64(1500, 'ns'), 0.0015, id='timedelta64_ns'),
        pytest.param(np.timedelta64(2, 's'), 2000.0, id='timedelta64_s'),
        pytest.param(pl.duration(milliseconds=100), 100.0, id='polars_duration_ms'),
        pytest.param(pl.duration(seconds=1, microseconds=500), 1000.5, id='polars_duration_mixed'),
        pytest.param(pl.duration(nanoseconds=1500), 0.0015, id='polars_duration_ns'),
    ],
)
def test_duration_threshold_to_ms_returns(value, expected):
    result = duration_threshold_to_ms(value, 'threshold')

    assert result == expected
    assert isinstance(result, Real)


@pytest.mark.parametrize(
    ('value', 'exception', 'msg_substrings'),
    [
        pytest.param('100', TypeError, ('threshold', 'number', 'str'), id='str'),
        pytest.param(True, TypeError, ('threshold', 'bool'), id='bool'),
        pytest.param(None, TypeError, ('threshold', 'number', 'NoneType'), id='none'),
        pytest.param([100], TypeError, ('threshold', 'number', 'list'), id='list'),
        pytest.param(
            pl.lit(100),
            TypeError,
            ('threshold', 'single duration', 'Int32'),
            id='non_duration_expr',
        ),
        pytest.param(
            pl.repeat(pl.duration(milliseconds=1), 2),
            TypeError,
            ('threshold', 'single duration', 'length 2'),
            id='two_durations_expr',
        ),
        pytest.param(
            pl.col('a'),
            TypeError,
            ('threshold', 'cannot be evaluated', 'a'),
            id='column_expr',
        ),
        pytest.param(np.timedelta64('NaT', 'ms'), ValueError, ('threshold', 'NaT'), id='nat'),
        pytest.param(
            pl.lit(None, dtype=pl.Duration('us')),
            ValueError,
            ('threshold', 'null'),
            id='null_duration_expr',
        ),
    ],
)
def test_duration_threshold_to_ms_raises(value, exception, msg_substrings):
    with pytest.raises(exception) as excinfo:
        duration_threshold_to_ms(value, 'threshold')

    msg, = excinfo.value.args
    for msg_substring in msg_substrings:
        assert msg_substring in msg


def test_sampling_interval_ms_with_positive_rate():
    assert sampling_interval_ms(500) == 2.0


def test_sampling_interval_us_with_positive_rate():
    assert sampling_interval_us(500) == 2000


@pytest.mark.parametrize(
    ('sampling_rate', 'expected_match'),
    [
        pytest.param(
            0,
            r'sampling_rate must be a finite positive number, but is 0',
            id='zero',
        ),
        pytest.param(
            -1,
            r'sampling_rate must be a finite positive number, but is -1',
            id='negative',
        ),
        pytest.param(
            math.inf,
            r'sampling_rate must be a finite positive number, but is inf',
            id='inf',
        ),
        pytest.param(
            math.nan,
            r'sampling_rate must be a finite positive number, but is nan',
            id='nan',
        ),
        pytest.param(None, r'^sampling_rate must be a number, but is None\.', id='none'),
        pytest.param('500', r"^sampling_rate must be a number, but is '500'\.", id='str'),
        pytest.param(True, r'^sampling_rate must be a number, but is True\.', id='bool'),
    ],
)
def test_sampling_interval_ms_invalid_rate_raises_value_error(sampling_rate, expected_match):
    with pytest.raises(ValueError, match=expected_match):
        sampling_interval_ms(sampling_rate)


@pytest.mark.parametrize(
    'sampling_rate',
    [
        pytest.param(None, id='none'),
        pytest.param('500', id='str'),
    ],
)
def test_sampling_interval_us_non_numeric_rate_raises_value_error(sampling_rate):
    with pytest.raises(ValueError, match=r'sampling_rate must be a number'):
        sampling_interval_us(sampling_rate)
