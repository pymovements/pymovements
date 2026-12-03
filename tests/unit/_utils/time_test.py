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
"""Test pymovements time utilities."""
from __future__ import annotations

import math

import pytest

from pymovements._utils.time import sampling_interval_ms
from pymovements._utils.time import sampling_interval_us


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
