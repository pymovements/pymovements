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
"""Test duration sample measure."""
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from pymovements.measure.samples import duration


@pytest.mark.parametrize(
    ('init_kwargs', 'input_df', 'expected_df'),
    [
        pytest.param(
            {},
            pl.DataFrame({'time': [1000, 1001, 1004]}),
            pl.DataFrame({'duration': [4]}),
            id='integer_timestamps',
        ),
        pytest.param(
            {},
            pl.DataFrame({'time': [10.5, 4.0, 8.0]}),
            pl.DataFrame({'duration': [6.5]}),
            id='float_unsorted_timestamps',
        ),
        pytest.param(
            {},
            pl.DataFrame({'time': [42]}),
            pl.DataFrame({'duration': [0]}),
            id='single_sample',
        ),
        pytest.param(
            {},
            pl.DataFrame({
                'time': pl.Series([1000, 1250, 1750], dtype=pl.Duration('us')),
            }),
            pl.DataFrame({
                'duration': pl.Series([750], dtype=pl.Duration('us')),
            }),
            id='duration_timestamps',
        ),
        pytest.param(
            {'time_column': 'timestamp'},
            pl.DataFrame({'timestamp': [5, 9]}),
            pl.DataFrame({'duration': [4]}),
            id='custom_time_column',
        ),
    ],
)
def test_duration_has_expected_result(init_kwargs, input_df, expected_df):
    result_df = input_df.select(duration(**init_kwargs))

    assert_frame_equal(result_df, expected_df)


def test_duration_raises_for_missing_time_column():
    expression = duration(time_column='missing')

    with pytest.raises(pl.exceptions.ColumnNotFoundError, match='missing'):
        pl.DataFrame({'time': [0, 1]}).select(expression)


@pytest.mark.parametrize(
    ('samples', 'expected_ms'),
    [
        pytest.param(
            [3.0, None, float('nan'), 4.0, float('inf')], 20.0, id='scalar',
        ),
        pytest.param(
            [[3.0, 4.0], None, [float('nan'), 4.0], [3.0, None], [3.0, float('inf')]],
            10.0,
            id='list',
        ),
        pytest.param([None, None], 0.0, id='no_valid_samples'),
    ],
)
def test_duration_excludes_missing_samples(samples, expected_ms):
    frame = pl.DataFrame({
        'time': [index * 20 for index in range(len(samples))],
        'samples': samples,
    })

    result = frame.select(duration(exclude_missing=True, column='samples', sampling_rate=100))

    assert_frame_equal(result, pl.DataFrame({'duration': [expected_ms]}))


@pytest.mark.parametrize(
    ('kwargs', 'message'),
    [
        pytest.param({'sampling_rate': 100}, 'column', id='missing_column'),
        pytest.param({'column': 'pixel'}, 'sampling_rate', id='missing_rate'),
        pytest.param({'column': 'pixel', 'sampling_rate': 0}, 'sampling_rate', id='zero_rate'),
        pytest.param(
            {'column': 'pixel', 'sampling_rate': float('inf')},
            'sampling_rate',
            id='nonfinite_rate',
        ),
    ],
)
def test_duration_excluding_missing_validates_arguments(kwargs, message):
    with pytest.raises(ValueError, match=message):
        duration(exclude_missing=True, **kwargs)
