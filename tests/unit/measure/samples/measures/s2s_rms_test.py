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
"""Test module for rms_s2s sample measure."""
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from pymovements.measure.samples import rms_s2s


@pytest.mark.parametrize(
    ('init_kwargs', 'input_df', 'exception', 'message'),
    [
        pytest.param(
            {'column': 'position'},
            pl.DataFrame(schema={'_position': pl.Int64}),
            pl.exceptions.ColumnNotFoundError,
            'position',
            id='rms_s2s_missing_position_column',
        ),
    ],
)
def test_rms_s2s_exceptions(init_kwargs, input_df, exception, message):
    expression = rms_s2s(**init_kwargs)
    with pytest.raises(exception, match=message):
        input_df.select([expression])


@pytest.mark.parametrize(
    ('init_kwargs', 'input_df', 'expected_df'),
    [
        pytest.param(
            {},
            pl.DataFrame(
                {'position': [[0, 0]]},
                schema={'position': pl.List(pl.Float64)},
            ),
            pl.DataFrame(
                {'rms_s2s': [None]},
                schema={'rms_s2s': pl.Float64},
            ),
            id='rms_s2s_one_sample_returns_none',
        ),
        pytest.param(
            {},
            pl.DataFrame(
                {'position': [[0, 0], [2, 0]]},
                schema={'position': pl.List(pl.Float64)},
            ),
            pl.DataFrame(
                {'rms_s2s': [2.0]},
                schema={'rms_s2s': pl.Float64},
            ),
            id='rms_s2s_two_samples_x_move',
        ),
        pytest.param(
            {},
            pl.DataFrame(
                {'position': [[0, 0], [0, 3]]},
                schema={'position': pl.List(pl.Float64)},
            ),
            pl.DataFrame(
                {'rms_s2s': [3.0]},
                schema={'rms_s2s': pl.Float64},
            ),
            id='rms_s2s_two_samples_y_move',
        ),
        pytest.param(
            {},
            pl.DataFrame(
                {'position': [[0, 0], [3, 4]]},
                schema={'position': pl.List(pl.Float64)},
            ),
            pl.DataFrame(
                {'rms_s2s': [5.0]},
                schema={'rms_s2s': pl.Float64},
            ),
            id='rms_s2s_two_samples_xy_move',
        ),
        pytest.param(
            {},
            pl.DataFrame(
                {'position': [[0, 0], [1, 0], [2, 0]]},
                schema={'position': pl.List(pl.Float64)},
            ),
            pl.DataFrame(
                {'rms_s2s': [1.0]},
                schema={'rms_s2s': pl.Float64},
            ),
            id='rms_s2s_three_samples_constant_step',
        ),
        pytest.param(
            {},
            pl.DataFrame(
                {'position': [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]},
                schema={'position': pl.List(pl.Float64)},
            ),
            pl.DataFrame(
                {'rms_s2s': [1.0]},
                schema={'rms_s2s': pl.Float64},
            ),
            id='rms_s2s_five_samples_square',
        ),
        pytest.param(
            {'column': 'gaze_pos'},
            pl.DataFrame(
                {'gaze_pos': [[10, 20], [10, 20], [10, 20]]},
                schema={'gaze_pos': pl.List(pl.Float64)},
            ),
            pl.DataFrame(
                {'rms_s2s': [0.0]},
                schema={'rms_s2s': pl.Float64},
            ),
            id='rms_s2s_custom_column_constant_positions',
        ),
        pytest.param(
            {},
            pl.DataFrame(
                {'position': [[-1, -1], [1, 1]]},
                schema={'position': pl.List(pl.Float64)},
            ),
            pl.DataFrame(
                {'rms_s2s': [2.8284271247461903]},
                schema={'rms_s2s': pl.Float64},
            ),
            id='rms_s2s_negative_positions',
        ),
        pytest.param(
            {},
            pl.DataFrame(
                {'position': [[0, 0], [1, 0], [0, 1], [1, 1]]},
                schema={'position': pl.List(pl.Float64)},
            ),
            pl.DataFrame(
                {'rms_s2s': [1.1547005383792515]},
                schema={'rms_s2s': pl.Float64},
            ),
            id='rms_s2s_four_samples_mixed_steps',
        ),
    ],
)
def test_rms_s2s_has_expected_result(init_kwargs, input_df, expected_df):
    expression = rms_s2s(**init_kwargs)
    result_df = input_df.select([expression])

    assert_frame_equal(result_df, expected_df)
