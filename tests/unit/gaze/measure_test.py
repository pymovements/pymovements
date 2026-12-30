# Copyright (c) 2023-2026 The pymovements Project Authors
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
"""Test Gaze.measure_samples method."""
import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from pymovements import Events
from pymovements import Experiment
from pymovements import Gaze


def my_test_measure(column: str) -> pl.Expr:
    return pl.col(column).len().cast(pl.Int64).alias('my_measure')


def my_non_aggregating_measure(column: str) -> pl.Expr:
    return pl.col(column)


@pytest.mark.filterwarnings('ignore:Gaze contains samples but no.*:UserWarning')
@pytest.mark.parametrize(
    ('gaze_init_kwargs', 'measure', 'kwargs', 'expected'),
    [
        pytest.param(
            {
                'samples': pl.from_dict(
                    data={
                        'A': [1000, 1001, 1002, 1003],
                    },
                    schema={'A': pl.Int64},
                ),
            },
            'null_ratio',
            {'column': 'A'},
            pl.DataFrame(data={'null_ratio': [0.0]}),
            id='null_ratio_int_column_no_nulls',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    data={
                        'A': [1000, None, None, 1003],
                    }, schema={'A': pl.Int64},
                ),
            },
            'null_ratio',
            {'column': 'A'},
            pl.DataFrame(data={'null_ratio': [0.5]}),
            id='null_ratio_int_column_half_nulls',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    data={
                        'A': [1.0, np.nan, np.nan, 1.3],
                    }, schema={'A': pl.Float64},
                ),
            },
            'null_ratio',
            {'column': 'A'},
            pl.DataFrame(data={'null_ratio': [0.5]}),
            id='null_ratio_int_column_half_nans',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    data={
                        'A': [None, None, None, None],
                    }, schema={'A': pl.Int64},
                ),
            },
            'null_ratio',
            {'column': 'A'},
            pl.DataFrame(data={'null_ratio': [1.0]}),
            id='null_ratio_int_column_all_nulls',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    data={
                        'A': [0.0, 0.1, 0.2, 0.3],
                    }, schema={'A': pl.Float64},
                ),
            },
            'null_ratio',
            {'column': 'A'},
            pl.DataFrame(data={'null_ratio': [0.0]}),
            id='null_ratio_float_column_no_nulls',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    data={
                        'A': [0.0, None, None, 0.3],
                    }, schema={'A': pl.Float64},
                ),
            },
            'null_ratio',
            {'column': 'A'},
            pl.DataFrame(data={'null_ratio': [0.5]}),
            id='null_ratio_float_column_half_nulls',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    data={
                        'A': [None, None, None, None],
                    }, schema={'A': pl.Float64},
                ),
            },
            'null_ratio',
            {'column': 'A'},
            pl.DataFrame(data={'null_ratio': [1.0]}),
            id='null_ratio_float_column_all_nulls',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    data={
                        'A': ['a', 'b', 'c', 'd'],
                    }, schema={'A': pl.Utf8},
                ),
            },
            'null_ratio',
            {'column': 'A'},
            pl.DataFrame(data={'null_ratio': [0.0]}),
            id='null_ratio_str_column_no_nulls',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    data={
                        'A': ['a', None, None, 'd'],
                    }, schema={'A': pl.Utf8},
                ),
            },
            'null_ratio',
            {'column': 'A'},
            pl.DataFrame(data={'null_ratio': [0.5]}),
            id='null_ratio_str_column_half_nulls',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    data={
                        'A': [None, None, None, None],
                    }, schema={'A': pl.Utf8},
                ),
            },
            'null_ratio',
            {'column': 'A'},
            pl.DataFrame(data={'null_ratio': [1.0]}),
            id='null_ratio_str_column_all_nulls',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    data={'t': [1000, 1001, 1002], 'x': [0.1, 0.2, 0.3], 'y': [0.1, 0.2, 0.3]},
                ),
                'time_column': 't',
                'pixel_columns': ['x', 'y'],
            },
            'null_ratio',
            {'column': 'pixel'},
            pl.DataFrame(data={'null_ratio': [0.0]}),
            id='null_ratio_pixel_no_nulls',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    data={
                        't': [1000, 1001, 1002], 'x': [None, None, None], 'y': [None, None, None],
                    },
                ),
                'time_column': 't',
                'pixel_columns': ['x', 'y'],
            },
            'null_ratio',
            {'column': 'pixel'},
            pl.DataFrame(data={'null_ratio': [1.0]}),
            id='null_ratio_pixel_all_nulls',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    data={
                        't': [1000, 1001], 'x': [0.1, None], 'y': [0.2, None],
                    },
                ),
                'time_column': 't',
                'pixel_columns': ['x', 'y'],
            },
            'null_ratio',
            {'column': 'pixel'},
            pl.DataFrame(data={'null_ratio': [0.5]}),
            id='null_ratio_pixel_half_nulls',
        ),

        pytest.param(
            {
                'samples': pl.DataFrame(
                    data={
                        't': [1000, 1001], 'x': [0.1, np.nan], 'y': [0.2, np.nan],
                    },
                ),
                'time_column': 't',
                'pixel_columns': ['x', 'y'],
            },
            'null_ratio',
            {'column': 'pixel'},
            pl.DataFrame(data={'null_ratio': [0.5]}),
            id='null_ratio_pixel_half_nans',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    data={
                        't': [1000, 1001], 'x': [0.1, None], 'y': [0.2, None],
                    },
                ),
                'time_column': 't',
                'position_columns': ['x', 'y'],
            },
            'null_ratio',
            {'column': 'position'},
            pl.DataFrame(data={'null_ratio': [0.5]}),
            id='null_ratio_position_half_nulls',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    data={
                        't': [1000, 1001], 'x': [0.1, None], 'y': [0.2, None],
                    },
                ),
                'time_column': 't',
                'velocity_columns': ['x', 'y'],
            },
            'null_ratio',
            {'column': 'velocity'},
            pl.DataFrame(data={'null_ratio': [0.5]}),
            id='null_ratio_velocity_half_nulls',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    data={'A': [1000, 1001, 1002, 1003], 'trial': [1, 1, 1, 1]},
                    schema={'A': pl.Int64, 'trial': pl.Int64},
                ),
                'trial_columns': 'trial',
            },
            'null_ratio',
            {'column': 'A'},
            pl.DataFrame(data={'trial': [1], 'null_ratio': [0.0]}),
            id='null_ratio_int_column_no_nulls_single_trial',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    data={'A': [1000, 1001, None, None], 'trial': [1, 1, 2, 2]},
                    schema={'A': pl.Int64, 'trial': pl.Int64},
                ),
                'trial_columns': 'trial',
            },
            'null_ratio',
            {'column': 'A'},
            pl.DataFrame(data={'trial': [1, 2], 'null_ratio': [0.0, 1.0]}),
            id='null_ratio_int_column_no_nulls_two_trials',
        ),

        pytest.param(
            {
                'samples': pl.DataFrame({'time': [10, 15, 12]}),
            },
            'duration',
            {},
            pl.DataFrame({'duration': [5.0]}),
            id='duration_complete_gaze',
        ),

        pytest.param(
            {
                'samples': pl.DataFrame({
                    'time': [10, 15, 20, 28],
                    'trial': [1, 1, 2, 2],
                }),
                'trial_columns': 'trial',
            },
            'duration',
            {},
            pl.DataFrame({
                'trial': [1, 2],
                'duration': [5.0, 8.0],
            }),
            id='duration_two_trials',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    data={
                        'position': [[0.0, 0.0], [3.0, 4.0], [1.0, 1.0], [1.0, 1.0]],
                        'trial': [1, 1, 2, 2],
                    },
                    schema={'position': pl.List(pl.Float64), 'trial': pl.Int64},
                ),
                'trial_columns': 'trial',
            },
            'disposition',
            {},
            pl.DataFrame(data={'trial': [1, 2], 'disposition': [5.0, 0.0]}),
            id='disposition_two_trials',
        ),

        pytest.param(
            {
                'samples': pl.DataFrame(
                    data={'A': [], 'trial': []},
                    schema={'A': pl.Int64, 'trial': pl.Int64},
                ),
                'trial_columns': 'trial',
            },
            'null_ratio',
            {'column': 'A'},
            pl.DataFrame(
                data={'trial': [], 'null_ratio': []},
                schema={'trial': pl.Int64, 'null_ratio': pl.Float64},
            ),
            id='null_ratio_empty_samples_with_trials',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    data={'A': [1, 2, 3, 4], 'trial': [1, 1, 2, 2]},
                    schema={'A': pl.Int64, 'trial': pl.Int64},
                ),
                'trial_columns': 'trial',
            },
            my_non_aggregating_measure,
            {'column': 'A'},
            pl.DataFrame(
                data={'trial': [1, 2], 'A': [[1, 2], [3, 4]]},
                schema={'trial': pl.Int64, 'A': pl.List(pl.Int64)},
            ),
            id='non_aggregating_measure_two_trials_returns_list',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    data={
                        'A': [1000, 1001, 1002, 1003],
                    }, schema={'A': pl.Int64},
                ),
            },
            my_test_measure,
            {'column': 'A'},
            pl.DataFrame(data={'my_measure': [4]}),
            id='null_ratio_int_column_no_nulls',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    data={
                        'A': [1000, 1001, 1002, 1003, None],
                        'time': [0, 1, 2, 3, 4],
                    },
                    schema={'A': pl.Int64, 'time': pl.Int64},
                ),
            },
            'data_loss',
            {'column': 'A', 'sampling_rate': 1000},
            pl.DataFrame(data={'data_loss_ratio': [0.2]}),
            id='data_loss_ratio_explicit_sampling_rate',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    data={
                        'A': [1000, 1001, 1002, 1003, None],
                        'time': [0, 1, 2, 3, 4],
                    },
                    schema={'A': pl.Int64, 'time': pl.Int64},
                ),
            },
            'data_loss',
            {'column': 'A', 'sampling_rate': 1000, 'unit': 'time'},
            pl.DataFrame(data={'data_loss_time': [0.001]}),
            id='data_loss_time_explicit_sampling_rate',
        ),

        pytest.param(
            {
                'experiment': Experiment(sampling_rate=1000),
                'samples': pl.from_dict(
                    data={
                        'A': [1000, 1001, 1002, 1003, None],
                        'time': [0, 1, 2, 3, 4],
                    },
                    schema={'A': pl.Int64, 'time': pl.Int64},
                ),
            },
            'data_loss',
            {'column': 'A', 'unit': 'time'},
            pl.DataFrame(data={'data_loss_time': [0.001]}),
            id='data_loss_time_sampling_rate_sourced_from_experiment',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    data={
                        'A': [1000, 1001, 1002, 1003, None],
                        't': [0, 1, 2, 3, 4],
                    },
                    schema={'A': pl.Int64, 't': pl.Int64},
                ),
            },
            'data_loss',
            {'column': 'A', 'time_column': 't', 'sampling_rate': 1000},
            pl.DataFrame(data={'data_loss_ratio': [0.2]}),
            id='data_loss_explicit_time_column',
        ),
    ],
)
def test_measure_samples(gaze_init_kwargs, measure, kwargs, expected):
    gaze = Gaze(**gaze_init_kwargs)
    df = gaze.measure_samples(measure, **kwargs)
    assert_frame_equal(df, expected)


@pytest.mark.parametrize(
    ('kwargs', 'expected'),
    [
        pytest.param({}, [20.0, 10.0], id='experiment_rate'),
        pytest.param({'sampling_rate': 200}, [10.0, 5.0], id='explicit_rate'),
    ],
)
def test_measure_samples_valid_duration_per_trial(kwargs, expected):
    gaze = Gaze(
        samples=pl.DataFrame({
            'time': [0, 10, 30, 0, 10],
            'pixel': [[1.0, 2.0], None, [3.0, 4.0], [5.0, 6.0], [7.0, None]],
            'trial': [1, 1, 1, 2, 2],
        }),
        experiment=Experiment(sampling_rate=100),
        trial_columns='trial',
    )
    result = gaze.measure_samples('duration', exclude_missing=True, column='pixel', **kwargs)

    assert_frame_equal(result, pl.DataFrame({'trial': [1, 2], 'duration': expected}))


@pytest.mark.filterwarnings('ignore:Gaze contains samples but no.*:UserWarning')
@pytest.mark.parametrize(
    ('gaze_init_kwargs', 'measure', 'kwargs', 'expected_exception', 'message'),
    [
        pytest.param(
            {
                'samples': pl.from_dict(
                    data={
                        'A': [1000, 1001, 1002, 1003, None],
                        'time': [0, 1, 2, 3, 4],
                    },
                    schema={'A': pl.Int64, 'time': pl.Int64},
                ),
            },
            'data_loss',
            {'column': 'A', 'unit': 'time'},
            TypeError,
            "data_loss.* missing 1 required keyword-only argument: 'sampling_rate'",
            id='data_loss_sampling_rate_missing_experiment',
        ),
        pytest.param(
            {
                'samples': pl.from_dict(
                    data={
                        'A': [1000, 1001, 1002, 1003, None],
                        'time': [0, 1, 2, 3, 4],
                    },
                    schema={'A': pl.Int64, 'time': pl.Int64},
                ),
                'experiment': Experiment(distance_cm=30, sampling_rate=None),
            },
            'data_loss',
            {'column': 'A', 'unit': 'time'},
            TypeError,
            "data_loss.* missing 1 required keyword-only argument: 'sampling_rate'",
            id='data_loss_sampling_rate_none_in_experiment',
        ),
    ],
)
def test_measure_samples_raises(gaze_init_kwargs, measure, kwargs, expected_exception, message):
    gaze = Gaze(**gaze_init_kwargs)
    with pytest.raises(expected_exception, match=message):
        gaze.measure_samples(measure, **kwargs)


def test_gaze_compute_event_properties_time_based_sample_measure():
    # Sample measures using the time column (data_loss) expect numeric milliseconds
    # and must work on the Duration time column of the samples frame.
    gaze = Gaze(
        pl.DataFrame(
            {
                'time': [0, 1, 2, 3],
                'x': [0.0, None, 2.0, 3.0],
                'y': [0.0, None, 2.0, 3.0],
            },
        ),
        time_column='time',
        time_unit='ms',
        pixel_columns=['x', 'y'],
        events=Events(
            name=['fixation'], onsets=[0], offsets=[3], offsets_inclusive=True, sampling_rate=1000,
        ),
    )

    gaze.compute_event_properties(('data_loss', {'column': 'pixel', 'sampling_rate': 1000.0}))

    assert gaze.events.frame['data_loss_ratio'].to_list() == [0.25]
