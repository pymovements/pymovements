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
"""Test functionality of the blink detection algorithm."""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from pymovements import Events
from pymovements.events import blink
from pymovements.events.detection.library import EventDetectionLibrary


@pytest.mark.parametrize(
    ('kwargs', 'expected_error', 'expected_message'),
    [
        pytest.param(
            {
                'sampling_rate': 1000,
                'pupil': pl.repeat('s', 10, eager=True),
            },
            TypeError,
            r'pupil dtype must be float or int but is String',
            id='str_pupil_raises_type_error',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'pupil': pl.repeat(pl.lit([1, 1]), 10, eager=True),
            },
            TypeError,
            r'pupil dtype must be float or int but is List\(Int64\)',
            id='2d_pupil_raises_type_error',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'pupil': np.ones((10, 2)),
            },
            ValueError,
            r'pupil must be a 1D array, but got array with shape \(10, 2\)',
            id='2d_pupil_raises_value_error_numpy',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'pupil': pl.ones(10, eager=True),
                'timesteps': pl.repeat('b', 10, eager=True),
            },
            TypeError,
            r'timesteps dtype must be float or int but is String',
            id='timesteps_str_raises_type_error',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'pupil': pl.ones(10, eager=True),
                'timesteps': pl.arange(20, eager=True),
            },
            ValueError,
            'The sequences "pupil" and "timesteps" must be of equal length.',
            id='pupil_timesteps_length_mismatch_raises_value_error',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'pupil': np.ones(10),
                'timesteps': np.arange(20, dtype=int),
            },
            ValueError,
            'The sequences "pupil" and "timesteps" must be of equal length.',
            id='pupil_timesteps_length_mismatch_raises_value_error_numpy',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'pupil': np.ones(10),
                'delta': -1.0,
            },
            ValueError,
            'delta must be positive, but got -1.0',
            id='negative_delta_raises_value_error',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'pupil': np.ones(10),
                'delta': 0.0,
            },
            ValueError,
            'delta must be positive, but got 0.0',
            id='zero_delta_raises_value_error',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'pupil': np.ones(10),
                'minimum_duration': -1,
            },
            ValueError,
            'minimum_duration must not be negative, but got -1',
            id='negative_minimum_duration_raises_value_error',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'pupil': np.ones(100),
                'minimum_gap': '5',
            },
            TypeError,
            'minimum_gap must be a number, a timedelta or a polars duration expression',
            id='str_minimum_gap_raises_type_error',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'pupil': np.ones(100),
                'minimum_gap': -1,
            },
            ValueError,
            'minimum_gap must not be negative or NaN, but got -1',
            id='negative_minimum_gap_raises_value_error',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'pupil': np.ones(100),
                'minimum_gap': np.nan,
            },
            ValueError,
            'minimum_gap must not be negative or NaN, but got nan',
            id='nan_minimum_gap_raises_value_error',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'pupil': np.ones(10),
                'maximum_duration': 0,
            },
            ValueError,
            'maximum_duration must be positive or None, but got 0',
            id='zero_maximum_duration_raises_value_error',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'pupil': np.ones(10),
                'maximum_duration': -1,
            },
            ValueError,
            'maximum_duration must be positive or None, but got -1',
            id='negative_maximum_duration_raises_value_error',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'pupil': np.ones(10),
                'minimum_duration': 100,
                'maximum_duration': 50,
            },
            ValueError,
            'maximum_duration must be >= minimum_duration',
            id='maximum_less_than_minimum_raises_value_error',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'pupil': np.ones(10),
                'minimum_candidates_around_gap': None,
            },
            TypeError,
            'minimum_candidates_around_gap must be an int or a sequence of int',
            id='minimum_candidate_duration_to_absorb_gap_none_raises_type_error',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'pupil': np.ones(10),
                'minimum_candidates_around_gap': 'test',
            },
            TypeError,
            'minimum_candidates_around_gap must be an int or a sequence of int',
            id='minimum_candidate_duration_to_absorb_gap_str_raises_type_error',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'pupil': np.ones(10),
                'minimum_candidates_around_gap': (1, 'test'),
            },
            TypeError,
            'minimum_candidates_around_gap must be an int or a sequence of int',
            id='minimum_candidate_duration_to_absorb_gap_str_tuple_raises_type_error',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'pupil': np.ones(10),
                'minimum_candidates_around_gap': (1, 2, 3),
            },
            ValueError,
            'minimum_candidates_around_gap must be an int or a sequence of length 2',
            id='minimum_candidate_duration_to_absorb_gap_length_3_raises_value_error',
        ),
    ],
)
def test_blink_raise_error(kwargs, expected_error, expected_message):
    """Test if blink raises expected error."""
    with pytest.raises(expected_error, match=expected_message):
        blink(**kwargs)


@pytest.mark.parametrize(
    ('kwargs', 'expected'),
    [
        pytest.param(
            {
                'sampling_rate': 1000,
                'pupil': pl.repeat(500.0, 200, eager=True),
                'timesteps': pl.arange(200, eager=True),
            },
            Events(),
            id='constant_pupil_no_blinks',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'pupil': np.full(200, 500.0),
                'timesteps': np.arange(200, dtype=int),
            },
            Events(),
            id='constant_pupil_no_blinks_numpy',
        ),
        pytest.param(
            # Zero-pupil blink: 80 samples. Auto-delta also flags the transition 0->500 at step 90,
            # expanding the blink by 1 sample on the right side.
            # Flagged region: samples 10..90, duration = 80.
            {
                'sampling_rate': 1000,
                'pupil': pl.concat([
                    pl.repeat(500.0, 10, eager=True),
                    pl.repeat(0.0, 80, eager=True),
                    pl.repeat(500.0, 110, eager=True),
                ]),
                'timesteps': pl.arange(200, eager=True),
            },
            Events(
                name='blink', onsets=[10], durations=[81],
                sampling_rate=1000,
            ),
            id='zero_pupil_detected_as_blink',
        ),
        pytest.param(
            # Zero-pupil blink: 80 samples. Auto-delta also flags the transition 0->500 at step 90,
            # expanding the blink by 1 sample on the right side.
            # Flagged region: samples 10..90, duration = 80.
            {
                'sampling_rate': 1000,
                'pupil': np.concatenate([
                    np.full(10, 500.0),
                    np.full(80, 0.0),
                    np.full(110, 500.0),
                ]),
                'timesteps': np.arange(200, dtype=int),
            },
            Events(
                name='blink', onsets=[10], durations=[81],
                sampling_rate=1000,
            ),
            id='zero_pupil_detected_as_blink_numpy',
        ),
        pytest.param(
            # NaN blink: 80 samples. NaN diffs are excluded from delta flagging,
            # so only the NaN samples themselves are candidate_mask.
            # Flagged region: samples 10..89, duration = 79.
            {
                'sampling_rate': 1000,
                'pupil': pl.concat([
                    pl.repeat(500.0, 10, eager=True),
                    pl.repeat(None, 80, dtype=pl.Float64, eager=True),
                    pl.repeat(500.0, 110, eager=True),
                ]),
                'timesteps': pl.arange(200, eager=True),
            },
            Events(
                name='blink', onsets=[10], durations=[80],
                sampling_rate=1000,
            ),
            id='nan_pupil_detected_as_blink',
        ),
        pytest.param(
            # NaN blink: 80 samples. NaN diffs are excluded from delta flagging,
            # so only the NaN samples themselves are candidate_mask.
            # Flagged region: samples 10..89, duration = 79.
            {
                'sampling_rate': 1000,
                'pupil': np.concatenate([
                    np.full(10, 500.0),
                    np.full(80, np.nan),
                    np.full(110, 500.0),
                ]),
                'timesteps': np.arange(200, dtype=int),
            },
            Events(
                name='blink', onsets=[10], durations=[80],
                sampling_rate=1000,
            ),
            id='nan_pupil_detected_as_blink_numpy',
        ),
        pytest.param(
            # NaN blink with explicit timesteps starting at 1000.
            {
                'sampling_rate': 1000,
                'pupil': pl.concat([
                    pl.repeat(500.0, 10, eager=True),
                    pl.repeat(None, 80, dtype=pl.Float64, eager=True),
                    pl.repeat(500.0, 110, eager=True),
                ]),
                'timesteps': pl.arange(1000, 1200, eager=True),
            },
            Events(
                name='blink', onsets=[1010], durations=[80],
                sampling_rate=1000,
            ),
            id='with_explicit_timesteps',
        ),
        pytest.param(
            # A Duration timesteps series is converted to milliseconds internally and yields
            # the same events as the equivalent integer-millisecond timesteps.
            {
                'sampling_rate': 1000,
                'pupil': pl.concat([
                    pl.repeat(500.0, 10, eager=True),
                    pl.repeat(None, 80, dtype=pl.Float64, eager=True),
                    pl.repeat(500.0, 110, eager=True),
                ]),
                'timesteps': pl.Series(np.arange(1000, 1200)).cast(pl.Duration('ms')),
            },
            Events(
                name='blink', onsets=[1010], durations=[80],
                sampling_rate=1000,
            ),
            id='with_explicit_timesteps_with_duration_timesteps',
        ),
        pytest.param(
            # NaN blink with explicit timesteps starting at 1000.
            {
                'sampling_rate': 1000,
                'pupil': np.concatenate([
                    np.full(10, 500.0),
                    np.full(80, np.nan),
                    np.full(110, 500.0),
                ]),
                'timesteps': np.arange(1000, 1200, dtype=int),
            },
            Events(
                name='blink', onsets=[1010], durations=[80],
                sampling_rate=1000,
            ),
            id='with_explicit_timesteps_numpy',
        ),
        pytest.param(
            # Two NaN blinks of 80 ms each, separated by 100 good samples.
            {
                'sampling_rate': 1000,
                'pupil': pl.concat([
                    pl.repeat(500.0, 10, eager=True),
                    pl.repeat(None, 80, dtype=pl.Float64, eager=True),
                    pl.repeat(500.0, 100, eager=True),
                    pl.repeat(None, 80, dtype=pl.Float64, eager=True),
                    pl.repeat(500.0, 30, eager=True),
                ]),
                'timesteps': pl.arange(300, eager=True),
                'minimum_gap': 0,
            },
            Events(
                name='blink', onsets=[10, 190], durations=[80, 80],
                sampling_rate=1000,
            ),
            id='two_separate_blinks',
        ),
        pytest.param(
            # Two NaN blinks of 80 ms each, separated by 100 good samples.
            {
                'sampling_rate': 1000,
                'pupil': np.concatenate([
                    np.full(10, 500.0),
                    np.full(80, np.nan),
                    np.full(100, 500.0),
                    np.full(80, np.nan),
                    np.full(30, 500.0),
                ]),
                'timesteps': np.arange(300, dtype=int),
                'minimum_gap': 0,
            },
            Events(
                name='blink', onsets=[10, 190], durations=[80, 80],
                sampling_rate=1000,
            ),
            id='two_separate_blinks_numpy',
        ),
        pytest.param(
            # Two NaN blinks with a 3-sample gap, which spans 3 ms at 1000 Hz and is covered by
            # minimum_gap=3.
            # Region 1: 10..89, gap: 90,91,92, Region 2: 93..172.
            # After absorption: single event 10..172, duration = 163.
            {
                'sampling_rate': 1000,
                'pupil': pl.concat([
                    pl.repeat(500.0, 10, eager=True),
                    pl.repeat(None, 80, dtype=pl.Float64, eager=True),
                    pl.repeat(500.0, 3, eager=True),
                    pl.repeat(None, 80, dtype=pl.Float64, eager=True),
                    pl.repeat(500.0, 27, eager=True),
                ]),
                'timesteps': pl.arange(200, eager=True),
                'minimum_gap': 3,
                'minimum_candidates_around_gap': 2,
            },
            Events(
                name='blink', onsets=[10], durations=[163],
                sampling_rate=1000,
            ),
            id='island_absorption_merges_nearby_events',
        ),
        pytest.param(
            # Two NaN blinks with a 3-sample gap, which spans 3 ms at 1000 Hz and is covered by
            # minimum_gap=3.
            # Region 1: 10..89, gap: 90,91,92, Region 2: 93..172.
            # After absorption: single event 10..172, duration = 163.
            {
                'sampling_rate': 1000,
                'pupil': np.concatenate([
                    np.full(10, 500.0),
                    np.full(80, np.nan),
                    np.full(3, 500.0),
                    np.full(80, np.nan),
                    np.full(27, 500.0),
                ]),
                'timesteps': np.arange(200, dtype=int),
                'minimum_gap': 3,
                'minimum_candidates_around_gap': 2,
            },
            Events(
                name='blink', onsets=[10], durations=[163],
                sampling_rate=1000,
            ),
            id='island_absorption_merges_nearby_events_numpy',
        ),
        pytest.param(
            # Two NaN blinks with a 3-sample gap, which spans 3 ms at 1000 Hz and is covered by
            # minimum_gap=3.
            # Region 1: 10..89, gap: 90,91,92, Region 2: 93..172.
            # Not absorbed because the 80 flagged samples left of the gap are fewer than the 81
            # required. Two events remain: 10..89 and 93..172, duration = 80 each.
            {
                'sampling_rate': 1000,
                'pupil': pl.concat([
                    pl.repeat(500.0, 10, eager=True),
                    pl.repeat(None, 80, dtype=pl.Float64, eager=True),
                    pl.repeat(500.0, 3, eager=True),
                    pl.repeat(None, 80, dtype=pl.Float64, eager=True),
                    pl.repeat(500.0, 27, eager=True),
                ]),
                'timesteps': pl.arange(200, eager=True),
                'minimum_gap': 3,
                'minimum_candidates_around_gap': (81, 2),
            },
            Events(
                name='blink', onsets=[10, 93], durations=[80, 80],
                sampling_rate=1000,
            ),
            id='island_absorption_left_candidate_too_short',
        ),
        pytest.param(
            # Two NaN blinks with a 3-sample gap, which spans 3 ms at 1000 Hz and is covered by
            # minimum_gap=3.
            # Region 1: 10..89, gap: 90,91,92, Region 2: 93..172.
            # Not absorbed because the 80 flagged samples left of the gap are fewer than the 81
            # required. Two events remain: 10..89 and 93..172, duration = 80 each.
            {
                'sampling_rate': 1000,
                'pupil': np.concatenate([
                    np.full(10, 500.0),
                    np.full(80, np.nan),
                    np.full(3, 500.0),
                    np.full(80, np.nan),
                    np.full(27, 500.0),
                ]),
                'timesteps': np.arange(200, dtype=int),
                'minimum_gap': 3,
                'minimum_candidates_around_gap': (81, 2),
            },
            Events(
                name='blink', onsets=[10, 93], durations=[80, 80],
                sampling_rate=1000,
            ),
            id='island_absorption_left_candidate_too_short_numpy',
        ),
        pytest.param(
            # Same layout but absorption disabled — two separate blink events.
            {
                'sampling_rate': 1000,
                'pupil': pl.concat([
                    pl.repeat(500.0, 10, eager=True),
                    pl.repeat(None, 80, dtype=pl.Float64, eager=True),
                    pl.repeat(500.0, 3, eager=True),
                    pl.repeat(None, 80, dtype=pl.Float64, eager=True),
                    pl.repeat(500.0, 27, eager=True),
                ]),
                'timesteps': pl.arange(200, eager=True),
                'minimum_gap': 0,
            },
            Events(
                name='blink', onsets=[10, 93], durations=[80, 80],
                sampling_rate=1000,
            ),
            id='max_value_run_0_disables_absorption',
        ),
        pytest.param(
            # Same layout but absorption disabled — two separate blink events.
            {
                'sampling_rate': 1000,
                'pupil': np.concatenate([
                    np.full(10, 500.0),
                    np.full(80, np.nan),
                    np.full(3, 500.0),
                    np.full(80, np.nan),
                    np.full(27, 500.0),
                ]),
                'timesteps': np.arange(200, dtype=int),
                'minimum_gap': 0,
            },
            Events(
                name='blink', onsets=[10, 93], durations=[80, 80],
                sampling_rate=1000,
            ),
            id='max_value_run_0_disables_absorption_numpy',
        ),
        pytest.param(
            # 30 ms NaN blink — below default minimum_duration=50, filtered out.
            {
                'sampling_rate': 1000,
                'pupil': pl.concat([
                    pl.repeat(500.0, 10, eager=True),
                    pl.repeat(None, 31, dtype=pl.Float64, eager=True),
                    pl.repeat(500.0, 159, eager=True),
                ]),
                'timesteps': pl.arange(200, eager=True),
                'minimum_gap': 0,
            },
            Events(),
            id='minimum_duration_filters_short_events',
        ),
        pytest.param(
            # 30 ms NaN blink — below default minimum_duration=50, filtered out.
            {
                'sampling_rate': 1000,
                'pupil': np.concatenate([
                    np.full(10, 500.0),
                    np.full(31, np.nan),
                    np.full(159, 500.0),
                ]),
                'timesteps': np.arange(200, dtype=int),
                'minimum_gap': 0,
            },
            Events(),
            id='minimum_duration_filters_short_events_numpy',
        ),
        pytest.param(
            # 600 ms NaN blink — above default maximum_duration=500, filtered out.
            {
                'sampling_rate': 1000,
                'pupil': pl.concat([
                    pl.repeat(500.0, 10, eager=True),
                    pl.repeat(None, 601, dtype=pl.Float64, eager=True),
                    pl.repeat(500.0, 89, eager=True),
                ]),
                'timesteps': pl.arange(700, eager=True),
                'minimum_gap': 0,
            },
            Events(),
            id='maximum_duration_filters_long_events',
        ),
        pytest.param(
            # 600 ms NaN blink — above default maximum_duration=500, filtered out.
            {
                'sampling_rate': 1000,
                'pupil': np.concatenate([
                    np.full(10, 500.0),
                    np.full(601, np.nan),
                    np.full(89, 500.0),
                ]),
                'timesteps': np.arange(700, dtype=int),
                'minimum_gap': 0,
            },
            Events(),
            id='maximum_duration_filters_long_events_numpy',
        ),
        pytest.param(
            # maximum_duration=None disables upper bound — 600 ms blink passes.
            {
                'sampling_rate': 1000,
                'pupil': pl.concat([
                    pl.repeat(500.0, 10, eager=True),
                    pl.repeat(None, 601, dtype=pl.Float64, eager=True),
                    pl.repeat(500.0, 89, eager=True),
                ]),
                'timesteps': pl.arange(700, eager=True),
                'minimum_gap': 0,
                'maximum_duration': None,
                'minimum_duration': 1,
            },
            Events(
                name='blink', onsets=[10], durations=[601],
                sampling_rate=1000,
            ),
            id='maximum_duration_none_disables_upper_bound',
        ),
        pytest.param(
            # maximum_duration=None disables upper bound — 600 ms blink passes.
            {
                'sampling_rate': 1000,
                'pupil': np.concatenate([
                    np.full(10, 500.0),
                    np.full(601, np.nan),
                    np.full(89, 500.0),
                ]),
                'timesteps': np.arange(700, dtype=int),
                'minimum_gap': 0,
                'maximum_duration': None,
                'minimum_duration': 1,
            },
            Events(
                name='blink', onsets=[10], durations=[601],
                sampling_rate=1000,
            ),
            id='maximum_duration_none_disables_upper_bound_numpy',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'pupil': pl.Series([], dtype=float),
            },
            Events(),
            id='empty_input_no_events',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'pupil': np.array([], dtype=float),
            },
            Events(),
            id='empty_input_no_events_numpy',
        ),
        pytest.param(
            # All NaN, 100 samples = 99 ms duration.
            {
                'sampling_rate': 1000,
                'pupil': pl.repeat(None, 100, dtype=pl.Float64, eager=True),
                'timesteps': pl.arange(100, eager=True),
                'minimum_duration': 1,
                'maximum_duration': None,
            },
            Events(
                name='blink', onsets=[0], durations=[100],
                sampling_rate=1000,
            ),
            id='all_nan_single_blink_event',
        ),
        pytest.param(
            # All NaN, 100 samples = 99 ms duration.
            {
                'sampling_rate': 1000,
                'pupil': np.full(100, np.nan),
                'timesteps': np.arange(100, dtype=int),
                'minimum_duration': 1,
                'maximum_duration': None,
            },
            Events(
                name='blink', onsets=[0], durations=[100],
                sampling_rate=1000,
            ),
            id='all_nan_single_blink_event_numpy',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'pupil': pl.concat([
                    pl.repeat(500.0, 10, eager=True),
                    pl.repeat(None, 80, dtype=pl.Float64, eager=True),
                    pl.repeat(500.0, 110, eager=True),
                ]),
                'timesteps': pl.arange(200, eager=True),
                'name': 'my_blink',
            },
            Events(
                name='my_blink', onsets=[10], durations=[80],
                sampling_rate=1000,
            ),
            id='custom_name_parameter',
        ),
        pytest.param(
            {
                'sampling_rate': 1000,
                'pupil': np.concatenate([
                    np.full(10, 500.0),
                    np.full(80, np.nan),
                    np.full(110, 500.0),
                ]),
                'timesteps': np.arange(200, dtype=int),
                'name': 'my_blink',
            },
            Events(
                name='my_blink', onsets=[10], durations=[80],
                sampling_rate=1000,
            ),
            id='custom_name_parameter_numpy',
        ),
        pytest.param(
            # Explicit delta with all-NaN pupil — valid_diffs is empty so delta
            # flagging is skipped, but NaN flagging still catches everything.
            {
                'sampling_rate': 1000,
                'pupil': pl.repeat(None, 100, dtype=pl.Float64, eager=True),
                'timesteps': pl.arange(100, eager=True),
                'delta': 10.0,
                'minimum_duration': 1,
                'maximum_duration': None,
            },
            Events(
                name='blink', onsets=[0], durations=[100],
                sampling_rate=1000,
            ),
            id='explicit_delta_all_nan_no_valid_diffs',
        ),
        pytest.param(
            # Explicit delta with all-NaN pupil — valid_diffs is empty so delta
            # flagging is skipped, but NaN flagging still catches everything.
            {
                'sampling_rate': 1000,
                'pupil': np.full(100, np.nan),
                'timesteps': np.arange(100, dtype=int),
                'delta': 10.0,
                'minimum_duration': 1,
                'maximum_duration': None,
            },
            Events(
                name='blink', onsets=[0], durations=[100],
                sampling_rate=1000,
            ),
            id='explicit_delta_all_nan_no_valid_diffs_numpy',
        ),
        pytest.param(
            # Single-sample pupil: its duration is one interval (1 ms), so minimum_duration=2
            # filters it.
            {
                'sampling_rate': 1000,
                'pupil': pl.Series([None], dtype=pl.Float64),
                'timesteps': pl.ones(1, eager=True),
                'minimum_duration': 2,
                'maximum_duration': None,
            },
            Events(),
            id='single_nan_sample_filtered_by_duration',
        ),
        pytest.param(
            # Single-sample pupil: its duration is one interval (1 ms), so minimum_duration=2
            # filters it.
            {
                'sampling_rate': 1000,
                'pupil': np.array([np.nan]),
                'timesteps': np.array([0], dtype=int),
                'minimum_duration': 2,
                'maximum_duration': None,
            },
            Events(),
            id='single_nan_sample_filtered_by_duration_numpy',
        ),
        pytest.param(
            # Explicit delta with valid (non-NaN) data — exercises the delta flagging path.
            # The large jump from 500 to 100 (diff=400 > delta=50) flags the
            # transition samples. With minimum_gap=0, only the two edge
            # transitions are candidate_mask as separate short events.
            {
                'sampling_rate': 1000,
                'pupil': pl.concat([
                    pl.repeat(500.0, 10, eager=True),
                    pl.repeat(100.0, 80, eager=True),
                    pl.repeat(500.0, 110, eager=True),
                ]),
                'timesteps': pl.arange(200, eager=True),
                'delta': 50.0,
                'minimum_duration': 0,
                'maximum_duration': None,
                'minimum_gap': 0,
            },
            Events(
                name='blink', onsets=[10, 90], durations=[1, 1],
                sampling_rate=1000,
            ),
            id='explicit_delta_with_valid_diffs',
        ),
        pytest.param(
            # Explicit delta with valid (non-NaN) data — exercises the delta flagging path.
            # The large jump from 500 to 100 (diff=400 > delta=50) flags the
            # transition samples. With minimum_gap=0, only the two edge
            # transitions are candidate_mask as separate short events.
            {
                'sampling_rate': 1000,
                'pupil': np.concatenate([
                    np.full(10, 500.0),
                    np.full(80, 100.0),
                    np.full(110, 500.0),
                ]),
                'timesteps': np.arange(200, dtype=int),
                'delta': 50.0,
                'minimum_duration': 0,
                'maximum_duration': None,
                'minimum_gap': 0,
            },
            Events(
                name='blink', onsets=[10, 90], durations=[1, 1],
                sampling_rate=1000,
            ),
            id='explicit_delta_with_valid_diffs_numpy',
        ),
        pytest.param(
            # Explicit delta with valid (non-NaN) data — exercises the delta flagging path.
            # The large jump from 500 to 100 (diff=400 > delta=50) flags the
            # transition samples. With minimum_gap=0, only the two edge
            # transitions are candidate_mask as separate short events.
            {
                'sampling_rate': 1000,
                'pupil': pl.concat([
                    pl.repeat(500.0, 10, eager=True),
                    pl.repeat(100.0, 80, eager=True),
                    pl.repeat(500.0, 110, eager=True),
                ]),
                'timesteps': pl.arange(200, eager=True),
                'delta': 50.0,
                'minimum_duration': 1,
                'maximum_duration': None,
                'minimum_gap': 0,
            },
            Events(
                name='blink', onsets=[10, 90], durations=[1, 1],
                sampling_rate=1000,
            ),
            id='explicit_delta_with_valid_diffs_minimum_duration_one_interval',
        ),
        pytest.param(
            # Explicit delta with valid (non-NaN) data — exercises the delta flagging path.
            # The large jump from 500 to 100 (diff=400 > delta=50) flags the
            # transition samples. With minimum_gap=0, only the two edge
            # transitions are candidate_mask as separate short events.
            {
                'sampling_rate': 1000,
                'pupil': np.concatenate([
                    np.full(10, 500.0),
                    np.full(80, 100.0),
                    np.full(110, 500.0),
                ]),
                'timesteps': np.arange(200, dtype=int),
                'delta': 50.0,
                'minimum_duration': 1,
                'maximum_duration': None,
                'minimum_gap': 0,
            },
            Events(
                name='blink', onsets=[10, 90], durations=[1, 1],
                sampling_rate=1000,
            ),
            id='explicit_delta_with_valid_diffs_minimum_duration_one_interval_numpy',
        ),
        pytest.param(
            # Short unflagged gap at the start of the array — not enough candidate_mask
            # samples before it, so absorption is rejected (False branch of
            # _merge_blink_candidates line 256).
            {
                'sampling_rate': 1000,
                'pupil': pl.concat([
                    pl.repeat(500.0, 2, eager=True),
                    pl.repeat(None, 80, dtype=pl.Float64, eager=True),
                    pl.repeat(500.0, 118, eager=True),
                ]),
                'timesteps': pl.arange(200, eager=True),
                'minimum_gap': 3,
                'minimum_candidates_around_gap': 2,
                'minimum_duration': 1,
                'maximum_duration': None,
            },
            Events(
                name='blink', onsets=[2], durations=[80],
                sampling_rate=1000,
            ),
            id='absorption_rejected_at_boundary',
        ),
        pytest.param(
            # Short unflagged gap at the start of the array — not enough candidate_mask
            # samples before it, so absorption is rejected (False branch of
            # _merge_blink_candidates line 256).
            {
                'sampling_rate': 1000,
                'pupil': np.concatenate([
                    np.full(2, 500.0),
                    np.full(80, np.nan),
                    np.full(118, 500.0),
                ]),
                'timesteps': np.arange(200, dtype=int),
                'minimum_gap': 3,
                'minimum_candidates_around_gap': 2,
                'minimum_duration': 1,
                'maximum_duration': None,
            },
            Events(
                name='blink', onsets=[2], durations=[80],
                sampling_rate=1000,
            ),
            id='absorption_rejected_at_boundary_numpy',
        ),
        pytest.param(
            # Two NaN blinks at 500 Hz with a 2-sample gap, which spans 4 ms on the grid.
            # Region 1: samples 10..89 (20..178 ms), gap: samples 90, 91, Region 2: samples
            # 92..171 (184..342 ms). minimum_gap=5 ms covers the gap, so both regions merge.
            {
                'sampling_rate': 500,
                'pupil': pl.concat([
                    pl.repeat(500.0, 10, eager=True),
                    pl.repeat(None, 80, dtype=pl.Float64, eager=True),
                    pl.repeat(500.0, 2, eager=True),
                    pl.repeat(None, 80, dtype=pl.Float64, eager=True),
                    pl.repeat(500.0, 28, eager=True),
                ]),
                'minimum_gap': 5,
            },
            Events(
                name='blink', onsets=[20], durations=[324],
                sampling_rate=500,
            ),
            id='gap_in_time_unit_absorbed_at_500hz',
        ),
        pytest.param(
            # Two NaN blinks at 500 Hz with a 2-sample gap, which spans 4 ms on the grid.
            # Region 1: samples 10..89 (20..178 ms), gap: samples 90, 91, Region 2: samples
            # 92..171 (184..342 ms). minimum_gap=5 ms covers the gap, so both regions merge.
            {
                'sampling_rate': 500,
                'pupil': np.concatenate([
                    np.full(10, 500.0),
                    np.full(80, np.nan),
                    np.full(2, 500.0),
                    np.full(80, np.nan),
                    np.full(28, 500.0),
                ]),
                'minimum_gap': 5,
            },
            Events(
                name='blink', onsets=[20], durations=[324],
                sampling_rate=500,
            ),
            id='gap_in_time_unit_absorbed_at_500hz_numpy',
        ),
        pytest.param(
            # Same trace as above. minimum_gap=3 ms is shorter than the 4 ms gap, so the two
            # regions stay separate although the gap is only 2 samples long.
            {
                'sampling_rate': 500,
                'pupil': pl.concat([
                    pl.repeat(500.0, 10, eager=True),
                    pl.repeat(None, 80, dtype=pl.Float64, eager=True),
                    pl.repeat(500.0, 2, eager=True),
                    pl.repeat(None, 80, dtype=pl.Float64, eager=True),
                    pl.repeat(500.0, 28, eager=True),
                ]),
                'minimum_gap': 3,
            },
            Events(
                name='blink', onsets=[20, 184], durations=[160, 160],
                sampling_rate=500,
            ),
            id='gap_in_time_unit_kept_at_500hz',
        ),
        pytest.param(
            # Same trace as above. minimum_gap=3 ms is shorter than the 4 ms gap, so the two
            # regions stay separate although the gap is only 2 samples long.
            {
                'sampling_rate': 500,
                'pupil': np.concatenate([
                    np.full(10, 500.0),
                    np.full(80, np.nan),
                    np.full(2, 500.0),
                    np.full(80, np.nan),
                    np.full(28, 500.0),
                ]),
                'minimum_gap': 3,
            },
            Events(
                name='blink', onsets=[20, 184], durations=[160, 160],
                sampling_rate=500,
            ),
            id='gap_in_time_unit_kept_at_500hz_numpy',
        ),
        pytest.param(
            # Same trace as above. minimum_gap=4 ms equals the span of the 2-sample gap, so the
            # two regions merge: a run is absorbed if it spans at most the gap.
            {
                'sampling_rate': 500,
                'pupil': pl.concat([
                    pl.repeat(500.0, 10, eager=True),
                    pl.repeat(None, 80, dtype=pl.Float64, eager=True),
                    pl.repeat(500.0, 2, eager=True),
                    pl.repeat(None, 80, dtype=pl.Float64, eager=True),
                    pl.repeat(500.0, 28, eager=True),
                ]),
                'minimum_gap': 4,
            },
            Events(
                name='blink', onsets=[20], durations=[324],
                sampling_rate=500,
            ),
            id='gap_in_time_unit_absorbed_at_boundary_500hz',
        ),
        pytest.param(
            # Two NaN blinks at 2000 Hz with an 8-sample gap, which spans 4 ms on the grid.
            # Region 1: samples 10..169 (5..84.5 ms), gap: samples 170..177, Region 2: samples
            # 178..337 (89..168.5 ms). minimum_gap=5 ms covers the gap although it is 8 samples
            # long, so both regions merge.
            {
                'sampling_rate': 2000,
                'pupil': pl.concat([
                    pl.repeat(500.0, 10, eager=True),
                    pl.repeat(None, 160, dtype=pl.Float64, eager=True),
                    pl.repeat(500.0, 8, eager=True),
                    pl.repeat(None, 160, dtype=pl.Float64, eager=True),
                    pl.repeat(500.0, 22, eager=True),
                ]),
                'minimum_gap': 5,
            },
            Events(
                name='blink', onsets=[5], durations=[164],
                sampling_rate=2000,
            ),
            id='gap_in_time_unit_absorbed_at_2000hz',
        ),
        pytest.param(
            # Two NaN blinks at 90 Hz with a 3-sample gap. Region 1: samples 9..26, gap: samples
            # 27..29, Region 2: samples 30..44. The gap of three sampling intervals divided by the
            # interval lands just below 3 in floating point and still covers the 3-sample run, so
            # both regions merge into 36 samples (100..500 ms).
            {
                'sampling_rate': 90,
                'pupil': pl.concat([
                    pl.repeat(500.0, 9, eager=True),
                    pl.repeat(None, 18, dtype=pl.Float64, eager=True),
                    pl.repeat(500.0, 3, eager=True),
                    pl.repeat(None, 15, dtype=pl.Float64, eager=True),
                    pl.repeat(500.0, 15, eager=True),
                ]),
                'minimum_gap': 3 * (1000 / 90),
            },
            Events(
                name='blink', onsets=[100], durations=[400],
                sampling_rate=90,
            ),
            id='gap_in_time_unit_absorbed_despite_float_rounding_at_90hz',
        ),
    ],
)
def test_blink_detects_events(kwargs, expected):
    """Test if blink correctly detects blink events."""
    events = blink(**kwargs)

    assert_frame_equal(events.frame, expected.frame)


def test_blink_registered_in_library():
    """Test that blink is registered in EventDetectionLibrary."""
    assert 'blink' in EventDetectionLibrary.methods


@pytest.mark.parametrize(
    'to_duration',
    [
        pytest.param(lambda ms: timedelta(milliseconds=ms), id='timedelta'),
        pytest.param(lambda ms: np.timedelta64(ms, 'ms'), id='timedelta64'),
        pytest.param(lambda ms: pl.duration(milliseconds=ms), id='polars_duration'),
    ],
)
class TestBlinkAcceptsDurationForms:
    def test_thresholds(self, to_duration):
        # An 80 ms pupil loss at 1000 Hz sits exactly on both thresholds, so a wrong unit would
        # drop it.
        pupil = np.concatenate([np.full(10, 500.0), np.full(80, np.nan), np.full(10, 500.0)])
        duration = to_duration(80)

        events = blink(
            pupil, minimum_duration=duration, maximum_duration=duration, sampling_rate=1000,
        )
        expected = blink(pupil, minimum_duration=80, maximum_duration=80, sampling_rate=1000)

        assert expected.frame.height == 1
        assert_frame_equal(events.frame, expected.frame)

    def test_minimum_gap(self, to_duration):
        # Two pupil losses at 500 Hz with a 2-sample gap of 4 ms, which sits exactly on the
        # threshold, so a smaller unit would keep them apart.
        pupil = np.concatenate([
            np.full(10, 500.0), np.full(80, np.nan), np.full(2, 500.0), np.full(80, np.nan),
            np.full(28, 500.0),
        ])

        events = blink(pupil, minimum_gap=to_duration(4), sampling_rate=500)
        expected = blink(pupil, minimum_gap=4, sampling_rate=500)

        assert expected.frame.height == 1
        assert_frame_equal(events.frame, expected.frame)
