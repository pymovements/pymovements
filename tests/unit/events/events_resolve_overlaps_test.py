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
"""Tests for resolving overlaps between detected event names."""
import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from pymovements import Events
from pymovements.events.detection import fill


def time_rows(events):
    """Return labels and time bounds in exact microseconds."""
    return events.frame.select('name', pl.col('onset', 'duration').cast(pl.Int64)).rows()


@pytest.mark.parametrize(
    ('low_onset', 'low_duration', 'expected'),
    [
        (4, 1, []),
        (1, 2, [('fixation', 1000, 2000)]),
        (1, 4, [('fixation', 1000, 2000)]),
        (4, 5, [('fixation', 7000, 2000)]),
        (0, 10, [('fixation', 0, 3000), ('fixation', 7000, 3000)]),
    ],
)
def test_resolve_overlaps(low_onset, low_duration, expected):
    events = Events(name=['fixation', 'blink'], onsets=[low_onset, 3], durations=[low_duration, 4])

    events.resolve_overlaps(['blink', 'fixation'])

    assert time_rows(events) == [*expected, ('blink', 3000, 4000)]


def test_discarded_fragments_do_not_mask_lower_names():
    events = Events(name=['blink', 'saccade', 'fixation'], onsets=[4, 2, 0], durations=[2, 6, 10])

    events.resolve_overlaps(['blink', 'saccade', 'fixation'], minimum_duration=3)

    assert time_rows(events) == [
        ('blink', 4000, 2000), ('fixation', 0, 4000), ('fixation', 6000, 4000),
    ]


def test_resolve_overlaps_respects_trials_and_equal_names():
    data = pl.DataFrame({
        'reader': ['one', 'two', 'one', 'one', 'one', 'one'],
        'trial': [None, None, 2, None, None, None],
        'onset': [0, 0, 0, 2, 3, 0],
        'duration': [6, 6, 6, 2, 2, 6],
        'name': ['fixation', 'fixation', 'fixation', 'blink', 'blink', 'other'],
    })
    events = Events(data=data, trial_columns=['reader', 'trial'])
    schema = events.frame.schema

    events.resolve_overlaps(['blink', 'fixation'])

    assert time_rows(events) == [
        ('fixation', 0, 2000), ('fixation', 5000, 1000), ('fixation', 0, 6000),
        ('fixation', 0, 6000), ('blink', 2000, 2000), ('blink', 3000, 2000),
        ('other', 0, 6000),
    ]
    assert events.frame.select('reader', 'trial').rows() == [
        ('one', None), ('one', None), ('two', None), ('one', 2), ('one', None),
        ('one', None), ('one', None),
    ]
    assert events.frame.schema == schema


def test_null_and_zero_durations_do_not_mask_events():
    events = Events(
        data=pl.DataFrame({
            'name': ['blink', 'blink', 'blink', 'fixation'],
            'onset': [None, 1, 2, 0],
            'duration': [3, None, 0, 5],
        }),
    )
    before = events.frame.clone()

    events.resolve_overlaps(['blink', 'fixation'])
    events.resolve_overlaps([])

    assert_frame_equal(events.frame, before)


def test_resolve_overlaps_preserves_declared_offset_conventions():
    events = Events(
        data=pl.DataFrame({
            'name': ['fixation', 'blink'],
            'onset': [0, 4],
            'duration': [10, 2],
            'offset': [9, 5],
            'end_time': pl.Series([10000, 6000], dtype=pl.Duration('us')),
        }),
        offsets_inclusive=True,
        sampling_rate=1000,
        metadata={'end_time': {'inclusive': False}},
    )
    metadata = events.metadata.copy()

    events.resolve_overlaps(['blink', 'fixation'])

    assert events.frame.select(pl.col('offset', 'end_time').cast(pl.Int64)).rows() == [
        (3000, 4000), (9000, 10000), (5000, 6000),
    ]
    assert events.metadata == metadata


@pytest.mark.parametrize('threshold', [2.007, pl.duration(microseconds=2007)])
def test_fragment_equal_to_minimum_duration_is_retained(threshold):
    events = Events(
        name=['fixation', 'blink'], onsets=[0, 2007], durations=[10000, 7000], time_unit='us',
    )

    events.resolve_overlaps(['blink', 'fixation'], minimum_duration=threshold)

    assert time_rows(events) == [('fixation', 0, 2007), ('blink', 2007, 7000)]


def test_resolve_overlaps_preserves_precision_of_declared_offsets():
    events = Events(
        data=pl.DataFrame({
            'name': ['fixation', 'blink'],
            'onset': [0.0, 4.5],
            'duration': [10.0, 2.0],
            'offset_ms': pl.Series([10, None], dtype=pl.Duration('ms')),
            'offset_ns': pl.Series([10000001, 6500001], dtype=pl.Duration('ns')),
        }),
        metadata={'offset_ms': {'inclusive': False}, 'offset_ns': {'inclusive': False}},
    )

    events.resolve_overlaps(['blink', 'fixation'])

    assert events.frame.schema['offset_ms'] == pl.Duration('us')
    assert events.frame.schema['offset_ns'] == pl.Duration('ns')
    assert events.frame.select(pl.col('offset_ms', 'offset_ns').cast(pl.Int64)).rows() == [
        (4500, 4500001), (10000, 10000001), (None, 6500001),
    ]


def test_resolve_overlaps_keeps_offsets_null_when_no_sample_fits():
    events = Events(
        data=pl.DataFrame({
            'name': ['fixation', 'blink'],
            'onset': [0.0, 0.5],
            'duration': [5.5, 1.0],
            'offset': [4.5, None],
        }),
        offsets_inclusive=True,
        sampling_rate=1000,
    )

    events.resolve_overlaps(['blink', 'fixation'])

    assert events.frame.get_column('offset').cast(pl.Int64).to_list() == [None, 4500, None]


def test_resolve_overlaps_with_event_properties_fails_atomically():
    events = Events(name=['blink', 'fixation'], onsets=[3, 0], durations=[3, 10])
    events.add_event_properties(pl.DataFrame({'name': ['fixation'], 'amplitude': [3.2]}), 'name')
    before = events.frame.clone()

    with pytest.raises(ValueError, match='Remove event properties.*amplitude'):
        events.resolve_overlaps(['blink', 'fixation'])

    assert_frame_equal(events.frame, before)


@pytest.mark.parametrize('priority', ['blink', None, ['blink', 3]])
def test_invalid_priority_type(priority):
    events = Events()

    with pytest.raises(TypeError, match='sequence of event names'):
        events.resolve_overlaps(priority)


def test_duplicate_priority():
    events = Events()

    with pytest.raises(ValueError, match='duplicate event names'):
        events.resolve_overlaps(['blink', 'blink'])


def test_negative_minimum_duration():
    events = Events()

    with pytest.raises(ValueError, match='finite and non-negative'):
        events.resolve_overlaps(['blink'], minimum_duration=-1)


def test_resolve_then_fill_partitions_regular_samples():
    events = Events(name=['blink', 'fixation'], onsets=[3, 0], durations=[2, 9])

    events.resolve_overlaps(['blink', 'fixation'])
    gaps = fill(events, np.arange(12), sampling_rate=1000)

    assert time_rows(events) == [
        ('blink', 3000, 2000), ('fixation', 0, 3000), ('fixation', 5000, 4000),
    ]
    assert time_rows(gaps) == [('unclassified', 9000, 3000)]
