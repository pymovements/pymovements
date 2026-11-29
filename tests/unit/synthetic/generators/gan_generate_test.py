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
"""Test the samples of the GAN sample generator.

The tests need TensorFlow and are skipped without it. The networks load checkpoints written by the
fixtures in ``conftest.py``.
"""
import json
import math

import numpy as np
import polars as pl
import pytest
import yaml

import pymovements as pm
from pymovements import __version__
from pymovements.synthetic import GANSampleGenerator

# The generator redefines the required sampling_rate field of its base class with a default,
# which pylint does not see, so it asks for the argument in every constructor call.
# pylint: disable=no-value-for-parameter

pytestmark = pytest.mark.filterwarnings(
    'ignore:Synthetic gaze generation is experimental:pymovements.ExperimentalWarning',
)


def test_fixation_holds_its_location_with_a_still_network(
        make_fixations, positions_of, still_weights,
):
    """A network that outputs zero velocity leaves every sample on the location."""
    gaze = GANSampleGenerator(weights=still_weights).generate(
        events=make_fixations([250], [[3.0, -2.0]]), seed=1,
    )

    assert gaze.samples.columns == ['time', 'position']
    assert gaze.samples['time'].dt.total_milliseconds().to_list() == list(range(250))
    np.testing.assert_array_equal(positions_of(gaze), np.tile([3.0, -2.0], (250, 1)))


@pytest.mark.parametrize(
    ('duration', 'n_samples'),
    [
        pytest.param(1, 1, id='one_sample'),
        pytest.param(100, 100, id='one_window'),
        pytest.param(101, 101, id='one_sample_into_a_second_window'),
        pytest.param(250, 250, id='three_windows'),
    ],
)
def test_fixation_has_a_sample_per_millisecond(make_fixations, weights, duration, n_samples):
    gaze = GANSampleGenerator(weights=weights).generate(
        events=make_fixations([duration], [[0.0, 0.0]]), seed=1,
    )

    assert gaze.samples.height == n_samples
    assert gaze.experiment.sampling_rate == 1000.0


@pytest.mark.parametrize(
    ('shorter', 'longer'),
    [
        pytest.param(100, 101, id='across_a_window_boundary'),
        pytest.param(250, 300, id='within_the_last_window'),
    ],
)
def test_longer_fixation_continues_a_shorter_one(
        make_fixations, positions_of, weights, shorter, longer,
):
    """Windows are concatenated and cut to the duration, so the first samples agree.

    Only up to rounding, since TensorFlow computes a batch of one window and of two differently.
    """
    generator = GANSampleGenerator(weights=weights)

    short = positions_of(generator.generate(events=make_fixations([shorter], [[1.0, 1.0]]), seed=3))
    long = positions_of(generator.generate(events=make_fixations([longer], [[1.0, 1.0]]), seed=3))

    np.testing.assert_allclose(long[:shorter], short, rtol=0, atol=1e-6)


def test_fixation_moves_with_a_random_network(make_fixations, positions_of, weights):
    gaze = GANSampleGenerator(weights=weights).generate(
        events=make_fixations([250], [[0.0, 0.0]]), seed=1,
    )
    positions = positions_of(gaze)

    assert np.all(np.isfinite(positions))
    assert np.unique(positions, axis=0).shape[0] > 1


def test_trials_are_generated_one_by_one(positions_of, still_weights):
    events = pm.Events(
        pl.DataFrame({
            'trial': [1, 2],
            'name': ['fixation', 'fixation'],
            'onset': [0, 0],
            'duration': [100, 50],
            'location': [[1.0, 2.0], [-1.0, 0.0]],
        }),
        trial_columns='trial',
        time_unit='ms',
    )

    gaze = GANSampleGenerator(weights=still_weights).generate(events=events, seed=1)

    assert gaze.samples.columns == ['trial', 'time', 'position']
    assert gaze.samples.group_by('trial', maintain_order=True).len()['len'].to_list() == [100, 50]
    np.testing.assert_array_equal(
        positions_of(gaze)[[0, 99, 100, 149]],
        [[1.0, 2.0], [1.0, 2.0], [-1.0, 0.0], [-1.0, 0.0]],
    )


@pytest.mark.parametrize(
    ('target', 'direction', 'end'),
    [
        pytest.param((2.5, 0.0), (1.0, 0.0), (2.5, 0.0), id='along_its_own_direction'),
        pytest.param((0.0, 2.5), (0.0, 1.0), (0.0, 2.5), id='turned_by_a_positive_angle'),
        pytest.param((0.0, -2.5), (0.0, -1.0), (0.0, -2.5), id='turned_by_a_negative_angle'),
        pytest.param((-2.5, 0.0), (-1.0, 0.0), (-2.5, 0.0), id='turned_around'),
        pytest.param((0.0, 5.0), (0.0, 1.0), (0.0, 2.5), id='too_far_ends_as_near_as_it_can'),
        pytest.param((0.0, 0.0), (1.0, 0.0), (2.5, 0.0), id='no_direction_is_not_turned'),
    ],
)
def test_saccade_is_turned_towards_the_next_location(
        make_located_events, positions_of, steady_weights, target, direction, end,
):
    """Every 20 ms saccade covers 2.5 deg, 0.125 deg per sample, and the fixations stand still.

    The saccade is turned by the angle between its end and the next location, with the sign that
    ends nearer, and the next fixation starts where the saccade ended.
    """
    events = make_located_events(
        ('fixation', 0, 100, [0.0, 0.0]),
        ('fixation', 120, 100, list(target)),
    )

    positions = positions_of(
        GANSampleGenerator(
            weights=steady_weights,
        ).generate(
            events=events,
            seed=1,
        ),
    )

    assert positions.shape == (220, 2)
    np.testing.assert_array_equal(positions[:100], np.zeros((100, 2)))
    np.testing.assert_allclose(
        positions[100:120], np.outer(np.arange(1, 21) * 0.125, direction), atol=1e-12,
    )
    np.testing.assert_allclose(positions[120:], np.tile(end, (100, 1)), atol=1e-12)


def test_saccade_spans_the_time_between_two_fixations(
        make_located_events, positions_of, steady_weights,
):
    """A 45 ms saccade concatenates two windows and ends 45 samples of 0.125 deg later."""
    events = make_located_events(
        ('fixation', 0, 50, [0.0, 0.0]),
        ('fixation', 95, 50, [5.625, 0.0]),
    )

    positions = positions_of(
        GANSampleGenerator(
            weights=steady_weights,
        ).generate(
            events=events,
            seed=1,
        ),
    )

    assert positions.shape == (145, 2)
    np.testing.assert_allclose(positions[94], [5.625, 0.0], atol=1e-12)
    np.testing.assert_allclose(positions[95:], np.tile([5.625, 0.0], (50, 1)), atol=1e-12)


def test_saccade_events_give_the_samples_of_a_gap(make_located_events, weights):
    """A saccade between two fixations is generated like the gap it fills."""
    fixations = make_located_events(
        ('fixation', 0, 150, [0.0, 0.0]),
        ('fixation', 180, 150, [3.0, 1.0]),
        ('fixation', 400, 120, [-2.0, 4.0]),
    )
    generator = GANSampleGenerator(weights=weights)

    from_gaps = generator.generate(events=fixations, seed=2)
    from_saccades = generator.generate(events=pm.synthetic.bridge_gaps(fixations), seed=2)

    assert from_gaps.samples.height == 520
    assert from_saccades.samples.equals(from_gaps.samples)
    assert from_saccades.events.frame['name'].to_list() == [
        'fixation', 'saccade',
    ] * 2 + ['fixation']


def test_fixation_of_zero_duration_gets_no_samples(
        make_located_events, positions_of, steady_weights,
):
    """The saccade aims past the fixation of zero duration, which stays in the attached events."""
    events = make_located_events(
        ('fixation', 0, 100, [0.0, 0.0]),
        ('fixation', 110, 0, [9.0, 9.0]),
        ('fixation', 120, 100, [2.5, 0.0]),
    )

    gaze = GANSampleGenerator(weights=steady_weights).generate(events=events, seed=1)
    positions = positions_of(gaze)

    assert positions.shape == (220, 2)
    np.testing.assert_allclose(
        positions[100:120], np.outer(np.arange(1, 21) * 0.125, [1.0, 0.0]), atol=1e-12,
    )
    np.testing.assert_allclose(positions[120:], np.tile([2.5, 0.0], (100, 1)), atol=1e-12)
    assert gaze.events.frame.height == 3


@pytest.mark.parametrize(
    ('amplitude_tolerance', 'same_as_one_attempt'),
    [
        pytest.param(1000.0, True, id='first_candidate_within_the_tolerance_ends_the_search'),
        pytest.param(1e-9, False, id='no_candidate_within_the_tolerance_tries_again'),
    ],
)
def test_search_stops_at_a_candidate_within_the_tolerance(
        make_located_events, weights, amplitude_tolerance, same_as_one_attempt,
):
    events = make_located_events(
        ('fixation', 0, 100, [0.0, 0.0]),
        ('fixation', 130, 100, [3.0, 1.0]),
    )

    one, ten = (
        GANSampleGenerator(
            weights=weights, saccade_candidates=20,
            amplitude_tolerance=amplitude_tolerance, max_attempts=max_attempts,
        ).generate(events=events, seed=3)
        for max_attempts in (1, 10)
    )

    assert one.samples.equals(ten.samples) is same_as_one_attempt


def test_same_seed_gives_the_same_samples(make_fixations, weights):
    generator = GANSampleGenerator(weights=weights)
    events = make_fixations([250], [[0.0, 0.0]])

    first = generator.generate(events=events, seed=5)
    second = generator.generate(events=events, seed=5)
    other = generator.generate(events=events, seed=6)

    assert first.samples.equals(second.samples)
    assert not first.samples.equals(other.samples)


def test_provenance_records_the_weights_as_plain_values(make_fixations, weights, tmp_path):
    gaze = GANSampleGenerator(weights=weights).generate(
        events=make_fixations([100], [[0.0, 0.0]]), seed=1,
    )

    assert gaze.metadata['synthetic'] == {
        'generator': 'gan',
        'level': 'samples',
        'hyperparameters': {
            'sampling_rate': 1000.0, 'weights': str(weights),
            'saccade_candidates': 1000, 'amplitude_tolerance': 0.1, 'max_attempts': 10,
        },
        'run': {'n_events': 1},
        'seed': 1,
        'pymovements_version': __version__,
    }
    assert json.loads(json.dumps(gaze.metadata)) == gaze.metadata

    gaze.save(tmp_path, verbose=0)

    with open(tmp_path / 'metadata.yaml', encoding='utf-8') as file:
        assert yaml.safe_load(file) == gaze.metadata


def test_run_is_replayed_from_its_record(make_located_events, weights):
    events = make_located_events(
        ('fixation', 0, 100, [0.0, 0.0]),
        ('fixation', 130, 100, [3.0, 1.0]),
    )
    gaze = GANSampleGenerator(weights=weights).generate(events=events, seed=7)
    record = gaze.metadata['synthetic']

    replayed = pm.synthetic.generate_samples(
        record['generator'], events=events, seed=record['seed'], **record['hyperparameters'],
    )

    assert replayed.samples.equals(gaze.samples)


def test_generate_samples_equals_the_constructor(make_fixations, weights):
    events = make_fixations([150], [[2.0, 1.0]])

    by_name = pm.synthetic.generate_samples('gan', events=events, weights=weights, seed=4)
    direct = GANSampleGenerator(weights=weights).generate(events=events, seed=4)

    assert by_name.samples.equals(direct.samples)


@pytest.mark.parametrize(
    ('events', 'exception', 'msg_substrings'),
    [
        pytest.param(
            'fixations', TypeError, ("generator 'gan'", 'Events', 'str'),
            id='events_of_another_type_raise_type_error',
        ),
        pytest.param(
            pm.Events(
                pl.DataFrame({
                    'name': ['fixation', 'blink'], 'onset': [0, 100], 'duration': [100, 50],
                    'location': [[0.0, 0.0], None],
                }),
                time_unit='ms',
            ),
            ValueError, ("generator 'gan'", "['blink']", "['fixation', 'saccade']"),
            id='blink_raises_value_error',
        ),
    ],
)
def test_events_are_checked_before_the_networks_load(tmp_path, events, exception, msg_substrings):
    """The weights directory is empty, so loading the networks first would raise another error."""
    generator = GANSampleGenerator(weights=tmp_path)

    with pytest.raises(exception) as excinfo:
        generator.generate(events=events, seed=1)

    msg, = excinfo.value.args
    assert msg.startswith("generator 'gan': ")
    for msg_substring in msg_substrings:
        assert msg_substring in msg


@pytest.mark.parametrize(
    ('rows', 'msg_substrings'),
    [
        pytest.param(
            (('saccade', 0, 30, None), ('fixation', 30, 100, [0.0, 0.0])),
            ("generator 'gan'", 'starts at 0.0 ms with a saccade', 'start from'),
            id='leading_saccade_raises_value_error',
        ),
        pytest.param(
            (('fixation', 0, 100, [0.0, 0.0]), ('saccade', 100, 30, None)),
            ("generator 'gan'", 'ends at 130.0 ms with a saccade', 'aim at'),
            id='trailing_saccade_raises_value_error',
        ),
        pytest.param(
            (('saccade', 0, 30, None),),
            ("generator 'gan'", 'starts at 0.0 ms with a saccade'),
            id='saccade_without_fixations_raises_value_error',
        ),
        pytest.param(
            (('fixation', 0, 100, [0.0, 0.0]), ('fixation', 100, 100, [5.0, 0.0])),
            ("generator 'gan'", 'ending at 100.0 ms', 'at 100.0 ms', 'saccade'),
            id='adjacent_fixations_raise_value_error',
        ),
        pytest.param(
            (('fixation', 0, 100.2, [0.0, 0.0]), ('fixation', 100.6, 100, [5.0, 0.0])),
            ("generator 'gan'", 'ending at 100.2 ms', 'at 100.6 ms', 'saccade'),
            id='fixations_without_a_sample_between_them_raise_value_error',
        ),
        pytest.param(
            (
                ('fixation', 0, 100, [0.0, 0.0]),
                ('fixation', 120.2, 0.5, [1.0, 0.0]),
                ('fixation', 140, 100, [2.0, 0.0]),
            ),
            ("generator 'gan'", 'no sample falls inside the fixation at 120.2 ms'),
            id='fixation_without_a_sample_raises_value_error',
        ),
        pytest.param(
            (('fixation', 0, 100, [0.0]),),
            ("generator 'gan'", 'two components', '[0.0]'),
            id='location_of_one_component_raises_value_error',
        ),
        pytest.param(
            (('fixation', 0, 100, [0.0, math.nan]),),
            ("generator 'gan'", 'finite', 'nan'),
            id='nan_location_raises_value_error',
        ),
        pytest.param(
            (('fixation', 0, -10, [0.0, 0.0]),),
            ("generator 'gan'", 'negative duration', '-10.0 ms'),
            id='negative_duration_raises_value_error',
        ),
        pytest.param(
            (('fixation', 0, 0, [0.0, 0.0]),),
            ("generator 'gan'", 'duration of zero'),
            id='only_zero_durations_raise_value_error',
        ),
        pytest.param(
            (('fixation', 0, 100, [0.0, 0.0]), ('fixation', 50, 100, [1.0, 0.0])),
            ("generator 'gan'", 'overlap', 'at 50.0 ms', 'ends at 100.0 ms'),
            id='overlapping_fixations_raise_value_error',
        ),
    ],
)
def test_gan_sample_generator_raises_error_on_generate(
        make_located_events, still_weights, rows, msg_substrings,
):
    generator = GANSampleGenerator(weights=still_weights)

    with pytest.raises(ValueError) as excinfo:
        generator.generate(events=make_located_events(*rows), seed=1)

    msg, = excinfo.value.args
    assert msg.startswith("generator 'gan': ")
    for msg_substring in msg_substrings:
        assert msg_substring in msg


@pytest.mark.parametrize(
    ('events', 'exception', 'msg_substrings'),
    [
        pytest.param(
            pm.Events(
                pl.DataFrame({'name': ['fixation'], 'onset': [0], 'duration': [100]}),
                time_unit='ms',
            ),
            ValueError, ("generator 'gan'", "'location'", 'location event property'),
            id='missing_location_raises_value_error',
        ),
        pytest.param(
            pm.Events(
                pl.DataFrame(
                    {
                        'name': ['fixation'], 'onset': [0], 'duration': [None],
                        'location': [[0.0, 0.0]],
                    },
                    schema_overrides={'duration': pl.Int64},
                ),
                time_unit='ms',
            ),
            ValueError, ("generator 'gan'", 'no known duration', 'at 0.0 ms'),
            id='null_duration_raises_value_error',
        ),
        pytest.param(
            pm.Events(
                pl.DataFrame(
                    schema={
                        'name': pl.String, 'onset': pl.Int64, 'duration': pl.Int64,
                        'location': pl.List(pl.Float64),
                    },
                ),
                time_unit='ms',
            ),
            ValueError, ("generator 'gan'", 'events are empty'),
            id='empty_events_raise_value_error',
        ),
        pytest.param(
            pm.Events(
                pl.DataFrame({
                    'trial': [1, 2], 'name': ['fixation', 'fixation'], 'onset': [0, 0],
                    'duration': [100, 0], 'location': [[0.0, 0.0], [1.0, 0.0]],
                }),
                trial_columns='trial', time_unit='ms',
            ),
            ValueError, ("{'trial': 2}", 'duration of zero', 'drop the trial'),
            id='trial_of_only_events_of_zero_duration_raises_value_error',
        ),
        pytest.param(
            pm.Events(
                pl.DataFrame({
                    'trial': [1, 2, 2], 'name': ['fixation', 'saccade', 'fixation'],
                    'onset': [0, 0, 30], 'duration': [100, 30, 100],
                    'location': [[0.0, 0.0], None, [1.0, 0.0]],
                }),
                trial_columns='trial', time_unit='ms',
            ),
            ValueError, ("the trial {'trial': 2} starts at 0.0 ms with a saccade",),
            id='trial_starting_with_a_saccade_is_named_by_its_columns',
        ),
        pytest.param(
            pm.Events(
                pl.DataFrame({
                    'name': ['fixation', 'fixation'], 'onset': [None, 300],
                    'duration': [100, 100], 'location': [[0.0, 0.0], [1.0, 0.0]],
                }),
                time_unit='ms',
            ),
            ValueError, ("generator 'gan'", 'fixation', 'no known onset', 'drop it'),
            id='null_onset_raises_value_error',
        ),
        pytest.param(
            pm.Events(
                pl.DataFrame({
                    'pixel': [1], 'name': ['fixation'], 'onset': [0], 'duration': [100],
                    'location': [[0.0, 0.0]],
                }),
                trial_columns='pixel', time_unit='ms',
            ),
            ValueError, ("['pixel']", 'Gaze', 'rename'),
            id='trial_column_named_like_a_gaze_column_raises_value_error',
        ),
        pytest.param(
            pm.Events(
                pl.DataFrame({
                    'time': [1], 'name': ['fixation'], 'onset': [0], 'duration': [100],
                    'location': [[0.0, 0.0]],
                }),
                trial_columns='time', time_unit='ms',
            ),
            ValueError, ("['time']", 'generated columns', 'rename'),
            id='trial_column_named_like_a_generated_column_raises_value_error',
        ),
    ],
)
def test_unusable_events_raise_error_on_generate(still_weights, events, exception, msg_substrings):
    generator = GANSampleGenerator(weights=still_weights)

    with pytest.raises(exception) as excinfo:
        generator.generate(events=events, seed=1)

    msg, = excinfo.value.args
    assert msg.startswith("generator 'gan': ")
    for msg_substring in msg_substrings:
        assert msg_substring in msg


def test_saccade_with_more_windows_than_candidates_raises_error(
        make_located_events, steady_weights,
):
    events = make_located_events(
        ('fixation', 0, 50, [0.0, 0.0]),
        ('fixation', 95, 50, [5.625, 0.0]),
    )

    with pytest.raises(ValueError) as excinfo:
        GANSampleGenerator(weights=steady_weights, saccade_candidates=1).generate(
            events=events, seed=1,
        )

    msg, = excinfo.value.args
    assert msg.startswith("generator 'gan': ")
    for msg_substring in ('45 samples', '2 windows', 'saccade_candidates is 1'):
        assert msg_substring in msg
