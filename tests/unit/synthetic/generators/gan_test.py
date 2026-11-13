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
"""Test the GAN sample generator.

Tests that run the networks need TensorFlow and are skipped without it. The checkpoints they load
are written by a fixture with the variable names and shapes of the published SP-EyeGAN weights, so
only the test marked ``network`` downloads the real ones.
"""
import inspect
import json
import math
import pathlib
import subprocess
import sys

import numpy as np
import polars as pl
import pytest
import yaml

import pymovements as pm
from pymovements import __version__
from pymovements.synthetic import GANSampleGenerator
from pymovements.synthetic import SampleGeneratorRegistry

# The generator redefines the required sampling_rate field of its base class with a default,
# which pylint does not see, so it asks for the argument in every constructor call.
# pylint: disable=no-value-for-parameter

pytestmark = pytest.mark.filterwarnings(
    'ignore:Synthetic gaze generation is experimental:pymovements.ExperimentalWarning',
)

#: The layers with weights of a generator network, in order, with the shapes of their variables,
#: for a window of 100 samples (fixations) or 30 samples (saccades).
NETWORK_VARIABLES = {
    window: [
        {'kernel': (32, window * 16)},
        {leaf: (window * 16,) for leaf in ('gamma', 'beta', 'moving_mean', 'moving_variance')},
        {'kernel': (8, 8, 16)},
        {leaf: (8,) for leaf in ('gamma', 'beta', 'moving_mean', 'moving_variance')},
        {'kernel': (4, 4, 8)},
        {leaf: (4,) for leaf in ('gamma', 'beta', 'moving_mean', 'moving_variance')},
        {'kernel': (2, 2, 4)},
    ]
    for window in (100, 30)
}

#: The checkpoints of the published weights, with the window of their network.
CHECKPOINTS = {'fixation_model_text': 100, 'saccade_model_text': 30}


def _variable_key(layer, leaf):
    return f'layer_with_weights-{layer}/{leaf}/.ATTRIBUTES/VARIABLE_VALUE'


def _variables(window, rng):
    """Return random checkpoint values, or with no rng neutral ones that make the output zero."""
    values = {}
    for layer, leaves in enumerate(NETWORK_VARIABLES[window]):
        for leaf, shape in leaves.items():
            if rng is None:
                value = np.ones(shape) if leaf in {'gamma', 'moving_variance'} else np.zeros(shape)
            elif leaf == 'moving_variance':
                value = rng.uniform(0.5, 1.5, shape)
            else:
                value = rng.normal(0.0, 0.1, shape)
            values[_variable_key(layer, leaf)] = value.astype(np.float32)
    return values


def _write_checkpoints(tensorflow, dirpath, values_per_checkpoint):
    """Write checkpoints in the format of the published weights, one per name."""
    dirpath.mkdir(parents=True, exist_ok=True)
    for name, values in values_per_checkpoint.items():
        tensorflow.raw_ops.SaveV2(
            prefix=str(dirpath / name),
            tensor_names=list(values),
            shape_and_slices=[''] * len(values),
            tensors=[tensorflow.constant(value) for value in values.values()],
        )
    return dirpath


def _without_a_moving_mean(values):
    return {key: value for key, value in values.items() if key != _variable_key(1, 'moving_mean')}


def _with_a_transposed_kernel(values):
    return {**values, _variable_key(0, 'kernel'): values[_variable_key(0, 'kernel')].T.copy()}


def _fixations(durations, locations):
    """Return fixations that follow each other without a gap."""
    return pm.Events(
        pl.DataFrame({
            'name': ['fixation'] * len(durations),
            'onset': np.concatenate([[0], np.cumsum(durations)[:-1]]).astype(int),
            'duration': durations,
            'location': locations,
        }),
        time_unit='ms',
    )


def _steady_saccade_variables():
    """Return checkpoint values whose saccade network outputs 0.125 deg per sample along x.

    The last batch normalisation outputs 1 everywhere, and the first tap of the last kernel, the
    one that reaches every sample, weighs each of the four channels by 1/32.
    """
    values = _variables(30, None)
    values[_variable_key(5, 'gamma')] = np.zeros(4, dtype=np.float32)
    values[_variable_key(5, 'beta')] = np.ones(4, dtype=np.float32)
    kernel = np.zeros((2, 2, 4), dtype=np.float32)
    kernel[0, 0, :] = 1 / 32
    values[_variable_key(6, 'kernel')] = kernel
    return values


def _events(*rows):
    """Return events from rows of name, onset and duration in ms, and location."""
    names, onsets, durations, locations = zip(*rows)
    return pm.Events(
        pl.DataFrame({
            'name': names,
            'onset': [float(onset) for onset in onsets],
            'duration': [float(duration) for duration in durations],
            'location': locations,
        }),
        time_unit='ms',
    )


def _positions(gaze):
    return np.array(gaze.samples['position'].to_list(), dtype=float)


@pytest.fixture(name='tensorflow', scope='session')
def fixture_tensorflow():
    return pytest.importorskip('tensorflow')


@pytest.fixture(name='checkpoint_values', scope='function')
def fixture_checkpoint_values():
    rng = np.random.default_rng(7)
    return {name: _variables(window, rng) for name, window in CHECKPOINTS.items()}


@pytest.fixture(name='weights', scope='function')
def fixture_weights(tensorflow, checkpoint_values, tmp_path):
    """Return a directory with random checkpoints."""
    return _write_checkpoints(tensorflow, tmp_path / 'random', checkpoint_values)


@pytest.fixture(name='still_weights', scope='function')
def fixture_still_weights(tensorflow, tmp_path):
    """Return a directory with checkpoints whose networks output zero velocity."""
    values = {name: _variables(window, None) for name, window in CHECKPOINTS.items()}
    return _write_checkpoints(tensorflow, tmp_path / 'still', values)


@pytest.fixture(name='steady_weights', scope='function')
def fixture_steady_weights(tensorflow, tmp_path):
    """Return a directory with still fixations and saccades of 0.125 deg per sample along x."""
    values = {
        'fixation_model_text': _variables(100, None),
        'saccade_model_text': _steady_saccade_variables(),
    }
    return _write_checkpoints(tensorflow, tmp_path / 'steady', values)


@pytest.fixture(name='home', scope='function')
def fixture_home(monkeypatch, tmp_path):
    """Point the user's home, and so the cache of downloaded weights, to a temporary directory."""
    home = tmp_path / 'home'
    for variable in ('HOME', 'USERPROFILE'):
        monkeypatch.setenv(variable, str(home))
    return home


def test_import_pymovements_does_not_import_tensorflow():
    code = (
        'import sys\n'
        'import pymovements as pm\n'
        'pm.synthetic.GANSampleGenerator()\n'
        "print('tensorflow' in sys.modules)\n"
    )
    result = subprocess.run(
        [sys.executable, '-c', code], capture_output=True, text=True, check=True,
    )

    assert result.stdout.strip() == 'False'


def test_generate_without_tensorflow_names_the_extra(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, 'tensorflow', None)
    generator = GANSampleGenerator(weights=tmp_path)

    with pytest.raises(ImportError) as excinfo:
        generator.generate(events=_fixations([100], [[0.0, 0.0]]), seed=1)

    msg, = excinfo.value.args
    for msg_substring in (
            "generator 'gan'", "pip install 'pymovements[tensorflow]'", 'tensorflow-cpu',
    ):
        assert msg_substring in msg


@pytest.mark.parametrize(
    ('hyperparameters', 'expected'),
    [
        pytest.param({}, {}, id='defaults'),
        pytest.param(
            {'sampling_rate': 1000, 'weights': 'checkpoints'},
            {'weights': 'checkpoints'},
            id='int_sampling_rate_and_str_weights',
        ),
        pytest.param(
            {'weights': pathlib.Path('checkpoints')},
            {'weights': 'checkpoints'},
            id='path_weights_are_kept_as_str',
        ),
        pytest.param(
            {'saccade_candidates': np.int64(50), 'amplitude_tolerance': 1, 'max_attempts': 3},
            {'saccade_candidates': 50, 'amplitude_tolerance': 1.0, 'max_attempts': 3},
            id='numpy_and_int_search_hyperparameters',
        ),
    ],
)
def test_gan_sample_generator_returns(hyperparameters, expected):
    generator = GANSampleGenerator(**hyperparameters)

    defaults = {
        'sampling_rate': 1000.0, 'weights': None,
        'saccade_candidates': 1000, 'amplitude_tolerance': 0.1, 'max_attempts': 10,
    }
    assert generator.to_dict() == {**defaults, **expected}
    assert not any(isinstance(value, np.generic) for value in generator.to_dict().values())
    assert type(generator)(**generator.to_dict()) == generator


@pytest.mark.parametrize(
    ('hyperparameters', 'exception', 'msg_substrings'),
    [
        pytest.param(
            {'sampling_rate': 500.0}, ValueError, ('sampling_rate', '1000', '500'),
            id='other_sampling_rate_raises_value_error',
        ),
        pytest.param(
            {'sampling_rate': math.nan}, ValueError, ('sampling_rate', '1000', 'nan'),
            id='nan_sampling_rate_raises_value_error',
        ),
        pytest.param(
            {'weights': 5}, TypeError, ('weights', 'path', 'int'),
            id='int_weights_raise_type_error',
        ),
        pytest.param(
            {'saccade_candidates': 0}, ValueError, ('saccade_candidates', 'at least 1', '0'),
            id='no_saccade_candidates_raise_value_error',
        ),
        pytest.param(
            {'saccade_candidates': 10.0}, TypeError, ('saccade_candidates', 'integer', 'float'),
            id='float_saccade_candidates_raise_type_error',
        ),
        pytest.param(
            {'max_attempts': True}, TypeError, ('max_attempts', 'integer', 'bool'),
            id='bool_max_attempts_raise_type_error',
        ),
        pytest.param(
            {'max_attempts': -1}, ValueError, ('max_attempts', 'at least 1', '-1'),
            id='negative_max_attempts_raise_value_error',
        ),
        pytest.param(
            {'amplitude_tolerance': 0.0}, ValueError, ('amplitude_tolerance', 'greater than zero'),
            id='zero_amplitude_tolerance_raises_value_error',
        ),
        pytest.param(
            {'amplitude_tolerance': '0.1'}, TypeError, ('amplitude_tolerance', 'number', 'str'),
            id='string_amplitude_tolerance_raises_type_error',
        ),
        pytest.param(
            {'saccade_candiates': 5}, TypeError, ('GANSampleGenerator', "'saccade_candiates'"),
            id='misspelled_hyperparameter_raises_type_error',
        ),
    ],
)
def test_gan_sample_generator_raises_error(hyperparameters, exception, msg_substrings):
    with pytest.raises(exception) as excinfo:
        GANSampleGenerator(**hyperparameters)

    msg, = excinfo.value.args
    for msg_substring in msg_substrings:
        assert msg_substring in msg


def test_misspelled_run_parameter_raises_type_error(tmp_path):
    generator = GANSampleGenerator(weights=tmp_path)

    with pytest.raises(TypeError) as excinfo:
        generator.generate(evnets=_fixations([100], [[0.0, 0.0]]), seed=1)

    msg, = excinfo.value.args
    for msg_substring in ('GANSampleGenerator.generate()', "'evnets'", "'events'"):
        assert msg_substring in msg


def test_sampling_rate_is_keyword_only():
    parameter = inspect.signature(GANSampleGenerator).parameters['sampling_rate']

    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY


def test_gan_sample_generator_is_registered():
    assert 'gan' in SampleGeneratorRegistry.names()
    assert SampleGeneratorRegistry.get('gan') is GANSampleGenerator


def test_fixation_holds_its_location_with_a_still_network(still_weights):
    """A network that outputs zero velocity leaves every sample on the location."""
    gaze = GANSampleGenerator(weights=still_weights).generate(
        events=_fixations([250], [[3.0, -2.0]]), seed=1,
    )

    assert gaze.samples.columns == ['time', 'position']
    assert gaze.samples['time'].dt.total_milliseconds().to_list() == list(range(250))
    np.testing.assert_array_equal(_positions(gaze), np.tile([3.0, -2.0], (250, 1)))


@pytest.mark.parametrize(
    ('duration', 'n_samples'),
    [
        pytest.param(1, 1, id='one_sample'),
        pytest.param(100, 100, id='one_window'),
        pytest.param(101, 101, id='one_sample_into_a_second_window'),
        pytest.param(250, 250, id='three_windows'),
    ],
)
def test_fixation_has_a_sample_per_millisecond(weights, duration, n_samples):
    gaze = GANSampleGenerator(weights=weights).generate(
        events=_fixations([duration], [[0.0, 0.0]]), seed=1,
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
def test_longer_fixation_continues_a_shorter_one(weights, shorter, longer):
    """Windows are concatenated and cut to the duration, so the first samples agree.

    Only up to rounding, since TensorFlow computes a batch of one window and of two differently.
    """
    generator = GANSampleGenerator(weights=weights)

    short = _positions(generator.generate(events=_fixations([shorter], [[1.0, 1.0]]), seed=3))
    long = _positions(generator.generate(events=_fixations([longer], [[1.0, 1.0]]), seed=3))

    np.testing.assert_allclose(long[:shorter], short, rtol=0, atol=1e-6)


def test_fixation_moves_with_a_random_network(weights):
    gaze = GANSampleGenerator(weights=weights).generate(
        events=_fixations([250], [[0.0, 0.0]]), seed=1,
    )
    positions = _positions(gaze)

    assert np.all(np.isfinite(positions))
    assert np.unique(positions, axis=0).shape[0] > 1


def test_trials_are_generated_one_by_one(still_weights):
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
        _positions(gaze)[[0, 99, 100, 149]],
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
def test_saccade_is_turned_towards_the_next_location(steady_weights, target, direction, end):
    """Every 20 ms saccade covers 2.5 deg, 0.125 deg per sample, and the fixations stand still.

    The saccade is turned by the angle between its end and the next location, with the sign that
    ends nearer, and the next fixation starts where the saccade ended.
    """
    events = _events(
        ('fixation', 0, 100, [0.0, 0.0]),
        ('fixation', 120, 100, list(target)),
    )

    positions = _positions(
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


def test_saccade_spans_the_time_between_two_fixations(steady_weights):
    """A 45 ms saccade concatenates two windows and ends 45 samples of 0.125 deg later."""
    events = _events(
        ('fixation', 0, 50, [0.0, 0.0]),
        ('fixation', 95, 50, [5.625, 0.0]),
    )

    positions = _positions(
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


def test_saccade_events_give_the_samples_of_a_gap(weights):
    """A saccade between two fixations is generated like the gap it fills."""
    fixations = _events(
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


def test_fixation_of_zero_duration_gets_no_samples(steady_weights):
    """The saccade aims past the fixation of zero duration, which stays in the attached events."""
    events = _events(
        ('fixation', 0, 100, [0.0, 0.0]),
        ('fixation', 110, 0, [9.0, 9.0]),
        ('fixation', 120, 100, [2.5, 0.0]),
    )

    gaze = GANSampleGenerator(weights=steady_weights).generate(events=events, seed=1)
    positions = _positions(gaze)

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
        weights, amplitude_tolerance, same_as_one_attempt,
):
    events = _events(('fixation', 0, 100, [0.0, 0.0]), ('fixation', 130, 100, [3.0, 1.0]))

    one, ten = (
        GANSampleGenerator(
            weights=weights, saccade_candidates=20,
            amplitude_tolerance=amplitude_tolerance, max_attempts=max_attempts,
        ).generate(events=events, seed=3)
        for max_attempts in (1, 10)
    )

    assert one.samples.equals(ten.samples) is same_as_one_attempt


def test_same_seed_gives_the_same_samples(weights):
    generator = GANSampleGenerator(weights=weights)
    events = _fixations([250], [[0.0, 0.0]])

    first = generator.generate(events=events, seed=5)
    second = generator.generate(events=events, seed=5)
    other = generator.generate(events=events, seed=6)

    assert first.samples.equals(second.samples)
    assert not first.samples.equals(other.samples)


def test_networks_hold_the_checkpoint_values(weights, checkpoint_values):
    generator = GANSampleGenerator(weights=weights)
    generator.generate(events=_fixations([100], [[0.0, 0.0]]), seed=1)

    for network, checkpoint in (
            (generator.networks['fixation'], checkpoint_values['fixation_model_text']),
            (generator.networks['saccade'], checkpoint_values['saccade_model_text']),
    ):
        layers = [layer for layer in network.layers if layer.weights]
        assert len(layers) == 7
        for index, layer in enumerate(layers):
            for variable in layer.weights:
                leaf = variable.path.split('/')[-1]
                np.testing.assert_array_equal(
                    variable.numpy(), checkpoint[_variable_key(index, leaf)],
                )


def test_networks_do_not_change_the_hyperparameters(weights):
    generator = GANSampleGenerator(weights=weights)
    generator.generate(events=_fixations([100], [[0.0, 0.0]]), seed=1)

    assert type(generator)(**generator.to_dict()) == generator


def test_provenance_records_the_weights_as_plain_values(weights, tmp_path):
    gaze = GANSampleGenerator(weights=weights).generate(
        events=_fixations([100], [[0.0, 0.0]]), seed=1,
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


def test_run_is_replayed_from_its_record(weights):
    events = _events(('fixation', 0, 100, [0.0, 0.0]), ('fixation', 130, 100, [3.0, 1.0]))
    gaze = GANSampleGenerator(weights=weights).generate(events=events, seed=7)
    record = gaze.metadata['synthetic']

    replayed = pm.synthetic.generate_samples(
        record['generator'], events=events, seed=record['seed'], **record['hyperparameters'],
    )

    assert replayed.samples.equals(gaze.samples)


def test_generate_samples_equals_the_constructor(weights):
    events = _fixations([150], [[2.0, 1.0]])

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
            _events(('fixation', 0, 100, [0.0, 0.0]), ('blink', 100, 50, None)),
            ValueError, ("generator 'gan'", "['blink']", "['fixation', 'saccade']"),
            id='blink_raises_value_error',
        ),
        pytest.param(
            _events(('saccade', 0, 30, None), ('fixation', 30, 100, [0.0, 0.0])),
            ValueError, ("generator 'gan'", 'starts at 0.0 ms with a saccade', 'start from'),
            id='leading_saccade_raises_value_error',
        ),
        pytest.param(
            _events(('fixation', 0, 100, [0.0, 0.0]), ('saccade', 100, 30, None)),
            ValueError, ("generator 'gan'", 'ends at 130.0 ms with a saccade', 'aim at'),
            id='trailing_saccade_raises_value_error',
        ),
        pytest.param(
            _events(('saccade', 0, 30, None)),
            ValueError, ("generator 'gan'", 'starts at 0.0 ms with a saccade'),
            id='saccade_without_fixations_raises_value_error',
        ),
        pytest.param(
            _fixations([100, 100], [[0.0, 0.0], [5.0, 0.0]]),
            ValueError, ("generator 'gan'", 'ending at 100.0 ms', 'at 100.0 ms', 'saccade'),
            id='adjacent_fixations_raise_value_error',
        ),
        pytest.param(
            _events(('fixation', 0, 100.2, [0.0, 0.0]), ('fixation', 100.6, 100, [5.0, 0.0])),
            ValueError, ("generator 'gan'", 'ending at 100.2 ms', 'at 100.6 ms', 'saccade'),
            id='fixations_without_a_sample_between_them_raise_value_error',
        ),
        pytest.param(
            _events(
                ('fixation', 0, 100, [0.0, 0.0]),
                ('fixation', 120.2, 0.5, [1.0, 0.0]),
                ('fixation', 140, 100, [2.0, 0.0]),
            ),
            ValueError, ("generator 'gan'", 'no sample falls inside the fixation at 120.2 ms'),
            id='fixation_without_a_sample_raises_value_error',
        ),
        pytest.param(
            pm.Events(
                pl.DataFrame({'name': ['fixation'], 'onset': [0], 'duration': [100]}),
                time_unit='ms',
            ),
            ValueError, ("generator 'gan'", "'location'", 'location event property'),
            id='missing_location_raises_value_error',
        ),
        pytest.param(
            _fixations([100], [[0.0]]),
            ValueError, ("generator 'gan'", 'two components', '[0.0]'),
            id='location_of_one_component_raises_value_error',
        ),
        pytest.param(
            _fixations([100], [[0.0, math.nan]]),
            ValueError, ("generator 'gan'", 'finite', 'nan'),
            id='nan_location_raises_value_error',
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
            _fixations([-10], [[0.0, 0.0]]),
            ValueError, ("generator 'gan'", 'negative duration', '-10.0 ms'),
            id='negative_duration_raises_value_error',
        ),
        pytest.param(
            _fixations([0], [[0.0, 0.0]]),
            ValueError, ("generator 'gan'", 'duration of zero'),
            id='only_zero_durations_raise_value_error',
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
            _events(('fixation', 0, 100, [0.0, 0.0]), ('fixation', 50, 100, [1.0, 0.0])),
            ValueError, ("generator 'gan'", 'overlap', 'at 50.0 ms', 'ends at 100.0 ms'),
            id='overlapping_fixations_raise_value_error',
        ),
    ],
)
def test_gan_sample_generator_raises_error_on_generate(
        still_weights, events, exception, msg_substrings,
):
    generator = GANSampleGenerator(weights=still_weights)

    with pytest.raises(exception) as excinfo:
        generator.generate(events=events, seed=1)

    msg, = excinfo.value.args
    for msg_substring in msg_substrings:
        assert msg_substring in msg


def test_saccade_with_more_windows_than_candidates_raises_error(steady_weights):
    events = _events(('fixation', 0, 50, [0.0, 0.0]), ('fixation', 95, 50, [5.625, 0.0]))

    with pytest.raises(ValueError) as excinfo:
        GANSampleGenerator(weights=steady_weights, saccade_candidates=1).generate(
            events=events, seed=1,
        )

    msg, = excinfo.value.args
    for msg_substring in ("generator 'gan'", '45 samples', '2 windows', 'saccade_candidates is 1'):
        assert msg_substring in msg


def test_missing_checkpoint_file_raises_error(tensorflow, checkpoint_values, tmp_path):
    weights = _write_checkpoints(
        tensorflow, tmp_path / 'partial',
        {'fixation_model_text': checkpoint_values['fixation_model_text']},
    )

    with pytest.raises(FileNotFoundError) as excinfo:
        GANSampleGenerator(weights=weights).generate(events=_fixations([100], [[0.0, 0.0]]), seed=1)

    msg, = excinfo.value.args
    for msg_substring in (
            "generator 'gan'", 'saccade_model_text.index', str(weights), 'weights=None',
    ):
        assert msg_substring in msg


@pytest.mark.parametrize(
    ('change', 'msg_substrings'),
    [
        pytest.param(
            _without_a_moving_mean,
            ('fixation_model_text', _variable_key(1, 'moving_mean'), 'missing'),
            id='missing_variable',
        ),
        pytest.param(
            _with_a_transposed_kernel,
            ('fixation_model_text', _variable_key(0, 'kernel'), '(32, 1600)', '(1600, 32)'),
            id='wrong_shape',
        ),
    ],
)
def test_unfitting_checkpoint_raises_error(
        tensorflow, checkpoint_values, tmp_path, change, msg_substrings,
):
    weights = _write_checkpoints(
        tensorflow, tmp_path / 'unfitting',
        {
            'fixation_model_text': change(checkpoint_values['fixation_model_text']),
            'saccade_model_text': checkpoint_values['saccade_model_text'],
        },
    )

    with pytest.raises(ValueError) as excinfo:
        GANSampleGenerator(weights=weights).generate(events=_fixations([100], [[0.0, 0.0]]), seed=1)

    msg, = excinfo.value.args
    for msg_substring in ("generator 'gan'", *msg_substrings):
        assert msg_substring in msg


@pytest.mark.usefixtures('tensorflow', 'home')
def test_failed_checksum_of_a_download_raises_error(monkeypatch):
    def download_junk(url, destination, verbose=True):  # pylint: disable=unused-argument
        destination.write_bytes(b'not a checkpoint')

    monkeypatch.setattr('pymovements.dataset.websource._download_url', download_junk)

    with pytest.raises(RuntimeError) as excinfo:
        GANSampleGenerator().generate(events=_fixations([100], [[0.0, 0.0]]), seed=1)

    msg, = excinfo.value.args
    assert 'fixation_model_text' in msg


@pytest.mark.network
@pytest.mark.usefixtures('tensorflow')
def test_published_weights_are_downloaded_once_and_move_like_a_fixation(home, monkeypatch):
    """The trained network gives a median speed of a few deg/s, the untrained one about 100."""
    events = _fixations([20_000], [[0.0, 0.0]])
    gaze = GANSampleGenerator().generate(events=events, seed=1)

    def no_download(url, destination, verbose=True):
        raise AssertionError(f'downloaded {url} to {destination} again')

    monkeypatch.setattr('pymovements.dataset.websource._download_url', no_download)
    again = GANSampleGenerator().generate(events=events, seed=1)

    cache = home / '.cache' / 'pymovements' / 'synthetic' / 'sp-eyegan'
    assert sorted(path.name for path in cache.glob('*/*')) == [
        'fixation_model_text.data-00000-of-00001', 'fixation_model_text.index',
        'saccade_model_text.data-00000-of-00001', 'saccade_model_text.index',
    ]
    assert again.samples.equals(gaze.samples)

    speed = np.linalg.norm(np.diff(_positions(gaze), axis=0), axis=1) * 1000.0
    assert 3.0 < np.median(speed) < 7.0


@pytest.mark.network
@pytest.mark.usefixtures('tensorflow', 'home')
def test_published_saccade_ends_within_the_tolerance_of_the_next_location():
    events = _events(
        ('fixation', 0, 200, [0.0, 0.0]),
        ('fixation', 240, 200, [5.0, 3.0]),
        ('fixation', 470, 200, [-1.0, 2.0]),
    )

    positions = _positions(GANSampleGenerator().generate(events=events, seed=1))

    assert np.linalg.norm(positions[239] - [5.0, 3.0]) < 0.1
    assert np.linalg.norm(positions[469] - [-1.0, 2.0]) < 0.1
