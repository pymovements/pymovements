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
"""Shared fixtures for the synthetic data generation tests.

The toy generators here exist for the tests only; they implement no published method. The GAN
fixtures write checkpoints with the variable names and shapes of the published SP-EyeGAN weights,
so the networks run without a download.
"""
import dataclasses
import io

import numpy as np
import polars as pl
import pytest

from pymovements import Events
from pymovements import Gaze
from pymovements.synthetic import EventGenerator
from pymovements.synthetic import EventGeneratorRegistry
from pymovements.synthetic import Range
from pymovements.synthetic import SampleGenerator
from pymovements.synthetic import SampleGeneratorCapabilities
from pymovements.synthetic import SampleGeneratorRegistry
from pymovements.synthetic import SignalRepresentation


@dataclasses.dataclass
class NoiseSampleGenerator(SampleGenerator):
    """Draws white-noise positions, ten samples per conditioning event or ten without events."""

    name = 'test_noise'

    scale: float = 1.0

    def _generate(self, *, rng, events=None):  # pylint: disable=arguments-differ
        n_samples = 10 if events is None else 10 * events.frame.height
        return Gaze(
            samples=pl.DataFrame({
                'time': np.arange(n_samples) * 1000.0 / self.sampling_rate,
                'x': rng.normal(0.0, self.scale, n_samples),
                'y': rng.normal(0.0, self.scale, n_samples),
            }),
            time_column='time',
            time_unit='ms',
            position_columns=['x', 'y'],
        )


@dataclasses.dataclass
class RangedNoiseSampleGenerator(NoiseSampleGenerator):
    """The noise generator with a shift that is drawn from a range, in degrees."""

    name = 'test_ranged_noise'

    shift: Range | tuple[float, float] | float = Range(0.0, 1.0, 'normal', std=0.5)

    def __post_init__(self):
        """Read the shift from any form ``Range.from_value`` accepts."""
        super().__post_init__()
        self.shift = Range.from_value(self.shift)

    def _generate(self, *, rng, events=None):
        gaze = super()._generate(rng=rng, events=events)
        gaze.samples = gaze.samples.with_columns(
            pl.col('position') + self.shift.draw(rng),
        )
        return gaze


@dataclasses.dataclass
class DeclaredSampleGenerator(NoiseSampleGenerator):
    """The noise generator, declaring fixations, saccades and smooth pursuits without gaps."""

    name = 'test_declared'

    capabilities = SampleGeneratorCapabilities(
        representation=SignalRepresentation.POSITION,
        event_types=frozenset({'fixation', 'saccade', 'smooth_pursuit'}),
        gaps=False,
    )

    def _generate(self, *, rng, events):
        return super()._generate(rng=rng, events=events)


@dataclasses.dataclass
class UniformEventGenerator(EventGenerator):
    """Fills the duration with fixations whose durations are drawn uniformly, in ms."""

    name = 'test_uniform'

    min_duration: float = 100.0
    max_duration: float = 300.0

    def _generate(self, *, rng, duration):  # pylint: disable=arguments-differ
        onsets, durations = [], []
        elapsed = 0.0
        while elapsed < duration * 1000.0:
            onsets.append(elapsed)
            elapsed = min(
                elapsed + rng.uniform(self.min_duration, self.max_duration), duration * 1000.0,
            )
            durations.append(elapsed - onsets[-1])

        return Events(
            name=['fixation'] * len(onsets), onsets=onsets, durations=durations, time_unit='ms',
        )


@pytest.fixture(name='noise_sample_generator')
def fixture_noise_sample_generator():
    """Return the toy sample generator class."""
    return NoiseSampleGenerator


@pytest.fixture(name='ranged_noise_sample_generator')
def fixture_ranged_noise_sample_generator():
    """Return the toy sample generator with a range hyperparameter."""
    return RangedNoiseSampleGenerator


@pytest.fixture(name='declared_sample_generator')
def fixture_declared_sample_generator():
    """Return the toy sample generator that declares its capabilities."""
    return DeclaredSampleGenerator


@pytest.fixture(name='uniform_event_generator')
def fixture_uniform_event_generator():
    """Return the toy event generator class."""
    return UniformEventGenerator


@pytest.fixture(name='fixations')
def fixture_fixations():
    """Return a sequence of two fixations to condition on."""
    return Events(name=['fixation'] * 2, onsets=[0, 300], durations=[250, 260], time_unit='ms')


@pytest.fixture(name='contiguous_events')
def fixture_contiguous_events():
    """Return a gap-free sequence of a fixation, a saccade and a smooth pursuit."""
    return Events(
        name=['fixation', 'saccade', 'smooth_pursuit'],
        onsets=[0, 200, 240],
        durations=[200, 40, 400],
        time_unit='ms',
    )


@pytest.fixture(name='isolated_registry')
def fixture_isolated_registry():
    """Restore both generator registries after the test, so registrations do not leak."""
    registries = (EventGeneratorRegistry, SampleGeneratorRegistry)
    originals = [registry.generators.copy() for registry in registries]
    yield
    for registry, original in zip(registries, originals):
        registry.generators.clear()
        registry.generators.update(original)


#: The layers with weights of a GAN generator network, in order, with the shapes of their
#: variables, for a window of 100 samples (fixations) or 30 samples (saccades).
GAN_NETWORK_VARIABLES = {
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

#: The checkpoints of the published SP-EyeGAN weights, with the window of their network.
GAN_CHECKPOINTS = {'fixation_model_text': 100, 'saccade_model_text': 30}


def _variable_key(layer, leaf):
    return f'layer_with_weights-{layer}/{leaf}/.ATTRIBUTES/VARIABLE_VALUE'


def _variables(window, rng):
    """Return random checkpoint values, or with no rng neutral ones that make the output zero."""
    values = {}
    for layer, leaves in enumerate(GAN_NETWORK_VARIABLES[window]):
        for leaf, shape in leaves.items():
            if rng is None:
                value = np.ones(shape) if leaf in {'gamma', 'moving_variance'} else np.zeros(shape)
            elif leaf == 'moving_variance':
                value = rng.uniform(0.5, 1.5, shape)
            else:
                value = rng.normal(0.0, 0.1, shape)
            values[_variable_key(layer, leaf)] = value.astype(np.float32)
    return values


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


@pytest.fixture(name='make_located_events', scope='session')
def fixture_make_located_events():
    """Return a factory of events from rows of name, onset and duration in ms, and location."""
    def make_located_events(*rows):
        names, onsets, durations, locations = zip(*rows)
        return Events(
            pl.DataFrame({
                'name': names,
                'onset': [float(onset) for onset in onsets],
                'duration': [float(duration) for duration in durations],
                'location': locations,
            }),
            time_unit='ms',
        )
    return make_located_events


@pytest.fixture(name='make_fixations', scope='session')
def fixture_make_fixations():
    """Return a factory of fixations that follow each other without a gap."""
    def make_fixations(durations, locations):
        return Events(
            pl.DataFrame({
                'name': ['fixation'] * len(durations),
                'onset': np.concatenate([[0], np.cumsum(durations)[:-1]]).astype(int),
                'duration': durations,
                'location': locations,
            }),
            time_unit='ms',
        )
    return make_fixations


@pytest.fixture(name='positions_of', scope='session')
def fixture_positions_of():
    """Return a function that gives the positions of a gaze as an array."""
    def positions_of(gaze):
        return np.array(gaze.samples['position'].to_list(), dtype=float)
    return positions_of


@pytest.fixture(name='tensorflow', scope='session')
def fixture_tensorflow():
    """Return TensorFlow, skipping the test without it."""
    return pytest.importorskip('tensorflow')


@pytest.fixture(name='make_checkpoints', scope='session')
def fixture_make_checkpoints(tensorflow):
    """Return a factory of checkpoints in the format of the published weights, one per name."""
    def make_checkpoints(dirpath, values_per_checkpoint):
        dirpath.mkdir(parents=True, exist_ok=True)
        for name, values in values_per_checkpoint.items():
            tensorflow.raw_ops.SaveV2(
                prefix=str(dirpath / name),
                tensor_names=list(values),
                shape_and_slices=[''] * len(values),
                tensors=[tensorflow.constant(value) for value in values.values()],
            )
        return dirpath
    return make_checkpoints


@pytest.fixture(name='checkpoint_values', scope='function')
def fixture_checkpoint_values():
    """Return random values for the variables of both checkpoints."""
    rng = np.random.default_rng(7)
    return {name: _variables(window, rng) for name, window in GAN_CHECKPOINTS.items()}


@pytest.fixture(name='weights', scope='function')
def fixture_weights(make_checkpoints, checkpoint_values, tmp_path):
    """Return a directory with random checkpoints."""
    return make_checkpoints(tmp_path / 'random', checkpoint_values)


@pytest.fixture(name='still_weights', scope='function')
def fixture_still_weights(make_checkpoints, tmp_path):
    """Return a directory with checkpoints whose networks output zero velocity."""
    values = {name: _variables(window, None) for name, window in GAN_CHECKPOINTS.items()}
    return make_checkpoints(tmp_path / 'still', values)


@pytest.fixture(name='steady_weights', scope='function')
def fixture_steady_weights(make_checkpoints, tmp_path):
    """Return a directory with still fixations and saccades of 0.125 deg per sample along x."""
    values = {
        'fixation_model_text': _variables(100, None),
        'saccade_model_text': _steady_saccade_variables(),
    }
    return make_checkpoints(tmp_path / 'steady', values)


@pytest.fixture(name='cache', scope='function')
def fixture_cache(monkeypatch, tmp_path):
    """Point the user's cache, where the downloaded weights go, to a temporary directory."""
    cache = tmp_path / 'cache'
    monkeypatch.setenv('XDG_CACHE_HOME', str(cache))
    return cache


@pytest.fixture(name='junk_download', scope='function')
def fixture_junk_download(monkeypatch):
    """Answer every download with content that fails the checksum of a checkpoint."""
    def respond_with_junk(request):  # pylint: disable=unused-argument
        response = io.BytesIO(b'not a checkpoint')
        response.headers = {}
        return response

    monkeypatch.setattr('urllib.request.urlopen', respond_with_junk)
