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
"""Shared fixtures for the synthetic data generation tests.

The toy generators here exist for the tests only; they implement no published method.
"""
import dataclasses

import numpy as np
import polars as pl
import pytest

from pymovements import Events
from pymovements import Gaze
from pymovements.synthetic import EventGenerator
from pymovements.synthetic import EventGeneratorRegistry
from pymovements.synthetic import Range
from pymovements.synthetic import SampleGenerator
from pymovements.synthetic import SampleGeneratorRegistry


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
