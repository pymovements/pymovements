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
"""Provides the entry points for generating synthetic data by generator name."""
from __future__ import annotations

import dataclasses
from typing import Any

from pymovements.events.events import Events
from pymovements.gaze.gaze import Gaze
from pymovements.synthetic.registry import EventGeneratorRegistry
from pymovements.synthetic.registry import SampleGeneratorRegistry


def generate_events(name: str, *, seed: int | None = None, **kwargs: Any) -> Events:
    """Generate a synthetic event sequence with the event generator registered under a name.

    Keyword arguments that match a field of the generator are its hyperparameters and go to the
    constructor, the others are run parameters and go to ``generate()``. A hyperparameter
    therefore cannot share its name with a run parameter or with ``seed``.

    Parameters
    ----------
    name: str
        The registered name of the event generator.
    seed: int | None
        The random seed, or ``None`` to draw one. (default: None)
    **kwargs: Any
        The hyperparameters and run parameters of the generator.

    Returns
    -------
    Events
        The generated events, with the run recorded under the ``'synthetic'`` key of their
        metadata.

    Raises
    ------
    KeyError
        If no event generator is registered under that name.

    Examples
    --------
    ``fixation_duration`` is a field of the generator below, so it goes to the constructor.
    ``duration`` is not, so it goes to ``generate()``:

    >>> import dataclasses
    >>> import pymovements as pm
    >>> @pm.synthetic.register_generator
    ... @dataclasses.dataclass
    ... class RegularFixations(pm.synthetic.EventGenerator):
    ...     name = 'regular_fixations'
    ...     fixation_duration: float = 250.0
    ...
    ...     def _generate(self, *, rng, duration):
    ...         count = int(duration * 1000 // self.fixation_duration)
    ...         onsets = [index * self.fixation_duration for index in range(count)]
    ...         durations = [self.fixation_duration] * count
    ...         return pm.Events(name=['fixation'] * count, onsets=onsets, durations=durations)
    >>> events = pm.synthetic.generate_events(
    ...     'regular_fixations', duration=1.0, seed=42, fixation_duration=500.0,
    ... )  # doctest: +IGNORE_WARNINGS
    >>> events.frame['name'].to_list()
    ['fixation', 'fixation']
    """
    generator_class = EventGeneratorRegistry.get(name)
    hyperparameters, run = _split_kwargs(generator_class, kwargs)
    generator = generator_class(**hyperparameters)
    # In place of generate(), so the experimental warning points at the caller of this function.
    return generator._generate_at(seed, run, depth=2)  # pylint: disable=protected-access


def generate_samples(name: str, *, seed: int | None = None, **kwargs: Any) -> Gaze:
    """Generate synthetic gaze samples with the sample generator registered under a name.

    Keyword arguments that match a field of the generator, ``sampling_rate`` included, are its
    hyperparameters and go to the constructor, the others are run parameters and go to
    ``generate()``. A hyperparameter therefore cannot share its name with a run parameter or with
    ``seed``.

    Parameters
    ----------
    name: str
        The registered name of the sample generator.
    seed: int | None
        The random seed, or ``None`` to draw one. (default: None)
    **kwargs: Any
        The hyperparameters and run parameters of the generator, such as ``sampling_rate`` and
        ``events``.

    Returns
    -------
    Gaze
        The generated gaze samples, with the run recorded under the ``'synthetic'`` key of their
        metadata.

    Raises
    ------
    KeyError
        If no sample generator is registered under that name.

    Examples
    --------
    ``sampling_rate`` and ``noise`` are fields of the generator below, so they go to the
    constructor. ``events`` is not, so it goes to ``generate()``:

    >>> import dataclasses
    >>> import numpy as np
    >>> import polars as pl
    >>> import pymovements as pm
    >>> @pm.synthetic.register_generator
    ... @dataclasses.dataclass
    ... class RestingGaze(pm.synthetic.SampleGenerator):
    ...     name = 'resting_gaze'
    ...     noise: float = 0.1
    ...
    ...     def _generate(self, *, rng, events):
    ...         ends = events.frame['onset'] + events.frame['duration']
    ...         end = ends.dt.total_milliseconds(fractional=True).max()
    ...         time = np.arange(0, end, 1000 / self.sampling_rate)
    ...         return pm.Gaze(
    ...             samples=pl.DataFrame({
    ...                 'time': time,
    ...                 'x': rng.normal(0, self.noise, time.size),
    ...                 'y': rng.normal(0, self.noise, time.size),
    ...             }),
    ...             time_column='time',
    ...             time_unit='ms',
    ...             position_columns=['x', 'y'],
    ...         )
    >>> events = pm.Events(name=['fixation'], onsets=[0], durations=[500])
    >>> gaze = pm.synthetic.generate_samples(
    ...     'resting_gaze', events=events, sampling_rate=500, seed=42, noise=0.5,
    ... )  # doctest: +IGNORE_WARNINGS
    >>> gaze.metadata['synthetic']['hyperparameters']
    {'sampling_rate': 500.0, 'noise': 0.5}
    """
    generator_class = SampleGeneratorRegistry.get(name)
    hyperparameters, run = _split_kwargs(generator_class, kwargs)
    generator = generator_class(**hyperparameters)
    # In place of generate(), so the experimental warning points at the caller of this function.
    return generator._generate_at(seed, run, depth=2)  # pylint: disable=protected-access


def _split_kwargs(
        generator_class: type,
        kwargs: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the keyword arguments split into hyperparameters and run parameters."""
    fields = (
        {field.name for field in dataclasses.fields(generator_class) if field.init}
        if dataclasses.is_dataclass(generator_class) else set()
    )
    hyperparameters = {key: value for key, value in kwargs.items() if key in fields}
    run = {key: value for key, value in kwargs.items() if key not in fields}
    return hyperparameters, run
