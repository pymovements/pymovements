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
"""Provides a sample generator that runs the trained networks of SP-EyeGAN.

The networks, their weights and the way fixations are generated from them follow:

    Prasse, P., Reich, D. R., Makowski, S., Scheffer, T., & Jäger, L. A. (2023). SP-EyeGAN:
    Generating Synthetic Eye Movement Data with Generative Adversarial Networks. ETRA '23.

and its code at https://github.com/aeye-lab/sp-eyegan, MIT license, whose published weights are
downloaded at a pinned commit.
"""
from __future__ import annotations

import dataclasses
import importlib
import math
import numbers
import os
from pathlib import Path
from typing import Any
from typing import ClassVar

import numpy as np
import polars as pl

from pymovements.dataset.websource import WebSource
from pymovements.events.events import Events
from pymovements.gaze.gaze import Gaze
from pymovements.synthetic._utils import check_positive
from pymovements.synthetic._utils import per_trial
from pymovements.synthetic._utils import sample_times
from pymovements.synthetic.generator import SampleGenerator
from pymovements.synthetic.registry import register_generator

#: The commit of the SP-EyeGAN repository the published weights are downloaded from.
SP_EYEGAN_COMMIT = 'd33ce0c1264a86a7dfd8eb641c85cd6fdbabd21b'

#: The samples one network output spans, per network, and the name of its checkpoint.
NETWORKS = {'fixation': (100, 'fixation_model_text'), 'saccade': (30, 'saccade_model_text')}

#: The length of the latent vector a network takes.
LATENT_SIZE = 32


@register_generator
@dataclasses.dataclass(kw_only=True)
class GANSampleGenerator(SampleGenerator):
    """Generates gaze positions with the trained networks of SP-EyeGAN.

    The gaze moves between fixations with a ``location`` in degrees of visual angle. Two networks
    trained on recorded reading turn latent vectors from a standard normal distribution into
    windows of velocities, 100 samples for a fixation and 30 for a saccade. An event concatenates
    as many windows as it needs, so velocity jumps where two meet. The positions are the summed
    velocities, added to the first fixation's location.

    A saccade fills the time between two fixations, a saccade event or a gap alike. Of the
    candidates, the one whose amplitude is nearest the distance to the next location is kept and
    turned towards it, so a fixation is centred on its location only up to the tolerance and its
    own drift. A saccade towards its own starting point is not turned, which is our choice. One
    shorter than 30 ms is the start of a longer one, as the network learned the first 30 ms of
    saccades lasting at least that long.

    A trial must start and end with a fixation, and two fixations need a sample between them. A
    saccade's own location is not used, an event of zero duration gets no samples, and events with
    trial columns are generated trial by trial. The networks were trained at 1000 Hz on the left
    eye, so that is the only rate, and they need the ``tensorflow`` extra. Without ``weights``, the
    published weights are downloaded on the first run to
    ``~/.cache/pymovements/synthetic/sp-eyegan/<commit>`` and verified. A run is reproduced exactly
    only on the same TensorFlow build and hardware.

    Attributes
    ----------
    name: ClassVar[str]
        ``'gan'``, the name the generator is registered under.
    sampling_rate: float
        The sampling rate in Hz, which must be 1000. (default: 1000.0)
    weights: str | os.PathLike[str] | None
        A directory with the checkpoints ``fixation_model_text`` and ``saccade_model_text``, kept
        as a string, or ``None`` for the published weights. (default: None)
    saccade_candidates: int
        The number of candidates, built from random windows, per attempt. (default: 1000)
    amplitude_tolerance: float
        The miss in degrees at which a candidate is kept at once. (default: 0.1)
    max_attempts: int
        The number of attempts, after which the nearest candidate of the last is kept.
        (default: 10)
    networks: dict[str, Any] | None
        The networks with their weights, loaded on the first run, or ``None`` before it.

    Raises
    ------
    TypeError
        If ``weights`` is neither a path nor ``None``, or another hyperparameter is not a number,
        or not an integer for the counts.
    ValueError
        If the sampling rate is not 1000 Hz, a count is below 1 or the tolerance is not positive.

    Examples
    --------
    The generator downloads the published weights on its first run:

    >>> import pymovements as pm
    >>> generator = pm.synthetic.GANSampleGenerator()
    >>> generator.to_dict()  # doctest: +NORMALIZE_WHITESPACE
    {'sampling_rate': 1000.0, 'weights': None, 'saccade_candidates': 1000,
     'amplitude_tolerance': 0.1, 'max_attempts': 10}

    A directory with your own checkpoints is kept as a string, so a run can be replayed:

    >>> pm.synthetic.GANSampleGenerator(weights='checkpoints').weights
    'checkpoints'
    """

    name: ClassVar[str] = 'gan'

    sampling_rate: float = 1000.0
    weights: str | os.PathLike[str] | None = None
    saccade_candidates: int = 1000
    amplitude_tolerance: float = 0.1
    max_attempts: int = 10
    networks: dict[str, Any] | None = dataclasses.field(init=False, compare=False, default=None)

    def __post_init__(self) -> None:
        """Check the hyperparameters and keep a path to the weights as a string."""
        super().__post_init__()

        if self.sampling_rate != 1000.0:
            raise ValueError(
                'sampling_rate must be 1000.0, the rate the networks were trained at, but is: '
                f'{self.sampling_rate}',
            )

        if isinstance(self.weights, os.PathLike):
            self.weights = os.fspath(self.weights)
        if self.weights is not None and not isinstance(self.weights, str):
            raise TypeError(
                'weights must be a path to a directory or None but is of type '
                f'{type(self.weights).__name__}: {self.weights}',
            )

        self.saccade_candidates = _check_count(self.saccade_candidates, 'saccade_candidates')
        self.amplitude_tolerance = check_positive(self.amplitude_tolerance, 'amplitude_tolerance')
        self.max_attempts = _check_count(self.max_attempts, 'max_attempts')

    def _generate(  # pylint: disable=arguments-differ
            self,
            *,
            rng: np.random.Generator,
            events: Events,
    ) -> Gaze:
        """Synthesize the gaze positions that move from fixation to fixation.

        Parameters
        ----------
        rng: np.random.Generator
            The run's random generator.
        events: Events
            The fixations, with a ``location`` of two components each, and optionally the saccades
            between them.

        Returns
        -------
        Gaze
            Samples with a time column in milliseconds and the positions.

        Raises
        ------
        TypeError
            If ``events`` is not an ``Events`` object.
        ImportError
            If TensorFlow is not installed.
        FileNotFoundError
            If ``weights`` lacks a checkpoint file.
        RuntimeError
            If downloading the published weights fails.
        ValueError
            If the events are empty, overlap, all have a duration of zero, contain an event type
            other than fixations and saccades, a null or negative duration or a fixation without a
            usable location, if a trial does not start and end with a fixation, if no sample falls
            inside a fixation or between two, if a saccade needs more windows than there are
            candidates, or if a checkpoint does not fit its network.
        """
        rendered = self._check_events(events)

        if self.networks is None:
            self.networks = self._load_networks()

        def synthesize(trial: pl.DataFrame) -> pl.DataFrame:
            return self._synthesize_trial(trial, rng)

        return Gaze(
            samples=per_trial(rendered, synthesize, generator=self.name),
            trial_columns=events.trial_columns,
            time_column='time',
            time_unit='ms',
        )

    def _check_events(self, events: Events) -> Events:
        """Return the events to render, without those of zero duration, rejecting the others."""
        if not isinstance(events, Events):
            raise TypeError(
                f"generator '{self.name}' needs events of type Events to condition on, but got "
                f'{type(events).__name__}',
            )

        unknown = sorted(set(events.frame['name'].to_list()) - {'fixation', 'saccade'}, key=str)
        if unknown:
            raise ValueError(
                f"generator '{self.name}' cannot render the event types {unknown}. "
                "Supported event types are: ['fixation', 'saccade']",
            )

        unknown_end = events.frame.filter(pl.col('duration').is_null())
        if unknown_end.height:
            first = unknown_end.with_columns(
                pl.col('onset').dt.total_milliseconds(fractional=True),
            ).row(0, named=True)
            raise ValueError(
                f"generator '{self.name}': a {first['name']} at {first['onset']} ms has no known "
                'duration, so the time after it cannot be generated; set its duration or drop it',
            )

        negative = events.frame.filter(pl.col('duration') < pl.duration(microseconds=0))
        if negative.height:
            first = negative.with_columns(
                pl.col('onset', 'duration').dt.total_milliseconds(fractional=True),
            ).row(0, named=True)
            raise ValueError(
                f"generator '{self.name}': a {first['name']} at {first['onset']} ms has a "
                f"negative duration of {first['duration']} ms; correct its duration or drop it",
            )

        # An event of zero duration selects no samples. A separate copy is rendered, since a copy
        # of the events with all of them is attached to the output.
        rendered = events.clone()
        rendered.frame = rendered.frame.filter(pl.col('duration') > pl.duration(microseconds=0))
        if rendered.frame.is_empty() and not events.frame.is_empty():
            raise ValueError(
                f"generator '{self.name}': all events have a duration of zero, so there is "
                'nothing to generate samples for',
            )

        self._check_locations(rendered.frame.filter(pl.col('name') == 'fixation'))
        return rendered

    def _check_locations(self, fixations: pl.DataFrame) -> None:
        """Reject a fixation whose location is not two finite numbers."""
        if 'location' not in fixations.columns:
            raise ValueError(
                f"generator '{self.name}' needs a 'location' column holding the position of each "
                'fixation, for example from the location event property, but the columns are: '
                f'{fixations.columns}',
            )

        for location in fixations['location'].to_list():
            if not isinstance(location, list) or len(location) != 2:
                raise ValueError(
                    f"generator '{self.name}' needs a 'location' of two components for every "
                    f'fixation, but one has: {location}',
                )
            if not all(
                isinstance(value, numbers.Real) and not isinstance(value, bool)
                and math.isfinite(value)
                for value in location
            ):
                raise ValueError(
                    f"generator '{self.name}' needs a finite number for both components of a "
                    f"'location', but one fixation has: {location}",
                )

    def _load_networks(self) -> dict[str, Any]:
        """Return the networks with the weights of their checkpoints."""
        tensorflow = _import_tensorflow(self.name)
        dirpath = self._checkpoint_directory()

        networks = {}
        for network, (window, checkpoint) in NETWORKS.items():
            networks[network] = _build_network(tensorflow, window)
            _assign_weights(tensorflow, networks[network], dirpath / checkpoint, self.name)
        return networks

    def _checkpoint_directory(self) -> Path:
        """Return the directory of the checkpoints, downloading the published ones if needed."""
        if self.weights is None:
            dirpath = (
                Path.home() / '.cache' / 'pymovements' / 'synthetic' / 'sp-eyegan'
                / SP_EYEGAN_COMMIT
            )
            # The checkpoint files of the published weights, with an MD5 each.
            for filename, md5 in (
                ('fixation_model_text.data-00000-of-00001', 'd03bd2cdf92d9817f141d2c11170195d'),
                ('fixation_model_text.index', '2f734329eecd6b7eef4ecd3220e43f77'),
                ('saccade_model_text.data-00000-of-00001', '76695ca0257c05f14ba3c4a1cb478765'),
                ('saccade_model_text.index', '7d3a593f4e1a936800e89c1b3e45c3b4'),
            ):
                WebSource(
                    url=(
                        f'https://raw.githubusercontent.com/aeye-lab/sp-eyegan/{SP_EYEGAN_COMMIT}/'
                        f'event_model/{filename}'
                    ),
                    filename=filename,
                    md5=md5,
                ).download(dirpath, verbose=False)
            return dirpath

        dirpath = Path(self.weights)
        for _, checkpoint in NETWORKS.values():
            for suffix in ('.index', '.data-00000-of-00001'):
                if not (dirpath / f'{checkpoint}{suffix}').is_file():
                    raise FileNotFoundError(
                        f"generator '{self.name}' found no {checkpoint}{suffix} in the weights "
                        f'directory {dirpath}; pass a directory with the checkpoints, or '
                        'weights=None to download the published ones',
                    )
        return dirpath

    def _synthesize_trial(self, trial: pl.DataFrame, rng: np.random.Generator) -> pl.DataFrame:
        """Return the samples of one trial's ordered events, from fixation to fixation."""
        # Events are stored in microseconds, so rounding to them only removes float artifacts.
        onsets = trial['onset'].dt.total_milliseconds(fractional=True).to_numpy()
        durations = trial['duration'].dt.total_milliseconds(fractional=True).to_numpy()
        ends = np.round(onsets + durations, 3)
        onsets = np.round(onsets, 3)
        names = trial['name'].to_list()

        if names[0] != 'fixation':
            raise ValueError(
                f"generator '{self.name}': a trial starts at {onsets[0]} ms with a {names[0]}, so "
                'there is no location to start from; start it with a fixation',
            )
        if names[-1] != 'fixation':
            raise ValueError(
                f"generator '{self.name}': a trial ends at {ends[-1]} ms with a {names[-1]}, so "
                'there is no location to aim at; end it with a fixation',
            )

        is_fixation = (trial['name'] == 'fixation').to_numpy()
        fixation_onsets, fixation_ends = onsets[is_fixation], ends[is_fixation]
        locations = np.array(trial.filter(is_fixation)['location'].to_list(), dtype=float)
        times = sample_times(fixation_onsets[0], fixation_ends[-1], self.sampling_rate)

        # Rounding can put a sample just below the onset or end it falls on, so events are compared
        # with a margin far below their precision of a microsecond. Each sample belongs to the
        # last fixation starting at or before it, or to the saccade after that fixation.
        exact_times = times + 1e-6
        fixation = np.searchsorted(fixation_onsets, exact_times, side='right') - 1
        held = exact_times < fixation_ends[fixation]
        fixation_samples = np.bincount(fixation[held], minlength=locations.shape[0])
        saccade_samples = np.bincount(fixation[~held], minlength=locations.shape[0])[:-1]

        if not fixation_samples.all():
            onset = fixation_onsets[np.argmin(fixation_samples)]
            raise ValueError(
                f"generator '{self.name}': no sample falls inside the fixation at {onset} ms at "
                f'{self.sampling_rate} Hz, so its location would be lost; drop the fixation',
            )
        if not saccade_samples.all():
            first = np.argmin(saccade_samples)
            raise ValueError(
                f"generator '{self.name}': no sample falls between the fixation ending at "
                f'{fixation_ends[first]} ms and the one at {fixation_onsets[first + 1]} ms, so '
                'there is no time for a saccade; leave time between them or merge them',
            )

        position = locations[0]
        parts = []
        for index, n_samples in enumerate(fixation_samples.tolist()):
            parts.append(position + np.cumsum(self._velocities('fixation', n_samples, rng), axis=0))
            position = parts[-1][-1]

            if index < saccade_samples.size:
                parts.append(
                    position + self._saccade(
                        int(saccade_samples[index]), locations[index + 1] - position, rng,
                    ),
                )
                position = parts[-1][-1]

        return pl.DataFrame({'time': times, 'position': np.concatenate(parts).tolist()})

    def _velocities(self, network: str, n_samples: int, rng: np.random.Generator) -> np.ndarray:
        """Return the velocities of one event, from as many concatenated windows as it needs."""
        window = NETWORKS[network][0]
        latent = rng.standard_normal((math.ceil(n_samples / window), LATENT_SIZE))
        return self._windows(network, latent).reshape(-1, 2)[:n_samples]

    def _windows(self, network: str, latent: np.ndarray) -> np.ndarray:
        """Return the windows of velocities the network generates from the latent vectors."""
        networks = self.networks or {}
        windows = networks[network](latent.astype(np.float32), training=False).numpy()
        return windows.astype(float)

    def _saccade(self, n_samples: int, target: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Return the path of a saccade from the origin, turned towards the target."""
        n_windows = math.ceil(n_samples / NETWORKS['saccade'][0])
        if n_windows > self.saccade_candidates:
            raise ValueError(
                f"generator '{self.name}': a saccade of {n_samples} samples needs {n_windows} "
                f'windows, but saccade_candidates is {self.saccade_candidates}; raise it',
            )

        # Each candidate is built from windows chosen at random among those of the attempt, and the
        # one whose amplitude is nearest the target's distance is kept.
        distance = np.linalg.norm(target)
        for _ in range(self.max_attempts):
            windows = self._windows(
                'saccade', rng.standard_normal((self.saccade_candidates, LATENT_SIZE)),
            )
            chosen = rng.permuted(
                np.tile(np.arange(self.saccade_candidates), (self.saccade_candidates, 1)), axis=1,
            )[:, :n_windows]
            candidates = windows[chosen].reshape(self.saccade_candidates, -1, 2)[:, :n_samples]

            misses = np.abs(distance - np.linalg.norm(candidates.sum(axis=1), axis=1))
            best = np.argmin(misses)
            if misses[best] < self.amplitude_tolerance:
                break

        return _turned(np.cumsum(candidates[best], axis=0), target)


def _check_count(value: Any, name: str) -> int:
    """Return the value as an int, rejecting non-integers, booleans and values below 1."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(
            f'{name} must be an integer but is of type {type(value).__name__}: {value}',
        )
    if value < 1:
        raise ValueError(f'{name} must be at least 1 but is: {value}')
    return int(value)


def _turned(path: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return the path from the origin turned so that its end points towards the target."""
    lengths = np.linalg.norm(path[-1]) * np.linalg.norm(target)
    if not lengths:
        return path

    # The angle between the two has no sign, so both turns are tried.
    angle = np.arccos(np.clip(np.dot(path[-1], target) / lengths, -1.0, 1.0))
    turns = [
        path @ np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]).T
        for turn in (angle, -angle)
    ]
    return min(turns, key=lambda turned: np.linalg.norm(turned[-1] - target))


def _import_tensorflow(generator: str) -> Any:
    """Import TensorFlow, which any of its builds provides, naming the extra if it is missing."""
    try:
        return importlib.import_module('tensorflow')
    except ImportError as error:
        raise ImportError(
            f"generator '{generator}' needs TensorFlow. Install it with "
            "pip install 'pymovements[tensorflow]', or install another TensorFlow build, such as "
            'tensorflow-cpu, instead of the extra',
        ) from error


def _build_network(tensorflow: Any, window: int) -> Any:
    """Return the generator network of SP-EyeGAN for windows of the given number of samples."""
    layers = tensorflow.keras.layers
    inputs = layers.Input(shape=(LATENT_SIZE,))
    outputs = layers.Dense(window * 16, use_bias=False)(inputs)
    outputs = layers.LeakyReLU()(layers.BatchNormalization()(outputs))
    outputs = layers.Reshape((window, 16))(outputs)
    for filters, kernel_size in ((8, 8), (4, 4)):
        outputs = layers.Conv1DTranspose(filters, kernel_size, padding='same', use_bias=False)(
            outputs,
        )
        outputs = layers.LeakyReLU()(layers.BatchNormalization()(outputs))
    outputs = layers.Conv1DTranspose(2, 2, padding='same', use_bias=False)(outputs)
    return tensorflow.keras.Model(inputs, outputs)


def _assign_weights(tensorflow: Any, network: Any, prefix: Path, generator: str) -> None:
    """Assign the checkpoint's values to the network by name, checking every variable first."""
    # The published checkpoints were written by Keras 2, which current Keras cannot load, and a
    # partial restore would leave random weights without an error.
    reader = tensorflow.train.load_checkpoint(str(prefix))

    values = []
    for index, layer in enumerate(layer for layer in network.layers if layer.weights):
        for variable in layer.weights:
            leaf = variable.path.split('/')[-1]
            key = f'layer_with_weights-{index}/{leaf}/.ATTRIBUTES/VARIABLE_VALUE'
            if not reader.has_tensor(key):
                raise ValueError(
                    f"generator '{generator}': the checkpoint {prefix} is missing the variable "
                    f'{key}, so it does not fit the network',
                )

            value = reader.get_tensor(key)
            if value.shape != tuple(variable.shape):
                raise ValueError(
                    f"generator '{generator}': the variable {key} of the checkpoint {prefix} has "
                    f'the shape {value.shape}, but the network needs {tuple(variable.shape)}',
                )
            values.append((variable, value))

    for variable, value in values:
        variable.assign(value)
