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
#
# The networks and the saccade search follow the code of SP-EyeGAN, Copyright (c) 2023 AEye,
# which is under the same MIT license as above.
"""Provides a sample generator that runs the trained networks of SP-EyeGAN.

The networks, their weights and the way fixations are generated from them follow
:cite:p:`Prasse2023` and its code at https://github.com/aeye-lab/sp-eyegan, MIT license, whose
published weights are downloaded at a pinned commit.
"""
from __future__ import annotations

import dataclasses
import math
import numbers
import os
import sys
from pathlib import Path
from typing import Any
from typing import ClassVar
from typing import NamedTuple

import numpy as np
import polars as pl

from pymovements._utils.optional import import_optional_dependency
from pymovements.dataset.websource import WebSource
from pymovements.events.events import Events
from pymovements.gaze.gaze import Gaze
from pymovements.synthetic._utils import _prefix
from pymovements.synthetic._utils import check_durations
from pymovements.synthetic._utils import check_positive
from pymovements.synthetic._utils import drop_zero_durations
from pymovements.synthetic._utils import fixation_locations
from pymovements.synthetic._utils import per_trial
from pymovements.synthetic._utils import sample_times
from pymovements.synthetic.capabilities import SampleGeneratorCapabilities
from pymovements.synthetic.capabilities import SignalRepresentation
from pymovements.synthetic.generator import PROVENANCE_KEY
from pymovements.synthetic.generator import SampleGenerator
from pymovements.synthetic.registry import register_generator

#: The commit of the SP-EyeGAN repository the published weights are downloaded from.
SP_EYEGAN_COMMIT = 'd33ce0c1264a86a7dfd8eb641c85cd6fdbabd21b'

#: The checkpoint files of the published weights at that commit, with an MD5 each.
SP_EYEGAN_CHECKSUMS = {
    'fixation_model_text.data-00000-of-00001': 'd03bd2cdf92d9817f141d2c11170195d',
    'fixation_model_text.index': '2f734329eecd6b7eef4ecd3220e43f77',
    'saccade_model_text.data-00000-of-00001': '76695ca0257c05f14ba3c4a1cb478765',
    'saccade_model_text.index': '7d3a593f4e1a936800e89c1b3e45c3b4',
}

#: The samples one network output spans, per network, and the name of its checkpoint.
NETWORKS = {'fixation': (100, 'fixation_model_text'), 'saccade': (30, 'saccade_model_text')}

#: The length of the latent vector a network takes.
LATENT_SIZE = 32

# The code marked with the pragma tensorflow cover needs TensorFlow. Only the gan tox env installs
# it, so the coverage of every other env leaves that code out (exclude_also in pyproject.toml).


class _Trial(NamedTuple):
    """One trial as the networks fill it in: its sample times and the samples of each event."""

    times: np.ndarray
    locations: np.ndarray
    fixation_samples: list[int]
    saccade_samples: list[int]


@register_generator
@dataclasses.dataclass(kw_only=True)
class GANSampleGenerator(SampleGenerator):
    """Generates gaze positions with the trained networks of SP-EyeGAN.

    The gaze moves between fixations with a ``location`` in degrees of visual angle. Two networks
    trained on recorded reading :cite:p:`Prasse2023` turn latent vectors from a standard normal
    distribution into windows of velocities, 100 samples for a fixation and 30 for a saccade. An
    event concatenates as many windows as it needs, so velocity jumps where two meet. The positions
    are the summed velocities, added to the first fixation's location.

    A saccade fills the time between two fixations, a saccade event or a gap alike. Of the
    candidates, the one whose amplitude is nearest the distance to the next location is kept and
    turned towards it, so a fixation is centred on its location only up to the tolerance and its
    own drift. A saccade towards its own starting point is not turned, which is our choice. One
    shorter than 30 ms is the start of a longer one, as the network learned the first 30 ms of
    saccades lasting at least that long.

    A trial must start and end with a fixation, and two fixations need a sample between them. A
    saccade's own location is not used, an event of zero duration gets no samples, and events with
    trial columns are generated trial by trial. A trial whose events all have a duration of zero is
    rejected, as it would go missing from the output. The networks were trained at 1000 Hz on the
    left eye, so that is the only rate, and they need the ``tensorflow`` extra. Without
    ``weights``, the published weights are downloaded on the first run to
    ``pymovements/synthetic/sp-eyegan/<commit>`` in the user's cache directory, which is
    ``XDG_CACHE_HOME`` if it is set, ``%LOCALAPPDATA%`` on Windows, ``~/Library/Caches`` on macOS
    and ``~/.cache`` otherwise. They are verified, and the provenance record names their commit and
    checksums. A run is reproduced exactly only on the same TensorFlow build and hardware.

    Attributes
    ----------
    name: ClassVar[str]
        ``'gan'``, the name the generator is registered under.
    capabilities: ClassVar[SampleGeneratorCapabilities]
        What the generator renders: positions for fixations and saccades at 1000 Hz, with
        gaps between the events.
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
        The networks with their weights, loaded on the first run and again after ``weights``
        changed, or ``None`` before the first run.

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
    capabilities: ClassVar[SampleGeneratorCapabilities] = SampleGeneratorCapabilities(
        representation=SignalRepresentation.POSITION,
        event_types=frozenset({'fixation', 'saccade'}),
        sampling_rates=frozenset({1000.0}),
    )

    sampling_rate: float = 1000.0
    weights: str | os.PathLike[str] | None = None
    saccade_candidates: int = 1000
    amplitude_tolerance: float = 0.1
    max_attempts: int = 10
    networks: dict[str, Any] | None = dataclasses.field(
        init=False, repr=False, compare=False, default=None,
    )
    # The weights the networks were loaded from, so that a run never records other weights.
    _networks_weights: str | os.PathLike[str] | None = dataclasses.field(
        init=False, repr=False, compare=False, default=None,
    )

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
            If TensorFlow is not installed or older than 2.21, or on Python 3.14 or newer.
        FileNotFoundError
            If ``weights`` lacks a checkpoint file.
        RuntimeError
            If downloading the published weights fails or a download does not match its checksum.
        ValueError
            If the events are empty, overlap, all have a duration of zero, contain a trial whose
            events all have a duration of zero, an event type other than fixations and saccades, a
            null onset, a null or negative duration or a fixation without a usable location, if a
            trial does not start and end with a fixation, if no sample falls inside a fixation or
            between two, if a saccade needs more windows than there are candidates, if a trial
            column has the name of a generated or ``Gaze`` column, or if a checkpoint does not fit
            its network.
        """
        rendered = self._check_events(events)
        trial_columns = events.trial_columns or []
        trials: list[_Trial] = []

        def plan(trial: pl.DataFrame) -> pl.DataFrame:
            trials.append(self._plan_trial(trial, trial_columns))
            return pl.DataFrame({'time': trials[-1].times})

        # Every trial is checked before the networks load, so a sequence they cannot render
        # neither imports TensorFlow nor downloads the weights.
        samples = per_trial(rendered, plan, generator=self.name)

        loaded = self.networks is not None and self._networks_weights == self.weights
        if not loaded:  # pragma: tensorflow cover
            self.networks = self._load_networks()
            self._networks_weights = self.weights

        positions = [self._positions(trial, rng) for trial in trials]  # pragma: tensorflow cover
        return Gaze(  # pragma: tensorflow cover
            samples=samples.with_columns(position=pl.Series(np.concatenate(positions).tolist())),
            trial_columns=events.trial_columns,
            time_column='time',
            time_unit='ms',
        )

    def _provenance(  # pragma: tensorflow cover
            self,
            run: dict[str, Any],
            seed: int,
    ) -> dict[str, Any]:
        """Return the provenance record, with the commit and checksums of published weights."""
        record = super()._provenance(run, seed)
        record[PROVENANCE_KEY]['published_weights'] = (
            {'commit': SP_EYEGAN_COMMIT, 'md5': dict(SP_EYEGAN_CHECKSUMS)}
            if self.weights is None else None
        )
        return record

    def _check_events(self, events: Events) -> Events:
        """Return the events to render, without those of zero duration, rejecting other types."""
        if not isinstance(events, Events):
            raise TypeError(
                f'{_prefix(self.name)}the events to condition on must be of type Events, but '
                f'got {type(events).__name__}',
            )

        supported = self.capabilities.event_types
        unknown = sorted(set(events.frame['name'].to_list()) - supported, key=str)
        if unknown:
            raise ValueError(
                f'{_prefix(self.name)}the event types {unknown} cannot be rendered. '
                f'Supported event types are: {sorted(supported)}',
            )

        check_durations(events, generator=self.name)
        return drop_zero_durations(events, generator=self.name)

    def _load_networks(self) -> dict[str, Any]:  # pragma: tensorflow cover
        """Return the networks with the weights of their checkpoints."""
        tensorflow = _import_tensorflow(self.name)
        dirpath = self._checkpoint_directory()

        networks = {}
        for network, (window, checkpoint) in NETWORKS.items():
            networks[network] = _build_network(tensorflow, window)
            _assign_weights(tensorflow, networks[network], dirpath / checkpoint, self.name)
        return networks

    def _checkpoint_directory(self) -> Path:  # pragma: tensorflow cover
        """Return the directory of the checkpoints, downloading the published ones if needed."""
        if self.weights is None:
            dirpath = (
                _cache_directory() / 'pymovements' / 'synthetic' / 'sp-eyegan' / SP_EYEGAN_COMMIT
            )
            for filename, md5 in SP_EYEGAN_CHECKSUMS.items():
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
                        f'{_prefix(self.name)}there is no {checkpoint}{suffix} in the weights '
                        f'directory {dirpath}; pass a directory with the checkpoints, or '
                        'weights=None to download the published ones',
                    )
        return dirpath

    def _plan_trial(self, trial: pl.DataFrame, trial_columns: list[str]) -> _Trial:
        """Return what the networks fill in for one trial's ordered events, rejecting the others.

        A trial is named by its trial columns in an error, since several trials can start at the
        same time.
        """
        is_fixation = (trial['name'] == 'fixation').to_numpy()
        locations = fixation_locations(trial.filter(is_fixation), generator=self.name)

        # Events are stored in microseconds, so rounding to them only removes float artifacts.
        onsets = trial['onset'].dt.total_milliseconds(fractional=True).to_numpy()
        durations = trial['duration'].dt.total_milliseconds(fractional=True).to_numpy()
        ends = np.round(onsets + durations, 3)
        onsets = np.round(onsets, 3)
        names = trial['name'].to_list()

        if trial_columns:
            sequence = f'the trial {trial.select(trial_columns).row(0, named=True)}'
        else:
            sequence = 'the sequence'
        if names[0] != 'fixation':
            raise ValueError(
                f'{_prefix(self.name)}{sequence} starts at {onsets[0]} ms with a {names[0]}, so '
                'there is no location to start from; start it with a fixation',
            )
        if names[-1] != 'fixation':
            raise ValueError(
                f'{_prefix(self.name)}{sequence} ends at {ends[-1]} ms with a {names[-1]}, so '
                'there is no location to aim at; end it with a fixation',
            )

        fixation_onsets, fixation_ends = onsets[is_fixation], ends[is_fixation]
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
                f'{_prefix(self.name)}no sample falls inside the fixation at {onset} ms at '
                f'{self.sampling_rate} Hz, so its location would be lost; drop the fixation',
            )
        if not saccade_samples.all():
            first = np.argmin(saccade_samples)
            raise ValueError(
                f'{_prefix(self.name)}no sample falls between the fixation ending at '
                f'{fixation_ends[first]} ms and the one at {fixation_onsets[first + 1]} ms, so '
                'there is no time for a saccade; leave time between them or merge them',
            )

        n_windows = np.ceil(saccade_samples / NETWORKS['saccade'][0]).astype(int)
        if (n_windows > self.saccade_candidates).any():
            first = np.argmax(n_windows > self.saccade_candidates)
            raise ValueError(
                f'{_prefix(self.name)}a saccade of {saccade_samples[first]} samples needs '
                f'{n_windows[first]} windows, but saccade_candidates is '
                f'{self.saccade_candidates}; raise it',
            )

        return _Trial(times, locations, fixation_samples.tolist(), saccade_samples.tolist())

    def _positions(  # pragma: tensorflow cover
            self,
            trial: _Trial,
            rng: np.random.Generator,
    ) -> np.ndarray:
        """Return the positions of one trial, moving from fixation to fixation."""
        position = trial.locations[0]
        parts = []
        for index, n_samples in enumerate(trial.fixation_samples):
            parts.append(position + np.cumsum(self._velocities('fixation', n_samples, rng), axis=0))
            position = parts[-1][-1]

            if index < len(trial.saccade_samples):
                parts.append(
                    position + self._saccade(
                        trial.saccade_samples[index], trial.locations[index + 1] - position, rng,
                    ),
                )
                position = parts[-1][-1]

        return np.concatenate(parts)

    def _velocities(  # pragma: tensorflow cover
            self,
            network: str,
            n_samples: int,
            rng: np.random.Generator,
    ) -> np.ndarray:
        """Return the velocities of one event, from as many concatenated windows as it needs."""
        window = NETWORKS[network][0]
        latent = rng.standard_normal((math.ceil(n_samples / window), LATENT_SIZE))
        return self._windows(network, latent).reshape(-1, 2)[:n_samples]

    def _windows(self, network: str, latent: np.ndarray) -> np.ndarray:  # pragma: tensorflow cover
        """Return the windows of velocities the network generates from the latent vectors."""
        networks = self.networks or {}
        windows = networks[network](latent.astype(np.float32), training=False).numpy()
        return windows.astype(float)

    def _saccade(  # pragma: tensorflow cover
            self,
            n_samples: int,
            target: np.ndarray,
            rng: np.random.Generator,
    ) -> np.ndarray:
        """Return the path of a saccade from the origin, turned towards the target."""
        n_windows = math.ceil(n_samples / NETWORKS['saccade'][0])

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


def _turned(path: np.ndarray, target: np.ndarray) -> np.ndarray:  # pragma: tensorflow cover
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


def _cache_directory() -> Path:  # pragma: tensorflow cover
    """Return the user's cache directory, as the XDG specification, Windows and macOS define it."""
    if os.environ.get('XDG_CACHE_HOME'):
        return Path(os.environ['XDG_CACHE_HOME'])
    if sys.platform == 'win32' and os.environ.get('LOCALAPPDATA'):
        return Path(os.environ['LOCALAPPDATA'])
    if sys.platform == 'darwin':
        return Path.home() / 'Library' / 'Caches'
    return Path.home() / '.cache'


def _import_tensorflow(generator: str) -> Any:
    """Import TensorFlow from the ``tensorflow`` extra, naming the generator in the error.

    The extra installs nothing on Python 3.14 or newer, so naming it there would not help.
    """
    if sys.version_info >= (3, 14):
        raise ImportError(
            f'{_prefix(generator)}the tensorflow extra does not install TensorFlow on Python 3.14 '
            'or newer yet, so the generator needs Python 3.13 or older',
        )

    try:  # pragma: tensorflow cover
        return import_optional_dependency('tensorflow', 'tensorflow')
    except ImportError as error:  # pragma: tensorflow cover
        raise ImportError(f'{_prefix(generator)}{error}') from error


def _build_network(tensorflow: Any, window: int) -> Any:  # pragma: tensorflow cover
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


def _assign_weights(  # pragma: tensorflow cover
        tensorflow: Any,
        network: Any,
        prefix: Path,
        generator: str,
) -> None:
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
                    f'{_prefix(generator)}the checkpoint {prefix} is missing the variable '
                    f'{key}, so it does not fit the network',
                )

            value = reader.get_tensor(key)
            if value.shape != tuple(variable.shape):
                raise ValueError(
                    f'{_prefix(generator)}the variable {key} of the checkpoint {prefix} has '
                    f'the shape {value.shape}, but the network needs {tuple(variable.shape)}',
                )
            values.append((variable, value))

    for variable, value in values:
        variable.assign(value)
