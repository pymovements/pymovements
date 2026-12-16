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
"""Test the event boundary contract across detectors on shared synthetic signals.

Every detector returns events whose samples are those with ``onset <= time < end``, where the
end lies half a sampling interval before ``onset + duration``. The tests here pin what follows
from that contract when detectors run on the same signal: an I-DT fixation never exceeds the
dispersion threshold, fixations and the unclassified intervals of ``fill`` tile the timeline
without overlap or gap, and so do fixations combined with blink events. The detectors are
independent of each other, so a stationary look beyond the screen edge is a fixation and an
out-of-screen event at once.
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import polars as pl
import pytest

from pymovements import Events
from pymovements.events import blink
from pymovements.events import fill
from pymovements.events import idt
from pymovements.events import ihmm
from pymovements.events import ivt
from pymovements.events import microsaccades
from pymovements.events import out_of_screen

# Sampling rates by the grid spacing they produce in milliseconds.
GRIDS = {'1ms': 1000, '2ms': 500, '10ms': 100}

SCREEN_PX = (1920, 1080)
PX_PER_DEG = 40
VELOCITY_THRESHOLD = 20.0
MINIMUM_DURATION = 50

# A segment holds its kind, its duration in milliseconds and its position in degrees. A fixation
# jitters around its position, a saccade moves from the previous position to its own, a blink
# loses every signal, and an off-screen look parks the gaze outside the screen with a valid
# pupil. Durations are multiples of 10 ms, so every grid holds a whole number of samples.
FIXATIONS_AND_SACCADES = [
    ('fixation', 200, (0.0, 0.0)),
    ('saccade', 30, (6.0, 0.0)),
    ('fixation', 150, (6.0, 0.0)),
    ('saccade', 40, (-4.0, 3.0)),
    ('fixation', 300, (-4.0, 3.0)),
    ('saccade', 20, (2.0, -5.0)),
    ('fixation', 120, (2.0, -5.0)),
    ('saccade', 30, (0.0, 0.0)),
]
WITH_BLINKS = [
    ('fixation', 200, (0.0, 0.0)),
    ('blink', 80, None),
    ('fixation', 150, (0.0, 0.0)),
    ('saccade', 30, (6.0, 0.0)),
    ('fixation', 300, (6.0, 0.0)),
    ('blink', 120, None),
    ('saccade', 20, (2.0, -5.0)),
    ('fixation', 120, (2.0, -5.0)),
]
WITH_OFF_SCREEN_LOOKS = [
    ('fixation', 200, (0.0, 0.0)),
    ('saccade', 40, (-40.0, 3.0)),
    ('off_screen', 100, (-40.0, 3.0)),
    ('saccade', 40, (-4.0, 3.0)),
    ('fixation', 300, (-4.0, 3.0)),
    ('saccade', 20, (2.0, -5.0)),
    ('fixation', 120, (2.0, -5.0)),
    ('saccade', 40, (30.0, 40.0)),
    ('off_screen', 60, (30.0, 40.0)),
]


def build_signal(layout, sampling_rate, seed=0):
    """Return the time, kind, position, velocity, pupil and pixel arrays of a layout on a grid."""
    rng = np.random.default_rng(seed)
    kind_runs, position_runs, velocity_runs, pupil_runs = [], [], [], []
    previous = np.array(next(target for _, _, target in layout if target is not None))
    for kind, duration_ms, target in layout:
        n_samples = round(duration_ms * sampling_rate / 1000)
        if kind == 'fixation':
            # A slow drift of 1.5 deg/s under a jitter of 0.1 deg: the 300 ms fixation spans
            # 0.45 deg, within a dispersion threshold of 1 and beyond one of 0.5.
            drift = np.arange(n_samples)[:, np.newaxis] * (1000 / sampling_rate) * (0.0015, 0.0)
            position = np.array(target) + drift + rng.uniform(-0.1, 0.1, size=(n_samples, 2))
            velocity = rng.uniform(0, 5, size=(n_samples, 2))
            pupil = np.full(n_samples, 1000.0)
        elif kind == 'saccade':
            progress = np.linspace(0, 1, n_samples, endpoint=False)[:, np.newaxis]
            position = previous + (np.array(target) - previous) * progress
            velocity = np.full((n_samples, 2), 300.0)
            pupil = np.full(n_samples, 1000.0)
        elif kind == 'blink':
            position = np.full((n_samples, 2), np.nan)
            velocity = np.full((n_samples, 2), np.nan)
            pupil = np.full(n_samples, np.nan)
        else:
            position = np.tile(np.array(target), (n_samples, 1))
            velocity = np.zeros((n_samples, 2))
            pupil = np.full(n_samples, 1000.0)
        kind_runs.append(np.full(n_samples, kind))
        position_runs.append(position)
        velocity_runs.append(velocity)
        pupil_runs.append(pupil)
        if target is not None:
            previous = np.array(target)

    position = np.concatenate(position_runs)
    return {
        'time': np.arange(len(position)) * (1000 / sampling_rate),
        'kind': np.concatenate(kind_runs),
        'position': position,
        'velocity': np.concatenate(velocity_runs),
        'pupil': np.concatenate(pupil_runs),
        'pixel': position * PX_PER_DEG + np.array(SCREEN_PX) / 2,
    }


def selection_bounds_us(events, sampling_rate):
    """Return the onset and the exclusive end of every event's sample selection in microseconds.

    The end lies half a sampling interval before ``onset + duration``.
    """
    onsets = events.frame['onset'].dt.total_microseconds().to_numpy()
    durations = events.frame['duration'].dt.total_microseconds().to_numpy()
    half_interval = round(1_000_000 / sampling_rate) / 2
    return onsets, onsets + durations - half_interval


def sample_masks(events, time_ms, sampling_rate):
    """Return for every event the boolean mask of the samples it selects."""
    onsets, ends = selection_bounds_us(events, sampling_rate)
    time_us = time_ms * 1000
    return [(time_us >= onset) & (time_us < end) for onset, end in zip(onsets, ends)]


def events_per_sample(events, time_ms, sampling_rate):
    """Return for every sample the number of events selecting it."""
    masks = sample_masks(events, time_ms, sampling_rate)
    return np.sum(masks, axis=0) if masks else np.zeros(len(time_ms), dtype=int)


def dispersion(positions):
    """Return the sum of the x and y ranges of the positions."""
    return float(np.sum(np.max(positions, axis=0) - np.min(positions, axis=0)))


def combine(parts, sampling_rate):
    """Return one Events holding the events of every part."""
    return Events(pl.concat([part.frame for part in parts]), sampling_rate=sampling_rate)


@pytest.mark.parametrize(
    ('sampling_rate', 'dispersion_threshold'),
    [
        pytest.param(sampling_rate, dispersion_threshold, id=f'{grid}-{dispersion_threshold}')
        for grid, sampling_rate in GRIDS.items()
        for dispersion_threshold in (1.0, 0.5)
    ],
)
class TestIdtFixationsStayWithinDispersionThreshold:

    def test_every_fixation_is_within_the_threshold(self, sampling_rate, dispersion_threshold):
        signal = build_signal(FIXATIONS_AND_SACCADES, sampling_rate)

        fixations = idt(
            signal['position'], signal['time'],
            minimum_duration=MINIMUM_DURATION, dispersion_threshold=dispersion_threshold,
            sampling_rate=sampling_rate,
        )

        # The jitter splits some fixations, so at least one per fixation segment comes back.
        assert len(fixations) >= 4
        dispersions = [
            dispersion(signal['position'][mask])
            for mask in sample_masks(fixations, signal['time'], sampling_rate)
        ]
        assert all(value <= dispersion_threshold for value in dispersions), dispersions


@pytest.mark.parametrize(
    'sampling_rate',
    [pytest.param(sampling_rate, id=grid) for grid, sampling_rate in GRIDS.items()],
)
class TestIvtAndFillTileTheTimeline:

    def test_every_sample_belongs_to_exactly_one_event(self, sampling_rate):
        signal = build_signal(FIXATIONS_AND_SACCADES, sampling_rate)

        fixations = ivt(
            signal['velocity'], signal['time'],
            minimum_duration=MINIMUM_DURATION, velocity_threshold=VELOCITY_THRESHOLD,
            sampling_rate=sampling_rate,
        )
        unclassified = fill(fixations, signal['time'], sampling_rate=sampling_rate)
        events = combine([fixations, unclassified], sampling_rate)

        assert len(fixations) == 4
        assert len(unclassified) == 4
        counts = events_per_sample(events, signal['time'], sampling_rate)
        assert counts.tolist() == [1] * len(signal['time'])


@pytest.mark.parametrize(
    ('fixation_detector', 'layout', 'sampling_rate'),
    [
        pytest.param(
            fixation_detector, layout, sampling_rate,
            id=f'{fixation_detector.__name__}-{trackloss}-{grid}',
        )
        for fixation_detector in (ivt, idt)
        for trackloss, layout in (('blink', WITH_BLINKS), ('off_screen', WITH_OFF_SCREEN_LOOKS))
        for grid, sampling_rate in GRIDS.items()
    ],
)
class TestTracklossAndFixationsCoverTheTimeline:

    def test_only_fixations_and_out_of_screen_events_overlap(
            self, fixation_detector, layout, sampling_rate,
    ):
        signal = build_signal(layout, sampling_rate)

        blinks = blink(signal['pupil'], timesteps=signal['time'], sampling_rate=sampling_rate)
        off_screen = out_of_screen(
            signal['pixel'], timesteps=signal['time'],
            x_max=SCREEN_PX[0], y_max=SCREEN_PX[1], sampling_rate=sampling_rate,
        )
        if fixation_detector is ivt:
            fixations = ivt(
                signal['velocity'], signal['time'],
                minimum_duration=MINIMUM_DURATION, velocity_threshold=VELOCITY_THRESHOLD,
                sampling_rate=sampling_rate,
            )
        else:
            fixations = idt(
                signal['position'], signal['time'],
                minimum_duration=MINIMUM_DURATION, sampling_rate=sampling_rate,
            )
        classified = combine([blinks, off_screen, fixations], sampling_rate)
        unclassified = fill(classified, signal['time'], sampling_rate=sampling_rate)
        events = combine([classified, unclassified], sampling_rate)

        assert len(blinks) + len(off_screen) == 2
        assert len(fixations) >= 3
        counts = events_per_sample(events, signal['time'], sampling_rate)
        in_fixation = events_per_sample(fixations, signal['time'], sampling_rate) == 1
        in_off_screen = events_per_sample(off_screen, signal['time'], sampling_rate) == 1
        in_both = in_fixation & in_off_screen
        # No detector consults the events of another: every sample of a stationary off-screen
        # look belongs to a fixation and to an out_of_screen event. Every other sample belongs
        # to exactly one event.
        assert counts.tolist() == (1 + in_both).tolist()
        assert in_both[signal['kind'] == 'off_screen'].all()


# Runs of event samples in milliseconds, separated by 100 ms of non-event samples. The runs
# shorter than the minimum duration of 100 ms are dropped, the others come back whole.
EVENT_RUNS_MS = [40, 120, 70, 200, 90]
GAP_MS = 100
MINIMUM_DURATION_MS = 100
EXPECTED_DURATIONS = [timedelta(milliseconds=120), timedelta(milliseconds=200)]


def event_run_mask(sampling_rate):
    """Return the time grid and the boolean mask of the event samples of the runs."""
    runs = []
    for run_ms in EVENT_RUNS_MS:
        runs.append(np.zeros(round(GAP_MS * sampling_rate / 1000), dtype=bool))
        runs.append(np.ones(round(run_ms * sampling_rate / 1000), dtype=bool))
    runs.append(np.zeros(round(GAP_MS * sampling_rate / 1000), dtype=bool))
    mask = np.concatenate(runs)
    return np.arange(len(mask)) * (1000 / sampling_rate), mask


def _ivt_input(time, mask):
    return {
        'velocities': np.where(mask[:, np.newaxis], 0.0, 100.0).repeat(2, axis=1),
        'timesteps': time,
        'velocity_threshold': VELOCITY_THRESHOLD,
    }


def _idt_input(time, mask):
    # Non-event samples alternate between two far corners, so no window holding one of them
    # stays within the threshold.
    corners = np.where((np.arange(len(mask)) % 2)[:, np.newaxis] == 0, 50.0, -50.0)
    positions = np.where(mask[:, np.newaxis], 0.0, corners).repeat(2, axis=1)
    return {'positions': positions, 'timesteps': time, 'dispersion_threshold': 1.0}


def _blink_input(time, mask):
    return {
        'pupil': np.where(mask, np.nan, 1000.0),
        'timesteps': time,
        'maximum_duration': None,
    }


def _fill_input(time, mask):
    # The non-event runs are the existing events, the event runs are left for fill.
    starts = np.flatnonzero(np.diff(np.concatenate([[True], mask])) & ~mask)
    ends = np.flatnonzero(np.diff(np.concatenate([mask, [True]])) & ~mask)
    interval = 1000 / sampling_rate_of(time)
    return {
        'events': Events(
            onsets=time[starts], durations=time[ends] - time[starts] + interval,
        ),
        'timesteps': time,
    }


def _microsaccades_input(time, mask):
    return {
        'velocities': np.where(mask[:, np.newaxis], 100.0, 0.0).repeat(2, axis=1),
        'timesteps': time,
        'threshold': (1.0, 1.0),
    }


def _ihmm_input(time, mask):
    return {
        'velocities': np.where(mask[:, np.newaxis], 0.0, 10.0).repeat(2, axis=1),
        'timesteps': time,
        'mu': [0, 10],
        'sigma': [1, 1],
        'init_state': [0.5, 0.5],
        'transition_probabilities': [[0.5, 0.5], [0.5, 0.5]],
    }


def sampling_rate_of(time):
    """Return the sampling rate of a regular time grid in milliseconds."""
    return 1000 / (time[1] - time[0])


@pytest.mark.parametrize(
    ('detector', 'build_input', 'sampling_rate'),
    [
        pytest.param(detector, build_input, sampling_rate, id=f'{detector.__name__}-{grid}')
        for detector, build_input in (
            (ivt, _ivt_input),
            (idt, _idt_input),
            (blink, _blink_input),
            (fill, _fill_input),
            (microsaccades, _microsaccades_input),
            (ihmm, _ihmm_input),
        )
        for grid, sampling_rate in GRIDS.items()
    ],
)
class TestMinimumDurationHoldsOnEveryGrid:

    def test_only_runs_reaching_the_minimum_duration_come_back(
            self, detector, build_input, sampling_rate,
    ):
        time, mask = event_run_mask(sampling_rate)

        events = detector(
            **build_input(time, mask),
            minimum_duration=MINIMUM_DURATION_MS, sampling_rate=sampling_rate,
        )

        assert events.frame['duration'].to_list() == EXPECTED_DURATIONS
