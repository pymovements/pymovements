# Copyright (c) 2023-2026 The pymovements Project Authors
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
"""Provide shared fixtures for gaze tests."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import polars as pl
import pytest

from pymovements import Events
from pymovements import Experiment
from pymovements import EyeTracker
from pymovements import Gaze
from pymovements import Screen
from pymovements._utils.time import time_column_to_duration_us


@pytest.fixture(name='gaze_all', scope='function')
def fixture_gaze_all():
    """Create a Gaze object with all components and experiment."""
    samples = pl.DataFrame(
        {
            'x': [0, 1, 2, 3],
            'y': [1, 1, 0, 0],
            'pixel': [[260, 150], [270, 120], [271, 122], [240, 22]],
            'trial_id': [0, 1, 1, 2],
        },
        schema={
            'x': pl.Float64,
            'y': pl.Float64,
            'pixel': list,
            'trial_id': pl.Int8,
        },
    )
    return Gaze(
        samples=samples,
        experiment=Experiment(
            screen=Screen(
                width_px=1280,
                height_px=1024,
                width_cm=38.0,
                height_cm=30.0,
                distance_cm=68.0,
                origin='upper left',
            ),
            eyetracker=EyeTracker(
                sampling_rate=1000.0,
                left=None,
                right=None,
                model='MyModel',
                version=None,
                vendor=None,
                mount=None,
            ),
        ),
        position_columns=['x', 'y'],
        events=Events(
            pl.DataFrame(
                {
                    'name': ['fixation', 'fixation', 'saccade', 'fixation'],
                    'onset': [0, 1, 2, 3],
                    'duration': [1, 1, 1, 1],
                    'trial_id': [0, 1, 1, 2],
                },
            ),
        ),
    )


@pytest.fixture(name='gaze_minimal', scope='function')
def fixture_gaze_minimal():
    """Create a minimal Gaze object without experiment."""
    samples = pl.DataFrame(
        {'x': [0.0, 1.0, 2.0], 'y': [0.0, 1.0, 2.0], 'trial': [1, 1, 2]},
    )
    events = Events(
        pl.DataFrame(
            {
                'name': ['saccade', 'saccade', 'fixation'],
                'onset': [0, 10, 20],
                'duration': [10, 10, 10],
            },
        ),
    )
    return Gaze(
        samples=samples,
        events=events,
        pixel_columns=['x', 'y'],
        trial_columns='trial',
    )


@pytest.fixture(name='make_unvalidated_gaze', scope='function')
def fixture_make_unvalidated_gaze() -> Callable[..., Gaze]:
    """Return a factory that creates Gaze objects bypassing __init__ validation.

    The factory constructs the Gaze via ``Gaze.__new__``, so invalid states which
    the constructor would reject (e.g. declared trial columns missing from the
    sample schema) can be created for testing validation checks.

    A numeric ``time`` column is interpreted as milliseconds and converted to
    ``Duration('us')`` to mirror real Gaze construction, unless ``convert_time``
    is False. The gaze gets an empty ``Events()``, as ``Gaze.__init__`` does, and
    no messages, calibrations or validations.

    Returns
    -------
    Callable[..., Gaze]
        Function that takes samples, trial_columns, experiment, convert_time and
        metadata and returns a Gaze.

    """
    def _make_unvalidated_gaze(
            samples: pl.DataFrame,
            trial_columns: list[str] | None = None,
            experiment: Experiment | None = None,
            convert_time: bool = True,
            metadata: dict[str, Any] | None = None,
    ) -> Gaze:
        if convert_time and 'time' in samples.columns and samples['time'].dtype.is_numeric():
            samples = time_column_to_duration_us(samples)
        gaze = Gaze.__new__(Gaze)
        gaze.samples = samples
        gaze.trial_columns = trial_columns
        gaze.experiment = experiment
        gaze.n_components = None
        gaze.events = Events()
        gaze.metadata = {} if metadata is None else metadata
        gaze.messages = None
        gaze.calibrations = None
        gaze.validations = None
        gaze._metadata = None
        return gaze
    return _make_unvalidated_gaze
