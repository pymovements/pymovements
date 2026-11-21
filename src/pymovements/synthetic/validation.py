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
"""Provides the checks of a call against the capabilities a sample generator declares."""
from __future__ import annotations

from typing import Any

import polars as pl

from pymovements.events.events import Events
from pymovements.synthetic._utils import _prefix
from pymovements.synthetic._utils import ordered_frame
from pymovements.synthetic._utils import previous_end
from pymovements.synthetic.capabilities import SampleGeneratorCapabilities


class InputContractError(ValueError):
    """Raised when a call asks a sample generator for something it does not declare.

    Examples are events of a type the generator does not render, events it cannot place in time,
    or a sampling rate it does not support. It is a ``ValueError``, so code that catches one
    catches both.

    Examples
    --------
    >>> import pymovements as pm
    >>> try:
    ...     pm.synthetic.GANSampleGenerator(sampling_rate=500)
    ... except ValueError as error:
    ...     print(type(error).__name__)
    InputContractError
    """


def check_events(
        events: Any,
        capabilities: SampleGeneratorCapabilities,
        *,
        generator: str | None = None,
) -> None:
    """Reject events the generator cannot render, before it sees them.

    The checks run in a fixed order, so that a call with several problems always names the same
    one: the type, the event types, the durations, then whether the events can be placed in time.
    Events of zero duration select no samples, so the order of the events is read without them.

    Parameters
    ----------
    events: Any
        The events of the call.
    capabilities: SampleGeneratorCapabilities
        What the generator declares.
    generator: str | None
        The name of the generator, for the messages. (default: None)

    Raises
    ------
    TypeError
        If ``events`` is not an ``Events`` object.
    InputContractError
        If the events have a type the generator does not declare, a null or negative duration,
        only durations of zero, in all or in one trial, trial columns named like ``Gaze``
        columns, a null onset, overlaps within a trial, or gaps the generator does not declare,
        or if they are empty.
    """
    if not isinstance(events, Events):
        raise TypeError(
            f'{_prefix(generator)}the events to condition on must be of type Events, but '
            f'got {type(events).__name__}',
        )

    supported = capabilities.event_types
    unknown = sorted(set(events.frame['name'].to_list()) - supported, key=str)
    if unknown:
        raise InputContractError(
            f'{_prefix(generator)}the event types {unknown} cannot be rendered. '
            f'Supported event types are: {sorted(supported)}',
        )

    _check_durations(events, generator)

    trial_columns = events.trial_columns or []

    gaze_columns = {'position', 'pixel', 'velocity', 'acceleration', 'distance'}
    reserved = sorted(gaze_columns & set(trial_columns))
    if reserved:
        raise InputContractError(
            f'{_prefix(generator)}the trial columns {reserved} have the names of Gaze columns; '
            'rename them',
        )

    unplaced = events.frame.filter(pl.col('onset').is_null())
    if unplaced.height:
        raise InputContractError(
            f"{_prefix(generator)}a {unplaced['name'][0]} has no known onset, so it cannot "
            'be placed in time; set its onset or drop it',
        )

    rendered = events.clone()
    rendered.frame = rendered.frame.filter(pl.col('duration') > pl.duration(microseconds=0))
    frame = ordered_frame(rendered, generator=generator, error=InputContractError)

    if not capabilities.gaps:
        gaps = frame.with_columns(previous_end=previous_end(trial_columns)).filter(
            pl.col('onset') > pl.col('previous_end'),
        )
        if gaps.height:
            first = gaps.with_columns(
                pl.col('onset', 'previous_end').dt.total_milliseconds(fractional=True),
            ).row(0, named=True)
            raise InputContractError(
                f"{_prefix(generator)}events leave a gap from "
                f"{first['previous_end']} ms to {first['onset']} ms "
                f"before a {first['name']}; fill it first, for example with "
                'pymovements.synthetic.bridge_gaps',
            )

    if events.frame.is_empty():
        raise InputContractError(
            f'{_prefix(generator)}events are empty, so there is nothing to generate samples for',
        )


def _check_durations(events: Events, generator: str | None) -> None:
    """Reject an unknown or negative duration, and events that would all go missing.

    Without a duration, the end of an event, and so the time after it, is unknown. An event of
    zero duration selects no samples, so a trial whose events all have one would vanish from the
    output, and so would events that all have one.
    """
    unknown_end = events.frame.filter(pl.col('duration').is_null())
    if unknown_end.height:
        first = unknown_end.with_columns(
            pl.col('onset').dt.total_milliseconds(fractional=True),
        ).row(0, named=True)
        raise InputContractError(
            f"{_prefix(generator)}a {first['name']} at {first['onset']} ms has no known "
            'duration, so the time after it cannot be generated; set its duration or drop it',
        )

    negative = events.frame.filter(pl.col('duration') < pl.duration(microseconds=0))
    if negative.height:
        first = negative.with_columns(
            pl.col('onset', 'duration').dt.total_milliseconds(fractional=True),
        ).row(0, named=True)
        raise InputContractError(
            f"{_prefix(generator)}a {first['name']} at {first['onset']} ms has a "
            f"negative duration of {first['duration']} ms; correct its duration or drop it",
        )

    has_duration = pl.col('duration') > pl.duration(microseconds=0)
    if events.trial_columns:
        skipped = events.frame.group_by(events.trial_columns, maintain_order=True).agg(
            has_duration.any().alias('has_duration'),
        ).filter(~pl.col('has_duration'))
        if skipped.height:
            trial = skipped.drop('has_duration').row(0, named=True)
            raise InputContractError(
                f'{_prefix(generator)}all events of the trial {trial} have a duration of zero, '
                'so there is nothing to generate samples for; drop the trial',
            )

    if not events.frame.is_empty() and not events.frame.select(has_duration.any()).item():
        raise InputContractError(
            f'{_prefix(generator)}all events have a duration of zero, so there is nothing to '
            'generate samples for',
        )
