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
"""Provides the capability declaration of sample generators."""
from __future__ import annotations

import dataclasses
import enum
from collections.abc import Iterable
from typing import Any

from pymovements.synthetic._utils import check_positive


class SignalRepresentation(enum.Enum):
    """The signal a sample generator emits.

    Attributes
    ----------
    POSITION: SignalRepresentation
        A gaze location per sample, in the ``position`` or ``pixel`` column.
    VELOCITY_NORM: SignalRepresentation
        The norm of the velocity per sample, without a direction, in the ``velocity_norm``
        column. It cannot be integrated into positions, since that would invent a direction the
        generator never produced.

    Examples
    --------
    >>> import pymovements as pm
    >>> pm.synthetic.SignalRepresentation.VELOCITY_NORM.value
    'velocity_norm'
    """  # noqa: DOC605

    # The members are typed in the docstring, since an untyped attribute makes napoleon add its
    # type aliases to autodoc's, which breaks the signatures of later pages (Sphinx 9.2).
    POSITION = 'position'
    VELOCITY_NORM = 'velocity_norm'


@dataclasses.dataclass(frozen=True)
class SampleGeneratorCapabilities:
    """What a sample generator can render, declared so that a call it cannot serve is rejected.

    The declaration describes the generator class, not one instance, and is kept apart from the
    hyperparameters. Collections may be passed as any iterable and are stored as frozensets.

    Attributes
    ----------
    representation: SignalRepresentation
        The signal the generator emits.
    event_types: frozenset[str]
        The names of the event types the generator renders. Must not be empty.
    sampling_rates: frozenset[float] | None
        The sampling rates in Hz the generator supports, or ``None`` for any rate.
        (default: None)
    gaps: bool
        Whether the events may leave time between the end of one event and the onset of the
        next. (default: True)

    Raises
    ------
    TypeError
        If a value has the wrong type, such as a single name or rate instead of a collection.
    ValueError
        If ``event_types`` or ``sampling_rates`` is empty, or a rate is not finite and greater
        than zero.

    Examples
    --------
    >>> import pymovements as pm
    >>> capabilities = pm.synthetic.SampleGeneratorCapabilities(
    ...     representation=pm.synthetic.SignalRepresentation.POSITION,
    ...     event_types=('fixation', 'saccade'),
    ...     sampling_rates=(1000,),
    ... )
    >>> capabilities.sampling_rates
    frozenset({1000.0})
    >>> sorted(capabilities.event_types)
    ['fixation', 'saccade']
    """

    representation: SignalRepresentation
    event_types: frozenset[str]
    sampling_rates: frozenset[float] | None = None
    gaps: bool = True

    def __post_init__(self) -> None:
        """Check the declaration and store its collections as frozensets."""
        if not isinstance(self.representation, SignalRepresentation):
            raise TypeError(
                'representation must be a SignalRepresentation but is of type '
                f'{type(self.representation).__name__}: {self.representation!r}',
            )

        event_types = _collection(self.event_types, 'event_types', 'names')
        for event_type in event_types:
            if not isinstance(event_type, str):
                raise TypeError(
                    'event_types must contain only names but contains '
                    f'{type(event_type).__name__}: {event_type!r}',
                )
        if not event_types:
            raise ValueError('event_types must not be empty')
        object.__setattr__(self, 'event_types', event_types)

        if self.sampling_rates is not None:
            rates = _collection(self.sampling_rates, 'sampling_rates', 'numbers or None')
            if not rates:
                raise ValueError(
                    'sampling_rates must not be empty, pass None to allow any sampling rate',
                )
            object.__setattr__(
                self,
                'sampling_rates',
                frozenset(check_positive(rate, 'a rate in sampling_rates') for rate in rates),
            )

        if not isinstance(self.gaps, bool):
            raise TypeError(
                f'gaps must be a bool but is of type {type(self.gaps).__name__}: {self.gaps!r}',
            )


def _collection(value: Any, name: str, content: str) -> frozenset[Any]:
    """Return the values as a frozenset, rejecting a single string or a non-iterable."""
    if isinstance(value, str) or not isinstance(value, Iterable):
        raise TypeError(
            f'{name} must be a collection of {content} but is of type '
            f'{type(value).__name__}: {value!r}',
        )

    return frozenset(value)
