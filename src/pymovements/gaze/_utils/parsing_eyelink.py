# Copyright (c) 2025-2027 The pymovements Project Authors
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
"""EyeLink parsing module.

This module provides a dedicated namespace for EyeLink-specific parsing logic.
"""
from __future__ import annotations

__all__ = [
    'parse_eyelink',
]

import calendar
import datetime
import io
import re

import warnings
from collections import defaultdict
from collections.abc import Sequence

from pathlib import Path
from typing import IO, Any
from typing import Literal

import polars as pl

from pymovements.gaze._utils.parsing import check_nan
from pymovements.gaze._utils.parsing import compile_patterns
from pymovements.gaze._utils.parsing import get_pattern_keys
from pymovements.gaze._utils.parsing import metadata_pattern_keys


# Define separate regex patterns for monocular and binocular cases
EYE_TRACKING_SAMPLE_MONOCULAR = (
    r'(?P<time>(\d+[.]?\d*))\s+'
    r'(?P<x_pix>[-]?\d*[.]\d*|\.)?\s*'
    r'(?P<y_pix>[-]?\d*[.]\d*|\.)?\s*'
    r'(?P<pupil>\d*[.]\d*|\.)?\s*'
    r'(?P<dummy>\d*[.]\d*|\.)?\s*'
    r'(?P<flags>[A-Za-z.]{3,5})?\s*'
)

EYE_TRACKING_SAMPLE_BINOCULAR = (
    r'(?P<time>(\d+[.]?\d*))\s+'
    r'(?P<x_pix_left>[-]?\d*[.]\d*|\.)?\s*'
    r'(?P<y_pix_left>[-]?\d*[.]\d*|\.)?\s*'
    r'(?P<pupil_left>\d*[.]\d*|\.)?\s*'
    r'(?P<x_pix_right>[-]?\d*[.]\d*|\.)?\s*'
    r'(?P<y_pix_right>[-]?\d*[.]\d*|\.)?\s*'
    r'(?P<pupil_right>\d*[.]\d*|\.)?\s*'
    r'(?P<dummy>\d*[.]\d*|\.)?\s*'
    r'(?P<flags>[A-Za-z.]{3,5})?\s*'
)

EYELINK_META_REGEXES = [
    r'\*\*\s+VERSION:\s+(?P<version_1>.*)\s+',
    (
        r'\*\*\s+DATE:\s+(?P<weekday>[A-Z,a-z]+)\s+(?P<month>[A-Z,a-z]+)'
        r'\s+(?P<day>\d\d?)\s+(?P<time>\d\d:\d\d:\d\d)\s+(?P<year>\d{4})\s*'
    ),
    r'\*\*\s+(?P<version_2>EYELINK.*)',
    r'\*\*\s+RECORDED\s+BY\s+(?P<recorded_by>.*)',
    r'MSG\s+\d+[.]?\d*\s+DISPLAY_COORDS\s*=?\s*(?P<DISPLAY_COORDS>.*)',
    r'PUPIL\s+(?P<pupil_data_type>(AREA|DIAMETER))\s*',
    r'MSG\s+\d+[.]?\d*\s+ELCLCFG\s+(?P<mount_configuration>.*)',
]

VALIDATION_REGEX = (
    r'MSG\s+(?P<timestamp>\d+[.]?\d*)\s+!CAL\s+VALIDATION\s+HV'
    r'(?P<num_points>\d\d?).*'
    r'(?P<tracked_eye>LEFT|RIGHT)\s+'
    r'(?P<error>(?:(?P<grade>GOOD|FAIR|POOR)\s+)?\D*)\s+'
    r'(?P<validation_score_avg>\d+\.\d+)\s+avg\.\s+'
    r'(?P<validation_score_max>\d+\.\d+)\s+max'
)

VALIDATION_ABORTED_REGEX = (
    r'MSG\s+(?P<timestamp>\d+[.]?\d*)\s+!CAL\s+VALIDATION\s+'
    r'(?P<tracked_eye>L|R)\s+ABORTED\b'
)

FIXATION_START_REGEX = r'SFIX\s+(?P<eye>R|L)\s+(?P<timestamp>(\d+[.]?\d*))\s*'
FIXATION_STOP_REGEX = (
    r'EFIX\s+(?P<eye>R|L)\s+(?P<timestamp_start>(\d+[.]?\d*))\s+'
    r'(?P<timestamp_end>(\d+[.]?\d*))\s+(?P<duration_ms>(\d+[.]?\d*))\s+'
    r'(?P<avg_x_pix>(\d+[.]?\d*))\s+(?P<avg_y_pix>(\d+[.]?\d*))\s+(?P<avg_pupil>(\d+[.]?\d*))\s*.*'
)
SACCADE_START_REGEX = r'SSACC\s+(?P<eye>R|L)\s+(?P<timestamp>(\d+[.]?\d*))\s*'
SACCADE_STOP_REGEX = (
    r'ESACC\s+(?P<eye>R|L)\s+(?P<timestamp_start>(\d+[.]?\d*))\s+'
    r'(?P<timestamp_end>(\d+[.]?\d*))\s+(?P<duration_ms>(\d+[.]?\d*))\s+'
    r'(?P<start_x_pix>(\d+[.]?\d*))\s+(?P<start_y_pix>(\d+[.]?\d*))\s+'
    r'(?P<end_x_pix>(\d+[.]?\d*))\s+(?P<end_y_pix>(\d+[.]?\d*))\s+'
    r'(?P<amplitude>(\d+[.]?\d*))\s+(?P<peak_velocity>(\d+[.]?\d*))\s*.*'
)
BLINK_START_REGEX = r'SBLINK\s+(?P<eye>R|L)\s+(?P<timestamp>(\d+[.]?\d*))\s*'
BLINK_STOP_REGEX = (
    r'EBLINK\s+(?P<eye>R|L)\s+(?P<timestamp_start>(\d+[.]?\d*))\s+'
    r'(?P<timestamp_end>(\d+[.]?\d*))\s+(?P<duration_ms>(\d+[.]?\d*))\s*'
)

EYELINK_EVENT_TYPES = ('fixation', 'saccade', 'blink')

CALIBRATION_TIMESTAMP_REGEX = r'MSG\s+(?P<timestamp>\d+[.]?\d*)\s+!CAL\s*\n'

CALIBRATION_REGEX = (
    r'(?:MSG\s+\d+[.]?\d*\s+)?'
    r'>+\s+CALIBRATION\s+\(HV(?P<num_points>\d\d?),'
    r'(?P<type>.*)\).*'
    r'(?P<tracked_eye>RIGHT|LEFT):\s+<{9}'
)

CALIBRATION_GRADE_REGEX = (
    r'MSG\s+(?P<timestamp>\d+[.]?\d*)\s+!CAL\s+CALIBRATION\s+HV'
    r'(?P<num_points>\d\d?).*'
    r'(?P<tracked_eye>LEFT|RIGHT)\s+'
    r'(?P<grade>GOOD|FAILED)\b'
)

RECORDING_CONFIG_REGEX = (
    r'MSG\s+(?P<timestamp>\d+[.]?\d*)\s+'
    r'RECCFG\s+(?P<tracking_mode>[A-Z,a-z]+)\s+'
    r'(?P<sampling_rate>\d+)\s+'
    r'(?P<file_sample_filter>0|1|2)\s+'
    r'(?P<link_sample_filter>0|1|2)\s+'
    r'((?P<file_event_filter>0|1|2)\s+)?'
    r'((?P<link_event_filter>0|1|2)\s+)?'
    r'(?P<tracked_eye>LR|[LR])?\s*'
)

# Resolution (GAZE_COORDS) pattern used to extract screen coordinates
GAZE_COORDS_REGEX = (
    r'MSG\s+\d+[.]?\d*\s+GAZE_COORDS\s*=?\s*(?P<resolution>.*)'
)

# Regex to match SAMPLES lines and capture which eyes are present (LEFT, RIGHT, LEFT RIGHT, LR)
SAMPLES_CONFIG_REGEX = (
    r'SAMPLES\s+GAZE\s+'
    r'(?P<tracked_eye>(?:LEFT\s+RIGHT|LEFT|RIGHT|LR|[LR]))'
    r'(?:\s+RATE\s+(?P<sampling_rate>\d+(?:\.\d+)?))?'
    r'(?:\s+TRACKING\s+(?P<tracking_method>\S+))?'
    r'(?:\s+FILTER\s+(?P<filter>\d+))?'
    r'(?:\s+(?P<input_flag>INPUT))?'
)
START_RECORDING_REGEX = (
    r'START\s+(?P<timestamp>(\d+[.]?\d*))\s+(RIGHT|LEFT)\s+(?P<types>.*)'
)
STOP_RECORDING_REGEX = (
    r'END\s+(?P<timestamp>(\d+[.]?\d*))\s+(?P<types>.*)\s+RES\s+'
    r'(?P<xres>[\d\.]*)\s+(?P<yres>[\d\.]*)\s*'
)

# General message format: MSG <timestamp> [offset] <content>
# The offset is a signed integer in ms, followed by at least one more token. The message refers to
# an event at timestamp - offset.
MSG_REGEX = (
    r'MSG\s+(?P<timestamp>\d+[.]?\d*)\s+'
    r'(?:(?P<offset>[-+]?\d+)\s+(?=\S))?'
    r'(?P<content>.*)'
)


def _match_regex(
        pattern: str | re.Pattern[str],
        line: str,
        flags: int = 0,
) -> re.Match[str] | None:
    """Match a parser regex, compiling string patterns on demand."""
    if isinstance(pattern, str):
        return re.compile(pattern, flags).match(line)
    return pattern.match(line)


def _search_regex(
        pattern: str | re.Pattern[str],
        line: str,
        flags: int = 0,
) -> re.Match[str] | None:
    """Search with a parser regex, compiling string patterns on demand."""
    if isinstance(pattern, str):
        return re.compile(pattern, flags).search(line)
    return pattern.search(line)


def _eyelink_meta_regexes() -> list[dict[str, re.Pattern[str]]]:
    """Return lazily compiled default EyeLink metadata regex dictionaries."""
    return [{'pattern': re.compile(regex)} for regex in EYELINK_META_REGEXES]


def _check_reccfg_key(
        recording_config: list[dict[str, Any]],
        key: str,
        astype: type | None = None,
) -> Any:
    """Check if the recording configs contain consistent values for the specified key and return it.

    Prints a warning if no recording config is found or if the value is inconsistent across entries.

    Parameters
    ----------
    recording_config: list[dict[str, Any]]
        List of dictionaries containing recording config details.
    key: str
        The key in the recording configs to check for consistency.
    astype: type | None
        The type to cast the value to.

    Returns
    -------
    Any
        The value of the specified key if available, otherwise None.
    """
    if not recording_config:
        warnings.warn('No recording configuration found.')
        return None

    # Extract values for the requested key but ignore entries where the key is missing
    raw_values = [d.get(key) for d in recording_config]
    non_none_values = [v for v in raw_values if v is not None]

    if not non_none_values:
        # The recording config exists but the specific key was never present.
        # Return None silently to avoid emitting unexpected warnings in callers.
        return None

    unique_values = set(non_none_values)
    if len(unique_values) != 1:
        # Try to present a sorted list of values for the warning, fall back if not comparable
        try:
            sorted_values: list = sorted(unique_values)
        except TypeError:
            sorted_values = list(unique_values)
        warnings.warn(f"Found inconsistent values for '{key}': {sorted_values}")
        return None

    value = unique_values.pop()
    if astype is not None:
        try:
            value = astype(value)
        except (TypeError, ValueError):
            # If casting fails, return None silently to avoid unexpected warnings.
            return None
    return value


def _check_samples_config_key(
        samples_config: list[dict[str, Any]],
        key: str,
        astype: type | None = None,
) -> Any:
    """Check if the sample configs contain consistent values for the specified key and return it.

    Prints a warning if no sample config is found or if the value is inconsistent across entries.

    Parameters
    ----------
    samples_config: list[dict[str, Any]]
        List of dictionaries containing sample config details.
    key: str
        The key in the recording configs to check for consistency.
    astype: type | None
        The type to cast the value to.

    Returns
    -------
    Any
        The value of the specified key if available, otherwise None.
    """
    if not samples_config:
        warnings.warn('No samples configuration found.')
        return None

    values = {d.get(key) for d in samples_config}
    if len(values) != 1:
        sorted_values: list = sorted(values)
        warnings.warn(f"Found inconsistent values for '{key}': {sorted_values}")
        return None

    value = values.pop()
    if astype is not None:
        value = astype(value)
    return value


def parse_eyelink_event_start(
        line: str,
        event_types: Sequence[str] = EYELINK_EVENT_TYPES,
) -> tuple[str, str, float] | None:
    """Check if the line contains the start of an event and return the event name, eye and time.

    Returns a tuple (event_name, eye, timestamp) where eye is 'left' or 'right'.
    Example: ('fixation', 'left', 100.0)
    Only the event types in ``event_types`` are matched.
    """
    if 'fixation' in event_types and (match := _match_regex(FIXATION_START_REGEX, line)):
        eye = match.group('eye').upper()
        eye_str = 'left' if eye == 'L' else 'right'
        return 'fixation', eye_str, float(match.group('timestamp'))
    if 'saccade' in event_types and (match := _match_regex(SACCADE_START_REGEX, line)):
        eye = match.group('eye').upper()
        eye_str = 'left' if eye == 'L' else 'right'
        return 'saccade', eye_str, float(match.group('timestamp'))
    if 'blink' in event_types and (match := _match_regex(BLINK_START_REGEX, line)):
        eye = match.group('eye').upper()
        eye_str = 'left' if eye == 'L' else 'right'
        return 'blink', eye_str, float(match.group('timestamp'))
    return None


def parse_eyelink_event_end(
        line: str,
        event_types: Sequence[str] = EYELINK_EVENT_TYPES,
) -> tuple[str, str, float, float, float] | None:
    """Check if the line contains the end of an event and return the event name, eye and times.

    Returns a tuple (event_name, eye, onset, offset, duration), with the duration as reported in
    the line. Example: ('fixation', 'left', 123.0, 130.0, 8.0)
    Only the event types in ``event_types`` are matched.
    """
    if 'fixation' in event_types and (match := _match_regex(FIXATION_STOP_REGEX, line)):
        eye = match.group('eye').upper()
        eye_str = 'left' if eye == 'L' else 'right'
        return (
            'fixation',
            eye_str,
            float(match.group('timestamp_start')),
            float(match.group('timestamp_end')),
            float(match.group('duration_ms')),
        )
    if 'saccade' in event_types and (match := _match_regex(SACCADE_STOP_REGEX, line)):
        eye = match.group('eye').upper()
        eye_str = 'left' if eye == 'L' else 'right'
        return (
            'saccade',
            eye_str,
            float(match.group('timestamp_start')),
            float(match.group('timestamp_end')),
            float(match.group('duration_ms')),
        )
    if 'blink' in event_types and (match := _match_regex(BLINK_STOP_REGEX, line)):
        eye = match.group('eye').upper()
        eye_str = 'left' if eye == 'L' else 'right'
        return (
            'blink',
            eye_str,
            float(match.group('timestamp_start')),
            float(match.group('timestamp_end')),
            float(match.group('duration_ms')),
        )
    return None


def _parse_message(line: str) -> tuple[str, tuple[float, str] | None]:
    """Split the timestamp offset off an EyeLink message line.

    Returns the line without the offset and the message as ``(time, content)``, with the time
    corrected by the offset. A line that is no message is returned unchanged with ``None``.
    """
    match = _match_regex(MSG_REGEX, line) if line.startswith('MSG') else None
    if match is None:
        return line, None
    offset = match.group('offset')
    stripped = line
    if offset is not None:
        stripped = line[:match.start('offset')] + line[match.start('content'):]
    return stripped, (float(match.group('timestamp')) - float(offset or 0), match.group('content'))


def _check_patterns(line: str, compiled_patterns: list[dict[str, Any]]) -> dict[str, Any]:
    """Check line against compiled patterns and return matched context."""
    context = {}
    for pattern_dict in compiled_patterns:
        if match := pattern_dict['pattern'].match(line):
            if 'value' in pattern_dict:
                context[pattern_dict['column']] = pattern_dict['value']
            else:
                context.update(match.groupdict())
    return context


def _match_events_with_context(
        event_starts: list[tuple[str, str, float]],
        event_ends: list[tuple[str, str, float, float, float]],
        context_timeline: dict[float, dict[str, Any]],
        additional_columns: set[str],
) -> list[dict[str, Any]]:
    """Match event starts and ends and build complete events using a stack per eye and type.

    This function pairs event start markers (SFIX/SSACC/SBLINK) with their corresponding
    end markers (EFIX/ESACC/EBLINK) using a stack-based approach. For each event type
    and eye, starts are pushed onto a stack and matched with ends by popping (LIFO).

    Parameters
    ----------
    event_starts : list[tuple[str, str, float]]
        List of event starts as tuples of (event_name, eye, timestamp).
    event_ends : list[tuple[str, str, float, float, float]]
        List of event ends as tuples of (event_name, eye, onset, offset, duration).
    context_timeline : dict[float, dict[str, Any]]
        Dictionary mapping timestamps to context dictionaries containing additional
        column values at that point in time.
    additional_columns : set[str]
        Set of additional column names to include in the output events.

    Returns
    -------
    list[dict[str, Any]]
        List of matched event dictionaries with keys: name, eye, onset, offset, duration,
        and any additional columns from the context.
    """
    matched_events: list[dict[str, Any]] = []

    # Stacks for each event type and eye: (event_name, eye) -> list of start_timestamps
    stacks: dict[tuple[str, str], list[float]] = defaultdict(list)

    # Process events in chronological order.
    # Combining starts and ends into a single timeline of event-related actions
    timeline: list[tuple[float, str, Any]] = []
    for start in event_starts:
        timeline.append((start[2], 'start', start))
    for end in event_ends:
        timeline.append((end[3], 'end', end))

    # Sort by timestamp, then by action type ('start' before 'end' for same timestamp)
    timeline.sort(key=lambda x: (x[0], 0 if x[1] == 'start' else 1))

    for _, action, data in timeline:
        if action == 'start':
            event_name, eye, start_ts = data
            stacks[(event_name, eye)].append(start_ts)
        else:
            event_name, eye, onset, offset, duration = data
            stack = stacks[(event_name, eye)]

            if stack:
                # Normal case: having a matching start.
                start_ts = stack.pop()  # (last-in-first-out)
                # For EyeLink, onset in EFIX/ESACC/EBLINK line should match start_ts from
                # SFIX/SSACC/SBLINK but, use the onset from the 'end' line
                # as it's more complete (duration etc)
                event_onset = onset
            else:
                # Orphaned end: no matching start
                warnings.warn(
                    f"Missing start marker before end for event '{event_name}' "
                    f'(onset={onset}, offset={offset}). '
                    'Using context from end timestamp.',
                )
                event_onset = onset
                start_ts = onset  # fallback

            # Build event context: prefer end context, but fill with start context
            start_context = context_timeline.get(start_ts, {})
            end_context = context_timeline.get(offset, {})

            # Current behaviour: if it was a matched event, it uses context from the start
            # If it was unmatched, it uses context from END.
            if stack or (
                not stack and start_ts ==
                onset and onset in context_timeline
            ):  # Case for matched (we just popped) - uses context from START
                event_context = {}
                for col in additional_columns:
                    event_context[col] = start_context.get(col)
            else:
                # Unmatched case: uses context from END
                event_context = {}
                for col in additional_columns:
                    event_context[col] = end_context.get(col)

            matched_events.append({
                'name': f'{event_name}_eyelink',
                'eye': eye,
                'onset': event_onset,
                'offset': offset,
                'duration': duration,
                **event_context,
            })

    return matched_events


# Eye layout of a SAMPLES block: one eye or both.
_MonocularEye = Literal['left', 'right']
_EyeLayout = Literal['left', 'right', 'both']

# Eye layout to the eye code used in the metadata.
_TRACKED_EYE_CODE: dict[_EyeLayout, str] = {'left': 'L', 'right': 'R', 'both': 'LR'}

# Sample columns of the monocular layout and of each eye in the binocular layout,
# in the order x, y, pupil.
_MONOCULAR_CHANNELS = ('x_pix', 'y_pix', 'pupil')
_LEFT_CHANNELS = ('x_left_pix', 'y_left_pix', 'pupil_left')
_RIGHT_CHANNELS = ('x_right_pix', 'y_right_pix', 'pupil_right')


def _parse_tracked_eye_layout(tracked: str) -> _EyeLayout:
    r"""Map a SAMPLES config tracked-eye token to an eye layout.

    Parameters
    ----------
    tracked: str
        Upper-cased tracked-eye token from a SAMPLES config line, one of the alternatives
        captured by ``SAMPLES_CONFIG_REGEX`` (``LEFT``, ``RIGHT``, ``LEFT\tRIGHT``, ``L``,
        ``R``, ``LR``).

    Returns
    -------
    _EyeLayout
        ``'left'``, ``'right'`` or ``'both'``.

    Raises
    ------
    ValueError
        If ``tracked`` is none of the tokens captured by ``SAMPLES_CONFIG_REGEX``.
    """
    if ('LEFT' in tracked and 'RIGHT' in tracked) or tracked == 'LR':
        return 'both'
    if tracked in {'LEFT', 'L'}:
        return 'left'
    if tracked in {'RIGHT', 'R'}:
        return 'right'
    raise ValueError(
        f'Unknown tracked-eye token {tracked!r} in SAMPLES config line, '
        'expected one of LEFT, RIGHT, LEFT RIGHT, L, R or LR.',
    )


def _eye_channels(eye: _MonocularEye) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return the binocular sample columns of ``eye`` and of the other eye.

    Parameters
    ----------
    eye: _MonocularEye
        The eye that holds the data.

    Returns
    -------
    tuple[tuple[str, ...], tuple[str, ...]]
        The columns of ``eye`` and the columns of the other eye, each in the order x, y, pupil.
    """
    if eye == 'right':
        return _RIGHT_CHANNELS, _LEFT_CHANNELS
    return _LEFT_CHANNELS, _RIGHT_CHANNELS


def _migrate_samples_to_binocular(
        samples: dict[str, list[Any]],
        prev_eye: _MonocularEye | None,
) -> None:
    """Switch the sample column schema from monocular to binocular.

    Samples collected so far were parsed as monocular and belong to ``prev_eye``. They are
    moved to that eye's channels and the other eye is filled with null. In standard EyeLink
    ASC files the binocular SAMPLES config precedes all sample lines, so no samples have
    been collected yet and no migration happens, but the code below stays correct if that
    assumption does not hold.

    Parameters
    ----------
    samples: dict[str, list[Any]]
        Dictionary of sample columns to migrate in place.
    prev_eye: _MonocularEye | None
        Eye the already-collected monocular samples belong to. None means no monocular
        SAMPLES config was seen before the change. Samples parsed before any SAMPLES line
        still exist and go to the left eye.
    """
    own_channels, _ = _eye_channels(prev_eye or 'left')
    prev_values = [samples.pop(channel, []) for channel in _MONOCULAR_CHANNELS]
    n_prev = len(prev_values[0])
    # Insert the left channels before the right ones whichever eye holds the data, so the
    # column order does not depend on the eye tracked first.
    for channel in _LEFT_CHANNELS + _RIGHT_CHANNELS:
        samples[channel] = [None] * n_prev
    for channel, values in zip(own_channels, prev_values):
        samples[channel] = values


def parse_eyelink(
        file: Path | str | IO[str] | IO[bytes],
        patterns: list[dict[str, Any] | str] | None = None,
        schema: dict[str, Any] | None = None,
        metadata_patterns: list[dict[str, Any] | str] | None = None,
        encoding: str | None = None,
        messages: bool | Sequence[str] = False,
        extend_resolution: bool | None = None,
        events: bool | str | Sequence[str] = True,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, Any], pl.DataFrame | None]:
    """Parse EyeLink asc file.

    Parameters
    ----------
    file: Path | str | IO[str] | IO[bytes]
        Path of ASC file or file-like object. Accepted file objects are text streams
        inheriting from ``io.TextIOBase`` and binary streams inheriting from
        ``io.RawIOBase`` or ``io.BufferedIOBase``.
    patterns: list[dict[str, Any] | str] | None
        List of patterns to match for additional columns. (default: None)
    schema: dict[str, Any] | None
        Dictionary to optionally specify types of columns parsed by patterns. (default: None)
    metadata_patterns: list[dict[str, Any] | str] | None
        List of patterns to match for additional metadata. By default each pattern is
        matched once, as before. Set repeat=True in a pattern dictionary to collect
        all matching messages as a list of dictionaries containing timestamp (ms,
        corrected for message offsets) and value. Records retain file order, and
        unmatched repeated keys contain an empty list. (default: None)
    encoding: str | None
        Text encoding of the file. If None, the locale encoding is used.
        Only applies to file paths and binary file objects; text file objects
        are already decoded. (default: None)
    messages: bool | Sequence[str]
        Flag indicating if any additional messages should be parsed from the asc file
        and returned as a DataFrame with 'time' (f64) and 'content' (str) columns.
        The message format is 'MSG <timestamp> [offset] <content>', see Notes.
        If True, all available messages will be parsed from the asc,
        alternatively, a list of regular expressions can be passed and only the
        messages that match any of the regular expressions will be kept.
        Regular expressions are only applied to the message content,
        implicitly parsing the `MSG <timestamp> [offset]` prefix.
        (default: False)
    extend_resolution: bool | None
        Flag indicating if the screen resolution should be extended by 1 pixel.
        If None, the resolution is extended unless the file was recorded by libeyelink.py.
        (default: None)
    events: bool | str | Sequence[str]
        Event types to parse from the asc file. If True, fixations, saccades and blinks are
        parsed, if False, no events are parsed. Pass one of ``'fixation'``, ``'saccade'`` and
        ``'blink'``, or a list of them, to parse only these event types. Lines of other event
        types are not matched at all. (default: True)

    Returns
    -------
    tuple[pl.DataFrame, pl.DataFrame, dict[str, Any], pl.DataFrame | None]
        A tuple containing the parsed gaze sample data, the parsed event data, the metadata,
        and, if asked for, the parsed messages.

    Raises
    ------
    TypeError
        If the `file` parameter is not a string, Path, or file-like object.
    ValueError
        If the messages parameter is not bool or a list of strings, if events names an unknown
        event type, or if a repeated metadata pattern is invalid or conflicts with another key.

    Notes
    -----
    A warning is emitted if no metadata is found in the file.

    Event onsets, offsets and durations are parsed as they are in the file. The offset is the
    timestamp of the last sample of an event, and the reported duration includes that sample. It
    exceeds ``offset - onset`` by one sampling interval, for example by 1 ms at 1000 Hz.

    Robustness to unmatched end markers: If an event end line (EBLINK/EFIX/ESACC) appears without a
    corresponding start line (SBLINK/SFIX/SSACC) for the same eye earlier in the file, a warning is
    emitted and the event is still recorded. In this case, the parser seeds additional columns from
    the current context (values derived from the provided ``patterns`` at that line), so trial/task
    information is preserved when available.

    Message lines can carry a timestamp offset (``MSG <timestamp> [offset] <text>``). See the Notes
    of :py:func:`pymovements.gaze.from_asc` for how the offset is applied.
    """
    # pylint: disable=too-many-branches, too-many-statements, too-many-nested-blocks
    msg_prefix = r'MSG\s+\d+[.]?\d*\s+'

    if patterns is None:
        patterns = []
    compiled_patterns = compile_patterns(patterns, msg_prefix)

    if metadata_patterns is None:
        metadata_patterns = []
    compiled_metadata_patterns = compile_patterns(metadata_patterns, msg_prefix)

    # Repeated patterns are evaluated independently of single-match header metadata.
    for pattern in compiled_metadata_patterns:
        if not isinstance(pattern.get('repeat', False), bool):
            raise ValueError('metadata pattern repeat must be a bool')
    repeated_patterns = [
        pattern for pattern in compiled_metadata_patterns if pattern.get('repeat', False)
    ]
    compiled_metadata_patterns = [
        pattern for pattern in compiled_metadata_patterns if not pattern.get('repeat', False)
    ]

    additional_columns = get_pattern_keys(compiled_patterns, 'column')
    current_additional = {
        additional_column: None for additional_column in additional_columns
    }

    samples: dict[str, list[Any]] = {
        'time': [],
        'x_pix': [],
        'y_pix': [],
        'pupil': [],
        **{additional_column: [] for additional_column in additional_columns},
    }
    event_columns: dict[str, list[Any]] = {
        'name': [],
        'eye': [],
        'onset': [],
        'offset': [],
        'duration': [],
        **{additional_column: [] for additional_column in additional_columns},
    }

    if isinstance(file, (str, Path)):
        with open(file, encoding=encoding) as asc_file:
            lines = asc_file.readlines()
    elif isinstance(file, io.TextIOBase):
        lines = file.readlines()
    elif isinstance(file, (io.RawIOBase, io.BufferedIOBase)):
        wrapper = io.TextIOWrapper(file, encoding=encoding)
        lines = wrapper.readlines()
        # Detach so that the caller's file object is not closed with the wrapper.
        wrapper.detach()
    else:
        raise TypeError(
            f'Expected a file path or a file-like object, but got {type(file)}.',
        )

    # Used in warnings: the full path for path inputs, the name attribute for file objects.
    file_name = file if isinstance(file, (str, Path)) else getattr(file, 'name', file)

    # will return an empty string if the key does not exist
    metadata: defaultdict = defaultdict(str)

    # metadata keys specified by the user should have a default value of None
    metadata_keys = get_pattern_keys(compiled_metadata_patterns, 'key')
    for key in metadata_keys:
        metadata[key] = None

    for pattern in repeated_patterns:
        if 'value' in pattern and 'key' not in pattern:
            raise ValueError('Repeated metadata patterns with a value require a key')
        if not metadata_pattern_keys([pattern]):
            raise ValueError('Repeated metadata patterns must define a named group or key/value')
    repeated_keys = metadata_pattern_keys(repeated_patterns)
    default_patterns = _eyelink_meta_regexes()
    reserved_keys = metadata_pattern_keys(default_patterns) | {
        'version_number', 'model', 'datetime', 'sampling_rate', 'recorded_eye',
        'tracked_eye', 'resolution', 'calibrations', 'validations', 'recording_config',
        'total_recording_duration_ms', 'Sources',
    }
    conflicts = repeated_keys & (metadata_keys | reserved_keys)
    if conflicts:
        raise ValueError(
            f'Repeated metadata keys cannot also be scalar or built-in keys: {sorted(conflicts)}',
        )
    for key in repeated_keys:
        metadata[key] = []

    compiled_metadata_patterns.extend(default_patterns)

    # Flag: whether file was recorded by libeyelink.py (PyGaze)
    recorded_by_libeyelink = False

    # Event collection for deterministic matching
    context_timeline: dict[float, dict[str, Any]] = {}
    event_starts: list[tuple[str, str, float]] = []
    event_ends: list[tuple[str, str, float, float, float]] = []

    if not isinstance(messages, (bool, list)) or (
        isinstance(messages, list)
        and not all(isinstance(regexp, str) for regexp in messages)
    ):
        raise ValueError(
            'Make sure to pass either a bool or a list of regular expressions '
            f'as strings. Received {messages}.',
        )

    if isinstance(events, bool):
        event_types: tuple[str, ...] = EYELINK_EVENT_TYPES if events else ()
    else:
        event_types = (events,) if isinstance(events, str) else tuple(events)
        unknown = [
            event_type for event_type in event_types if event_type not in EYELINK_EVENT_TYPES
        ]
        if unknown:
            raise ValueError(
                f'unknown event types {unknown} for events, '
                f'supported are: {list(EYELINK_EVENT_TYPES)}',
            )

    messages_list: list[tuple[float, str]] = []
    num_negative_message_times = 0

    cal_timestamp: float | None = None

    validations: list[dict[str, Any]] = []
    calibrations: list[dict[str, Any]] = []
    recording_config: list[dict[str, Any]] = []
    samples_config: list[dict[str, Any]] = []
    start_recording_timestamp: str | None = None
    total_recording_duration = 0.0

    is_binocular = False
    # Eye layout of the current SAMPLES block and the single monocular eye seen so far. If
    # the tracked eye changes within a file (LEFT then RIGHT, or a monocular block followed
    # by a binocular one), the whole recording is promoted to a binocular (four-channel)
    # layout, with the non-tracked eye set to null for monocular blocks.
    # See https://github.com/pymovements/pymovements/issues/1401.
    current_layout: _EyeLayout | None = None
    mono_eye_seen: _MonocularEye | None = None

    # Single pass: collect events, patterns, samples, samples config, and metadata
    for line in lines:
        # Gaze sample lines start with a digit (their timestamp); every other line is an event,
        # config or metadata line. Dispatch on the first character so the many non-sample regexes
        # are not evaluated for every sample line.
        if line[:1].isdigit():
            # Parse the current block with the binocular regex only if the current SAMPLES
            # config is itself binocular. A monocular block within a promoted binocular file is
            # still parsed with the monocular regex and routed to its tracked eye.
            current_block_binocular = current_layout == 'both'
            eye_tracking_sample_match = (
                _match_regex(EYE_TRACKING_SAMPLE_BINOCULAR, line)
                if current_block_binocular else
                _match_regex(EYE_TRACKING_SAMPLE_MONOCULAR, line)
            )

            if eye_tracking_sample_match:
                timestamp_s = eye_tracking_sample_match.group('time')

                for additional_column in additional_columns:
                    samples[additional_column].append(current_additional[additional_column])

                if current_block_binocular:
                    # Binocular block: both eyes present in the sample line.
                    x_left_pix = check_nan(eye_tracking_sample_match.group('x_pix_left'))
                    y_left_pix = check_nan(eye_tracking_sample_match.group('y_pix_left'))
                    pupil_left = check_nan(eye_tracking_sample_match.group('pupil_left'))
                    x_right_pix = check_nan(eye_tracking_sample_match.group('x_pix_right'))
                    y_right_pix = check_nan(eye_tracking_sample_match.group('y_pix_right'))
                    pupil_right = check_nan(eye_tracking_sample_match.group('pupil_right'))

                    samples['x_left_pix'].append(x_left_pix)
                    samples['y_left_pix'].append(y_left_pix)
                    samples['pupil_left'].append(pupil_left)
                    samples['x_right_pix'].append(x_right_pix)
                    samples['y_right_pix'].append(y_right_pix)
                    samples['pupil_right'].append(pupil_right)
                else:
                    # Monocular sample line: one tracked eye in this block.
                    x_pix = check_nan(eye_tracking_sample_match.group('x_pix'))
                    y_pix = check_nan(eye_tracking_sample_match.group('y_pix'))
                    pupil = check_nan(eye_tracking_sample_match.group('pupil'))

                    if not is_binocular:
                        # Monocular file: a single tracked eye throughout, three channels.
                        samples['x_pix'].append(x_pix)
                        samples['y_pix'].append(y_pix)
                        samples['pupil'].append(pupil)
                    else:
                        # Monocular block within a promoted binocular file: route the sample to
                        # its tracked eye and fill the other eye with null.
                        own_channels, other_channels = _eye_channels(
                            'right' if current_layout == 'right' else 'left',
                        )
                        for channel, value in zip(own_channels, (x_pix, y_pix, pupil)):
                            samples[channel].append(value)
                        for channel in other_channels:
                            samples[channel].append(None)

                timestamp = float(timestamp_s)
                samples['time'].append(timestamp)

            # A sample line directly after !CAL ends the calibration entry with its timestamp only.
            if cal_timestamp is not None:
                calibrations.append({'timestamp': cal_timestamp})
                cal_timestamp = None

            continue

        # Collect event starts/ends for deterministic matching
        # Store context BEFORE processing this line's patterns (context is from previous lines)
        if start_event := parse_eyelink_event_start(line, event_types):
            event_name, eye, timestamp = start_event
            event_starts.append((event_name, eye, timestamp))
            context_timeline[timestamp] = {**current_additional}

        elif end_event := parse_eyelink_event_end(line, event_types):
            event_name, eye, onset, offset, duration = end_event
            event_ends.append((event_name, eye, onset, offset, duration))
            context_timeline[offset] = {**current_additional}

        # msg_prefix and the message regexes below expect no offset, so all matching from here on
        # uses the line without it. Its timestamp is not corrected, so times come from message.
        line_without_offset, message = _parse_message(line)
        if message is not None:
            message_time, _ = message
            if message_time < 0:
                num_negative_message_times += 1

            # Match all opted-in patterns on every message, including messages
            # handled by the built-in calibration/configuration branches below.
            # Overlapping alternatives contribute at most one value per key per line.
            if repeated_patterns:
                matches: dict[str, Any] = {}
                for pattern_dict in repeated_patterns:
                    if match := pattern_dict['pattern'].match(line_without_offset):
                        values = (
                            {pattern_dict['key']: pattern_dict['value']}
                            if 'value' in pattern_dict else match.groupdict()
                        )
                        for key, value in values.items():
                            matches.setdefault(key, value)
                for key, value in matches.items():
                    metadata[key].append({'timestamp': message_time, 'value': value})

        # Then process patterns and update context for subsequent lines
        matched_ctx = _check_patterns(line_without_offset, compiled_patterns)
        if matched_ctx:
            current_additional.update(matched_ctx)

        # Detect the tracking configuration independently of the elif chain below, so a
        # SAMPLES config line is never missed (e.g. if it directly follows a calibration
        # line while cal_timestamp is still set). The switch to binocular has to happen
        # before the next sample line is dispatched at the top of the loop.
        if samples_match := _search_regex(SAMPLES_CONFIG_REGEX, line_without_offset, re.IGNORECASE):
            samples_config.append(samples_match.groupdict())
            tracked = samples_match.group('tracked_eye').upper().strip()
            layout = _parse_tracked_eye_layout(tracked)
            if not is_binocular:
                if layout == 'both':
                    _migrate_samples_to_binocular(samples, mono_eye_seen)
                    is_binocular = True
                elif mono_eye_seen is None:
                    mono_eye_seen = layout
                elif mono_eye_seen != layout:
                    _migrate_samples_to_binocular(samples, mono_eye_seen)
                    is_binocular = True
            current_layout = layout

        if cal_timestamp is not None:
            # if a calibration timestamp has been found, the next line will be a
            # calibration pattern, if not, there will only be the timestamp added to the overview

            # very ugly pylint solution
            calibrations.append(
                {
                    'timestamp': cal_timestamp,
                    **match.groupdict(),
                }
                if (match := _match_regex(CALIBRATION_REGEX, line_without_offset))
                else {'timestamp': cal_timestamp},
            )
            cal_timestamp = None

        elif match := _match_regex(RECORDING_CONFIG_REGEX, line_without_offset):
            # Drop optional groups that weren't present for legacy behaviour
            rec_cfg = {k: v for k, v in match.groupdict().items() if v is not None}
            recording_config.append(rec_cfg)

        elif match := _match_regex(GAZE_COORDS_REGEX, line_without_offset):
            left, top, right, bottom = (float(coord) for coord in match.group('resolution').split())
            # GAZE_COORDS is typically logged after RECCFG - if not, warn and skip assignment.
            if not recording_config:
                warnings.warn(
                    'GAZE_COORDS encountered before any RECCFG. Skipping resolution assignment.',
                )
            else:
                width = right - left
                height = bottom - top

                # Resolution handling depends on recorder implementation.
                # - Standard EyeLink GAZE_COORDS list the highest pixel index (0-based),
                #   so we must increment to obtain the resolution.
                # - PyGaze (libeyelink.py) logs exact resolution; do not increment there.
                # - If extend_resolution is provided, it overrides this logic.
                if (extend_resolution is True) or (
                    extend_resolution is None and not recorded_by_libeyelink
                ):
                    width += 1
                    height += 1

                recording_config[-1]['resolution'] = (width, height)

        elif match := _match_regex(START_RECORDING_REGEX, line_without_offset):
            start_recording_timestamp = match.groupdict()['timestamp']

        elif match := _match_regex(STOP_RECORDING_REGEX, line_without_offset):
            if start_recording_timestamp is None:
                warnings.warn(
                    'END recording message without associated START recording message. '
                    f"File '{file_name}' may be corrupted. "
                    'Recording intervals may be incomplete.',
                )
            else:
                total_recording_duration += (
                    float(match.groupdict()['timestamp']) - float(start_recording_timestamp)
                )
            start_recording_timestamp = None
        if messages and message:
            messages_list.append(message)

        if message is not None and _match_regex(CALIBRATION_TIMESTAMP_REGEX, line_without_offset):
            cal_timestamp = message_time

        elif message is not None and (
            match := _match_regex(VALIDATION_REGEX, line_without_offset)
        ):
            validations.append({**match.groupdict(), 'timestamp': message_time})

        elif message is not None and (
            match := _match_regex(VALIDATION_ABORTED_REGEX, line_without_offset)
        ):
            validation = {**match.groupdict(), 'timestamp': message_time}
            validation['tracked_eye'] = (
                'LEFT' if validation['tracked_eye'] == 'L' else 'RIGHT'
            )
            validation['grade'] = 'ABORTED'
            validations.append(validation)

        elif match := _match_regex(CALIBRATION_GRADE_REGEX, line_without_offset):
            # The calibration grade is logged after the calibration points block,
            # so attach it to the most recent calibration entry lacking a grade yet.
            grade_match = match.groupdict()
            candidates = [
                calibration for calibration in calibrations
                if 'grade' not in calibration
            ]
            matched_calibration = next(
                (
                    calibration for calibration in reversed(candidates)
                    if calibration.get('tracked_eye') == grade_match['tracked_eye']
                ),
                None,
            )
            if matched_calibration is None:
                # Only fall back to entries whose header failed to parse, i.e. entries
                # without a tracked_eye key. Never attach a grade to the other eye.
                matched_calibration = next(
                    (
                        calibration for calibration in reversed(candidates)
                        if 'tracked_eye' not in calibration
                    ),
                    None,
                )
            if matched_calibration is not None:
                matched_calibration['grade'] = grade_match['grade']

        elif compiled_metadata_patterns:
            for pattern_dict in compiled_metadata_patterns.copy():
                if match := pattern_dict['pattern'].match(line_without_offset):
                    if 'value' in pattern_dict:
                        metadata[pattern_dict['key']] = pattern_dict['value']

                    else:
                        metadata.update(match.groupdict())

                    # Check for libeyelink recorder to skip resolution increment
                    if 'recorded_by' in match.groupdict():
                        recorded_by = match.groupdict()['recorded_by'].strip()
                        metadata['recorded_by'] = recorded_by
                        if recorded_by.lower().startswith('libeyelink.py'):
                            recorded_by_libeyelink = True

                    # each metadata pattern should only match once
                    compiled_metadata_patterns.remove(pattern_dict)

    if not metadata:
        warnings.warn('No metadata found. Please check the file for errors.')

    if num_negative_message_times:
        warnings.warn(
            f"{num_negative_message_times} message lines in file '{file_name}' have an offset "
            'larger than their timestamp, so their corrected time is negative. '
            'The leading integer of these lines may be part of the message text.',
        )

    # Match events using collected starts/ends and context timeline
    matched_events = _match_events_with_context(
        event_starts,
        event_ends,
        context_timeline,
        additional_columns,
    )
    for event in matched_events:
        for key, value in event.items():
            event_columns[key].append(value)

    # the actual tracked eye is in the samples config, not in the recording config
    # the recording config contains the eyes that were recorded
    sampling_rate_samples_config = _check_samples_config_key(samples_config, 'sampling_rate', float)
    sampling_rate_reccfg = _check_reccfg_key(recording_config, 'sampling_rate', float)
    if sampling_rate_samples_config and sampling_rate_reccfg:
        if sampling_rate_samples_config != sampling_rate_reccfg:
            warnings.warn(
                f'The recording configuration message and the samples message'
                f" give inconsistent values for 'sampling_rate': "
                f'[{sampling_rate_samples_config}, {sampling_rate_reccfg}]'
                f' Using the value from the samples message.',
            )
    metadata['sampling_rate'] = sampling_rate_samples_config
    # the actual tracked eye is in the samples config, not in the recording config
    # the recording config contains the eyes that were recorded
    # RECCFG uses L/R/LR, SAMPLES uses LEFT/RIGHT/LEFT RIGHT
    recorded_eyes = {d['tracked_eye'] for d in recording_config if d.get('tracked_eye')}
    if is_binocular and len(recorded_eyes) > 1:
        # More than one RECCFG eye in a file with the binocular layout: the tracked eye changed,
        # or the samples were binocular throughout while RECCFG named one eye per block. The
        # consistency helper would report this as inconsistent values. See issue #1401.
        metadata['recorded_eye'] = _TRACKED_EYE_CODE['both']
    else:
        metadata['recorded_eye'] = _check_reccfg_key(recording_config, 'tracked_eye')

    if is_binocular:
        # A genuinely binocular recording or one whose tracked eye changes within the file.
        # Both use the binocular layout and are reported as 'LR'.
        metadata['tracked_eye'] = _TRACKED_EYE_CODE['both']
    elif mono_eye_seen is not None:
        metadata['tracked_eye'] = _TRACKED_EYE_CODE[mono_eye_seen]

    if metadata['tracked_eye'] and metadata['recorded_eye']:
        if metadata['tracked_eye'] != metadata['recorded_eye']:
            warnings.warn(
                f'The recorded eye in the recording configuration message and'
                f' the samples message are inconsistent: '
                f"[{metadata['recorded_eye']}, {metadata['tracked_eye']}]"
                f' This could be because the -r or -l flag in edf2asc was used'
                f' to obtain monocular data from a binocular EDF file.'
                f' Using the value from the samples message and storing the value from'
                f" the recording configuration message in 'recorded_eye'.",
            )
    metadata['resolution'] = _check_reccfg_key(recording_config, 'resolution')

    pre_processed_metadata: dict[str, Any] = _pre_process_metadata(metadata)
    # is not yet pre-processed but should be
    pre_processed_metadata['calibrations'] = calibrations
    pre_processed_metadata['validations'] = validations
    pre_processed_metadata['recording_config'] = recording_config
    pre_processed_metadata['total_recording_duration_ms'] = total_recording_duration

    gaze_schema_overrides = {
        'time': pl.Float64,
    }

    sample_channels = _LEFT_CHANNELS + _RIGHT_CHANNELS if is_binocular else _MONOCULAR_CHANNELS
    gaze_schema_overrides.update({channel: pl.Float64 for channel in sample_channels})

    event_schema_overrides = {
        'name': pl.String,
        'eye': pl.String,
        'onset': pl.Float64,
        'offset': pl.Float64,
        'duration': pl.Float64,
    }

    if schema is not None:
        gaze_schema_overrides.update(schema)
        event_schema_overrides.update(schema)

    gaze_df = pl.from_dict(data=samples).cast(gaze_schema_overrides)
    event_df = pl.from_dict(data=event_columns).cast(event_schema_overrides)

    # Only return messages if `messages` not False or []. Otherwise, return None.
    if messages:
        messages_df = pl.DataFrame(
            data=messages_list,
            schema={
                'time': pl.Float64,
                'content': pl.String,
            },
            orient='row',
        )
        # Offsets can move a message before earlier lines. Equal times keep the file order.
        messages_df = messages_df.sort('time', maintain_order=True)
        # Filter messages with regexp if given
        if isinstance(messages, Sequence):
            # keep rows where content matches any of the regex patterns
            # for each row check if content matches any of the regex patterns
            messages_df = messages_df.filter(
                pl.col('content').str.contains(
                    pattern='|'.join(messages),  # RegExps are joined by OR
                    strict=True,  # Raises error if regexp not valid
                ),
            )
    else:
        messages_df = None

    return gaze_df, event_df, pre_processed_metadata, messages_df


def _parse_eyelink_mount_config(mount_config: str) -> dict[str, str]:
    """Return a dictionary with the mount configuration based on the config short name.

    Parameters
    ----------
    mount_config: str
        Short name of the mount configuration.

    Returns
    -------
    dict[str, str]
        Dictionary with the mount configuration spelled out.
    """
    possible_mounts = {
        'MTABLER': {
            'mount_type': 'Desktop',
            'head_stabilization': 'stabilized',
            'eyes_recorded': 'monocular',
            'short_name': 'MTABLER',
        },
        'BTABLER': {
            'mount_type': 'Desktop',
            'head_stabilization': 'stabilized',
            'eyes_recorded': 'binocular / monocular',
            'short_name': 'BTABLER',
        },
        'RTABLER': {
            'mount_type': 'Desktop',
            'head_stabilization': 'remote',
            'eyes_recorded': 'monocular',
            'short_name': 'RTABLER',
        },
        'RBTABLER': {
            'mount_type': 'Desktop',
            'head_stabilization': 'remote',
            'eyes_recorded': 'binocular / monocular',
            'short_name': 'RBTABLER',
        },
        'AMTABLER': {
            'mount_type': 'Arm Mount',
            'head_stabilization': 'stabilized',
            'eyes_recorded': 'monocular',
            'short_name': 'AMTABLER',
        },
        'ABTABLER': {
            'mount_type': 'Arm Mount',
            'head_stabilization': 'stabilized',
            'eyes_recorded': 'binocular / monocular',
            'short_name': 'ABTABLER',
        },
        'ARTABLER': {
            'mount_type': 'Arm Mount',
            'head_stabilization': 'remote',
            'eyes_recorded': 'monocular',
            'short_name': 'ARTABLER',
        },
        'ABRTABLE': {
            'mount_type': 'Arm Mount',
            'head_stabilization': 'remote',
            'eyes_recorded': 'binocular / monocular',
            'short_name': 'ABRTABLE',
        },
        'BTOWER': {
            'mount_type': 'Binocular Tower Mount',
            'head_stabilization': 'stabilized',
            'eyes_recorded': 'binocular / monocular',
            'short_name': 'BTOWER',
        },
        'TOWER': {
            'mount_type': 'Tower Mount',
            'head_stabilization': 'stabilized',
            'eyes_recorded': 'monocular',
            'short_name': 'TOWER',
        },
        'MPRIM': {
            'mount_type': 'Primate Mount',
            'head_stabilization': 'stabilized',
            'eyes_recorded': 'monocular',
            'short_name': 'MPRIM',
        },
        'BPRIM': {
            'mount_type': 'Primate Mount',
            'head_stabilization': 'stabilized',
            'eyes_recorded': 'binocular / monocular',
            'short_name': 'BPRIM',
        },
        'MLRR': {
            'mount_type': 'Long-Range Mount',
            'head_stabilization': 'stabilized',
            'eyes_recorded': 'monocular',
            'camera_position': 'level',
            'short_name': 'MLRR',
        },
        'BLRR': {
            'mount_type': 'Long-Range Mount',
            'head_stabilization': 'stabilized',
            'eyes_recorded': 'binocular / monocular',
            'camera_position': 'angled',
            'short_name': 'BLRR',
        },
    }

    if mount_config in possible_mounts:
        return possible_mounts[mount_config]

    return {
        'mount_type': 'unknown',
        'head_stabilization': 'unknown',
        'eyes_recorded': 'unknown',
        'camera_position': 'unknown',
        'short_name': mount_config,
    }


def _pre_process_metadata(metadata: defaultdict[str, Any]) -> dict[str, Any]:
    """Pre-process metadata to suitable types and formats.

    Parameters
    ----------
    metadata: defaultdict[str, Any]
        Metadata to pre-process.

    Returns
    -------
    dict[str, Any]
        Pre-processed metadata.
    """
    # in case the version strings have not been found, they will be empty strings (defaultdict)
    metadata['version_number'], metadata['model'] = _parse_full_eyelink_version(
        metadata['version_1'], metadata['version_2'],
    )

    if 'DISPLAY_COORDS' in metadata:
        display_coords = tuple(float(coord) for coord in metadata['DISPLAY_COORDS'].split())
        metadata['DISPLAY_COORDS'] = display_coords

    # if the date has been parsed fully, convert the date to a datetime object
    if 'day' in metadata and 'year' in metadata and 'month' in metadata and 'time' in metadata:
        metadata['day'] = int(metadata['day'])
        metadata['year'] = int(metadata['year'])
        month_num = list(calendar.month_abbr).index(metadata['month'])
        date_time = datetime.datetime(day=metadata['day'], month=month_num, year=metadata['year'])
        time = datetime.datetime.strptime(metadata['time'], '%H:%M:%S')
        metadata['datetime'] = datetime.datetime.combine(date_time, time.time())

    if 'mount_configuration' in metadata:
        metadata['mount_configuration'] = _parse_eyelink_mount_config(
            metadata['mount_configuration'],
        )

    return_metadata: dict[str, Any] = dict(metadata)

    return return_metadata


def _parse_full_eyelink_version(version_str_1: str, version_str_2: str) -> tuple[str, str]:
    """Parse the two version strings into an eyelink version number and model.

    Parameters
    ----------
    version_str_1: str
        First version string.
    version_str_2: str
        Second version string.

    Returns
    -------
    tuple[str, str]
        Version number and model as strings or unknown if it cannot be parsed.
    """
    if version_str_1 == 'EYELINK II 1' and version_str_2:
        version_pattern = re.compile(r'.*v(?P<version_number>[0-9]\.[0-9]+).*')
        if match := version_pattern.match(version_str_2):
            version_number = match.groupdict()['version_number']
            if float(version_number) < 3:
                model = 'EyeLink II'
            elif float(version_number) < 5:
                model = 'EyeLink 1000'
            elif float(version_number) < 6:
                model = 'EyeLink 1000 Plus'
            else:
                model = 'EyeLink Portable Duo'

        else:
            version_number = 'unknown'
            model = 'unknown'

    else:
        # taken from R package eyelinker/eyelink_parser.R
        version_pattern = re.compile(r'.*\s+(?P<version_number>[0-9]\.[0-9]+).*')
        model = 'EyeLink I'
        if match := version_pattern.match(version_str_1):
            version_number = match.groupdict()['version_number']

        else:
            model = 'unknown'
            version_number = 'unknown'

    return version_number, model
