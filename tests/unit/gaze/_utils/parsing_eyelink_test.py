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
# pylint: disable=too-many-lines
"""Test pymovements EyeLink parsing."""
import datetime
import importlib
import re
import warnings
from typing import Any

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from pymovements.gaze._utils import parsing_eyelink
from pymovements.gaze._utils.parsing_eyelink import _check_patterns


def test_eyelink_regexes_are_not_compiled_during_import(monkeypatch):
    """Parser-owned regexes should be compiled lazily when parsing starts."""

    def fail_compile(*args, **kwargs):
        raise AssertionError('regex compiled during module import')

    monkeypatch.setattr(re, 'compile', fail_compile)

    importlib.reload(parsing_eyelink)


def test_eyelink_regex_helpers_accept_precompiled_patterns():
    """Compiled user-provided patterns should still be accepted by helper wrappers."""
    compiled_pattern = re.compile(r'MSG\s+(?P<timestamp>\d+)\s+(?P<content>.*)')

    match = parsing_eyelink._match_regex(compiled_pattern, 'MSG 100 START')
    search = parsing_eyelink._search_regex(compiled_pattern, 'prefix MSG 200 END')

    assert match is not None
    assert match.groupdict() == {'timestamp': '100', 'content': 'START'}
    assert search is not None
    assert search.groupdict() == {'timestamp': '200', 'content': 'END'}


ASC_TEXT = r"""
** DATE: Wed Mar  8 09:25:20 2023
** TYPE: EDF_FILE BINARY EVENT SAMPLE TAGGED
** VERSION: EYELINK II 1
** SOURCE: EYELINK CL
** EYELINK II CL v6.12 Feb  1 2018 (EyeLink Portable Duo)
** CAMERA: EyeLink USBCAM Version 1.01
** SERIAL NUMBER: CLU-DAB50
** CAMERA_CONFIG: DAB50200.SCD
** RECORDED BY pymovements
** SREB2.2.299 WIN32 LID:20A87A96 Mod:2023.03.08 11:03 MEZ
**

some
lines
MSG	2095865 DISPLAY_COORDS 0 0 1279 1023
MSG	2154555 RECCFG CR 1000 2 1 L
MSG	2154555 ELCLCFG BTABLER
MSG	2154555 GAZE_COORDS 0.00 0.00 1279.00 1023.00
PRESCALER	1
VPRESCALER	1
PUPIL	AREA
EVENTS	GAZE	LEFT	RATE	1000.00	TRACKING	CR	FILTER	2
SAMPLES	GAZE	LEFT	RATE	1000.00	TRACKING	CR	FILTER	2	INPUT
the next line has all additional trial columns set to None
START	10000000 	RIGHT	SAMPLES	EVENTS
SFIX	R	10000000
10000000	  850.7	  717.5	  714.0	    0.0	...
END	10000001 	SAMPLES	EVENTS	RES	  38.54	  31.12
MSG 10000001 START_A
START	10000002 	RIGHT	SAMPLES	EVENTS
the next line now should have the task column set to A
10000002	  850.7	  717.5	  714.0	    0.0	...
END	10000003 	SAMPLES	EVENTS	RES	  38.54	  31.12
MSG 10000003 STOP_A
the task should be set to None again
START	10000004 	RIGHT	SAMPLES	EVENTS
10000004	  850.7	  717.5	  714.0	    0.0	...
END	10000005 	SAMPLES	EVENTS	RES	  38.54	  31.12
MSG 10000005 METADATA_1 123
MSG 10000005 START_B
the next line now should have the task column set to B
START	10000006 	RIGHT	SAMPLES	EVENTS
10000006	  850.7	  717.5	  714.0	    0.0	...
END	10000007 	SAMPLES	EVENTS	RES	  38.54	  31.12
MSG 10000007 START_TRIAL_1
the next line now should have the trial column set to 1
START	10000008 	RIGHT	SAMPLES	EVENTS
10000008	  850.7	  717.5	  714.0	    0.0	...
EFIX	R	10000000	10000008	9	850.7	717.5	714.0
END	10000009 	SAMPLES	EVENTS	RES	  38.54	  31.12
MSG 10000009 STOP_TRIAL_1
MSG 10000010 START_TRIAL_2
the next line now should have the trial column set to 2
START	10000011 	RIGHT	SAMPLES	EVENTS
SSACC	R	10000011
10000011	  850.7	  717.5	  714.0	    0.0	...
END	10000012 	SAMPLES	EVENTS	RES	  38.54	  31.12
MSG 10000012 STOP_TRIAL_2
MSG 10000013 START_TRIAL_3
the next line now should have the trial column set to 3
START	10000014 	RIGHT	SAMPLES	EVENTS
MSG 10000014 METADATA_2 abc
MSG 10000014 METADATA_1 456
10000014	  850.7	  717.5	  714.0	    0.0	...
END	10000015 	SAMPLES	EVENTS	RES	  38.54	  31.12
MSG 10000015 STOP_TRIAL_3
MSG 10000016 STOP_B
task and trial should be set to None again
MSG 10000017 METADATA_3
START	10000017 	RIGHT	SAMPLES	EVENTS
10000017	  850.7	  717.5	  714.0	    0.0	...
10000019	  850.7	  717.5	  .	    0.0	...
SBLINK R 10000020
10000020	   .	   .	    0.0	    0.0	...
10000021	   .	   .	    0.0	    0.0	...
EBLINK R 10000020	10000022	3
ESACC	R	10000011	10000022	12	850.7	717.5	850.7	717.5	19.00	590
END	10000022 	SAMPLES	EVENTS	RES	  38.54	  31.12
"""


PATTERNS = [
    {
        'pattern': 'START_A',
        'column': 'task',
        'value': 'A',
    },
    {
        'pattern': 'START_B',
        'column': 'task',
        'value': 'B',
    },
    {
        'pattern': ('STOP_A', 'STOP_B'),
        'column': 'task',
        'value': None,
    },

    r'START_TRIAL_(?P<trial_id>\d+)',
    {
        'pattern': r'STOP_TRIAL',
        'column': 'trial_id',
        'value': None,
    },
]

METADATA_PATTERNS = [
    r'METADATA_1 (?P<metadata_1>\d+)',
    {'pattern': r'METADATA_2 (?P<metadata_2>\w+)'},
    {'pattern': r'METADATA_3', 'key': 'metadata_3', 'value': True},
    {'pattern': r'METADATA_4', 'key': 'metadata_4', 'value': True},
]

EXPECTED_GAZE_DF = pl.from_dict(
    {
        'time': [
            10000000.0, 10000002.0, 10000004.0, 10000006.0, 10000008.0, 10000011.0, 10000014.0,
            10000017.0, 10000019.0, 10000020.0, 10000021.0,
        ],
        'x_pix': [
            850.7, 850.7, 850.7, 850.7, 850.7, 850.7, 850.7, 850.7, 850.7, np.nan, np.nan,
        ],
        'y_pix': [
            717.5, 717.5, 717.5, 717.5, 717.5, 717.5, 717.5, 717.5, 717.5, np.nan, np.nan,
        ],
        'pupil': [714.0, 714.0, 714.0, 714.0, 714.0, 714.0, 714.0, 714.0, np.nan, 0.0, 0.0],
        'task': [None, 'A', None, 'B', 'B', 'B', 'B', None, None, None, None],
        'trial_id': [None, None, None, None, '1', '2', '3', None, None, None, None],
    },
)

EXPECTED_EVENT_DF = pl.from_dict(
    {
        'name': ['fixation_eyelink', 'blink_eyelink', 'saccade_eyelink'],
        'eye': ['right', 'right', 'right'],
        'onset': [10000000.0, 10000020.0, 10000011.0],
        'offset': [10000008.0, 10000022.0, 10000022.0],
        'duration': [9.0, 3.0, 12.0],
        'task': [None, None, 'B'],
        'trial_id': [None, None, '2'],
    },
)


EXPECTED_METADATA_EYELINK = {
    'weekday': 'Wed',
    'month': 'Mar',
    'day': 8,
    'time': '09:25:20',
    'year': 2023,
    'version_1': 'EYELINK II 1',
    'version_2': 'EYELINK II CL v6.12 Feb  1 2018 (EyeLink Portable Duo)',
    'recorded_by': 'pymovements',
    'model': 'EyeLink Portable Duo',
    'version_number': '6.12',
    'sampling_rate': 1000.0,
    'tracked_eye': 'L',
    'recorded_eye': 'L',
    'pupil_data_type': 'AREA',
    'calibrations': [],
    'validations': [],
    'resolution': (1280.0, 1024.0),
    'DISPLAY_COORDS': (0.0, 0.0, 1279.0, 1023.0),
    'total_recording_duration_ms': 12.0,
    'datetime': datetime.datetime(2023, 3, 8, 9, 25, 20),
    'mount_configuration': {
        'mount_type': 'Desktop',
        'head_stabilization': 'stabilized',
        'eyes_recorded': 'binocular / monocular',
        'short_name': 'BTABLER',
    },
    'metadata_1': '123',
    'metadata_2': 'abc',
    'metadata_3': True,
    'metadata_4': None,
    'recording_config': [
        {
            'sampling_rate': '1000',
            'file_sample_filter': '2',
            'link_sample_filter': '1',
            'timestamp': '2154555',
            'tracked_eye': 'L',
            'tracking_mode': 'CR',
            'resolution': (1280.0, 1024.0),
        },
    ],
}

ASC_TEXT_MSGS = r"""
MSG 12300 TASK A
MSG 12333 PRACTICE
MSG 12345 TRIAL 1
MSG 12567 TRIAL 2
MSG 12899 TRIAL 3
MSG 14444 TASK B
MSG 14555 PRACTICE
MSG 14666 TRIAL 1
MSG 14777 TRIAL 2
MSG 14888 TRIAL 3
"""

MESSAGES_DF = pl.DataFrame(
    schema={
        'time': pl.Float64,
        'content': pl.String,
    },
    data=[
        (12300, 12333, 12345, 12567, 12899, 14444, 14555, 14666, 14777, 14888),
        (
            'TASK A', 'PRACTICE', 'TRIAL 1', 'TRIAL 2', 'TRIAL 3',
            'TASK B', 'PRACTICE', 'TRIAL 1', 'TRIAL 2', 'TRIAL 3',
        ),
    ],
)


def test_parse_eyelink(make_text_file):
    filepath = make_text_file(filename='sub.asc', body=ASC_TEXT)

    gaze_df, event_df, metadata, messages_df = parsing_eyelink.parse_eyelink(
        filepath,
        patterns=PATTERNS,
        metadata_patterns=METADATA_PATTERNS,
        messages=True,
    )

    assert_frame_equal(gaze_df, EXPECTED_GAZE_DF, check_column_order=False, rel_tol=0)
    assert_frame_equal(event_df, EXPECTED_EVENT_DF, check_column_order=False, rel_tol=0)

    assert metadata == EXPECTED_METADATA_EYELINK
    assert messages_df.shape == (18, 2)
    assert messages_df['time'].min() == 2095865
    assert messages_df[0, 1] == 'DISPLAY_COORDS 0 0 1279 1023'
    assert messages_df['time'].max() == 10000017


def test_parse_eyelink_warns_once_on_incomplete_sample_lines(make_text_file):
    """Incomplete sample coordinates become NaN and are reported once with their line numbers."""
    body = (
        '** DATE: Wed Mar  8 09:25:20 2023\n'
        '** TYPE: EDF_FILE BINARY EVENT SAMPLE TAGGED\n'
        '** VERSION: EYELINK II 1\n'
        '** EYELINK II CL v6.12 Feb  1 2018 (EyeLink Portable Duo)\n'
        '** RECORDED BY pymovements\n'
        '**\n'
        'MSG\t100 RECCFG CR 1000 2 1 L\n'
        'MSG\t100 ELCLCFG BTABLER\n'
        'MSG\t100 GAZE_COORDS 0.00 0.00 1279.00 1023.00\n'
        'START\t200 \tLEFT\tSAMPLES\tEVENTS\n'
        'SAMPLES\tGAZE\tLEFT\tRATE\t1000.00\tTRACKING\tCR\tFILTER\t2\n'
        '1000\t10.0\t20.0\t3.0\t0.0\t.....\n'
        '1001\t10\t20\t3\n'
        '1002   \n'
        '1003\t10.0\t20.0\t3.0\t0.0\t.....\n'
    )
    filepath = make_text_file(filename='sub_incomplete.asc', body=body)

    with pytest.warns(Warning, match=r'contains 2 sample line\(s\).*line number\(s\): 13, 14\.'):
        gaze_df, _, _, _ = parsing_eyelink.parse_eyelink(filepath)

    assert gaze_df['time'].to_list() == [1000.0, 1001.0, 1002.0, 1003.0]
    assert np.isnan(gaze_df['x_pix'].to_list()[1])
    assert np.isnan(gaze_df['y_pix'].to_list()[2])


def test_parse_eyelink_no_messages(make_text_file):
    filepath = make_text_file(filename='sub.asc', body=ASC_TEXT)

    _, _, _, messages_df = parsing_eyelink.parse_eyelink(filepath)

    assert messages_df is None


@pytest.mark.parametrize(
    ('filename', 'kwargs', 'expected_metadata'),
    [
        pytest.param(
            'eyelink_monocular_example.asc',
            {
                'metadata_patterns': [
                    {'pattern': r'!V TRIAL_VAR SUBJECT_ID (?P<subject_id>-?\d+)'},
                    r'!V TRIAL_VAR STIMULUS_COMBINATION_ID (?P<stimulus_combination_id>.+)',
                ],
            },
            {
                'subject_id': '-1',
                'stimulus_combination_id': 'start',
            },
            id='eyelink_asc_metadata_patterns',
        ),
        pytest.param(
            'eyelink_monocular_example.asc',
            {
                'metadata_patterns': [r'inexistent pattern (?P<value>-?\d+)'],
            },
            {
                'value': None,
            },
            id='eyelink_asc_metadata_pattern_not_found',
        ),
    ],
)
def test_from_asc_metadata_patterns(filename, kwargs, expected_metadata, make_example_file):
    filepath = make_example_file(filename)
    _, _, metadata, _ = parsing_eyelink.parse_eyelink(
        file=filepath, **kwargs,
    )

    for key, value in expected_metadata.items():
        assert metadata[key] == value


@pytest.mark.parametrize(
    'patterns',
    [
        [1],
        [{'pattern': 1}],
    ],
)
def test_parse_eyelink_raises_value_error(patterns, make_text_file):
    filepath = make_text_file(filename='sub.asc', body=ASC_TEXT)

    with pytest.raises(ValueError) as excinfo:
        parsing_eyelink.parse_eyelink(
            filepath,
            patterns=patterns,
        )

    msg, = excinfo.value.args

    expected_substrings = ['invalid pattern', '1']
    for substring in expected_substrings:
        assert substring in msg


@pytest.mark.filterwarnings('ignore:No metadata found.')
@pytest.mark.filterwarnings('ignore:No samples configuration found.')
@pytest.mark.filterwarnings('ignore:No recording configuration found.')
def test_message_example(make_text_file):
    filepath = make_text_file(filename='sub.asc', body=ASC_TEXT_MSGS)

    _, _, _, messages_df = parsing_eyelink.parse_eyelink(
        filepath, messages=True,
    )
    assert_frame_equal(messages_df, MESSAGES_DF)


@pytest.mark.parametrize(
    ('regexps', 'matched_lines'),
    [
        pytest.param([r'^.*ERROR.*$'], [], id='no_match'),
        pytest.param([], None, id='no_regexp'),
        pytest.param([r'^.*TRIAL.*$'], [2, 3, 4, 7, 8, 9], id='match_trials'),
        pytest.param(
            [r'^.*TRIAL.*$', r'^.*PRACTICE.*$'],
            [1, 2, 3, 4, 6, 7, 8, 9], id='match_trials_and_practice',
        ),
        pytest.param([r'^.*\s3.*$'], [4, 9], id='match_trials_ending_in_whitespace_3'),
    ],
)
@pytest.mark.filterwarnings('ignore:No metadata found.')
@pytest.mark.filterwarnings('ignore:No samples configuration found.')
@pytest.mark.filterwarnings('ignore:No recording configuration found.')
def test_message_example_filtered(make_text_file, regexps, matched_lines):
    # When ``messages`` is not bool but a list of strings, these are used to filter the
    # content of the DataFrame.
    filepath = make_text_file(filename='sub.asc', body=ASC_TEXT_MSGS)

    _, _, _, messages_df = parsing_eyelink.parse_eyelink(
        filepath, messages=regexps,
    )

    if matched_lines is None:
        assert messages_df is None
    else:
        assert_frame_equal(messages_df, MESSAGES_DF[matched_lines])


@pytest.mark.parametrize('invalid_regexps', [[r'(.*)', 5], [5], 3.5, 'aword'])
@pytest.mark.filterwarnings('ignore:No metadata found.')
@pytest.mark.filterwarnings('ignore:No samples configuration found.')
@pytest.mark.filterwarnings('ignore:No recording configuration found.')
def test_message_faulty_messages_value(make_text_file, invalid_regexps):
    filepath = make_text_file(filename='sub.asc', body=ASC_TEXT_MSGS)

    with pytest.raises(
            ValueError,
            match=r'Make sure to pass either a bool or a list of regular expressions as '
                  r'strings\. Received',
    ):
        parsing_eyelink.parse_eyelink(filepath, messages=invalid_regexps)


@pytest.mark.parametrize(
    ('metadata', 'expected_version', 'expected_model'),
    [
        pytest.param(
            '** VERSION: EYELINK II 1\n'
            '** EYELINK II CL v6.12 Feb  1 2018 (EyeLink Portable Duo)',
            '6.12',
            'EyeLink Portable Duo',
            id='eye_link_portable_duo',
        ),
        pytest.param(
            '** VERSION: EYELINK II 1\n'
            '** EYELINK II CL v5.12 Feb  1 2018\n',
            '5.12',
            'EyeLink 1000 Plus',
            id='eye_link_1000_plus',
        ),
        pytest.param(
            '** VERSION: EYELINK II 1\n'
            '** EYELINK II CL v4.12 Feb  1 2018',
            '4.12',
            'EyeLink 1000',
            id='eye_link_1000_1',
        ),
        pytest.param(
            '** VERSION: EYELINK II 1\n'
            '** EYELINK II CL v3.12 Feb  1 2018',
            '3.12',
            'EyeLink 1000',
            id='eye_link_1000_2',
        ),
        pytest.param(
            '** VERSION: EYELINK II 1\n'
            '** EYELINK II CL v2.12 Feb  1 2018',
            '2.12',
            'EyeLink II',
            id='eye_link_II',
        ),
        pytest.param(
            '** VERSION: EYELINK REVISION 2.00 (Aug 12 1997)',
            '2.00',
            'EyeLink I',
            id='eye_link_I',
        ),
        pytest.param(
            '** VERSION: nothing\n',
            'unknown',
            'unknown',
            id='unknown_version_1',
        ),
        pytest.param(
            '** VERSION: EYELINK II 1\n'
            '** EYELINK II CL Feb  1 2018 (EyeLink Portable Duo)',
            'unknown',
            'unknown',
            id='unknown_version_2',
        ),
        pytest.param(
            '** TYPE: EDF_FILE BINARY EVENT SAMPLE TAGGED',
            'unknown',
            'unknown',
            id='unknown_version_3',
        ),
    ],
)
@pytest.mark.filterwarnings('ignore:No metadata found.')
@pytest.mark.filterwarnings('ignore:No recording configuration found.')
@pytest.mark.filterwarnings('ignore:No samples configuration found.')
def test_parse_eyelink_version(make_text_file, metadata, expected_version, expected_model):
    filepath = make_text_file(filename='sub.asc', body=metadata)

    _, _, metadata, _ = parsing_eyelink.parse_eyelink(
        filepath,
    )

    assert metadata['version_number'] == expected_version
    assert metadata['model'] == expected_model


@pytest.mark.parametrize(
    ('metadata', 'expected_msg'),
    [
        pytest.param(
            'MSG	2154555 RECCFG CR 1000 2 1 L\n',
            'No metadata found. Please check the file for errors.',
            id='no_metadata',
        ),
        pytest.param(
            '** DATE: Wed Mar  8 09:25:20 2023\n',
            'No recording configuration found.',
            id='no_reccfg',
        ),
        pytest.param(
            'MSG	2154555 RECCFG CR 1000 2 1 L\n'
            'MSG	2154556 RECCFG CR 2000 2 1 L\n',
            r"Found inconsistent values for 'sampling_rate': \['1000', '2000'\]",
            id='inconsistent_sampling_rate_reccfg',
        ),
        pytest.param(
            'SAMPLES	GAZE	LEFT	RIGHT	RATE	1000.00	TRACKING	CR	FILTER	2\n'
            'SAMPLES	GAZE	LEFT	RIGHT	RATE	2000.00	TRACKING	CR	FILTER	2\n',
            r"Found inconsistent values for 'sampling_rate': \['1000.00', '2000.00'\]",
            id='inconsistent_sampling_rate_samples_config',
        ),
        pytest.param(
            'MSG	2154555 RECCFG CR 1000 2 1 L\n'
            'MSG	2154555 GAZE_COORDS 0 0 1919 1079\n'
            'MSG	2154556 RECCFG CR 1000 2 1 L\n'
            'MSG	2154556 GAZE_COORDS 0 0 1023 767\n',
            "Found inconsistent values for 'resolution': "
            r'\[\(1024.0, 768.0\), \(1920.0, 1080.0\)\]',
            id='inconsistent_resolution',
        ),
    ],
)
@pytest.mark.filterwarnings('ignore:No metadata found.')
@pytest.mark.filterwarnings('ignore:No recording configuration found.')
@pytest.mark.filterwarnings('ignore:No samples configuration found.')
def test_metadata_warnings(make_text_file, metadata, expected_msg):
    filepath = make_text_file(filename='sub.asc', body=metadata)

    with pytest.warns(Warning, match=expected_msg):
        _, _, metadata, _ = parsing_eyelink.parse_eyelink(
            filepath,
        )


@pytest.mark.parametrize(
    ('metadata', 'expected_validation', 'expected_calibration'),
    [
        pytest.param(
            'MSG	7045618 !CAL \n'
            '>>>>>>> CALIBRATION (HV9,P-CR) FOR LEFT: <<<<<<<<<\n'
            'MSG	7045618 !CAL Calibration points:  \n'
            'MSG	1076158 !CAL VALIDATION HV9 R RIGHT POOR ERROR 2.40 avg. 6.03 max  '
            'OFFSET 0.19 deg. 4.2,6.3 pix.\n',
            [{
                'error': 'POOR ERROR',
                'grade': 'POOR',
                'tracked_eye': 'RIGHT',
                'num_points': '9',
                'timestamp': 1076158.0,
                'validation_score_avg': '2.40',
                'validation_score_max': '6.03',
            }],
            [{
                'num_points': '9',
                'timestamp': 7045618.0,
                'tracked_eye': 'LEFT',
                'type': 'P-CR',
            }],
            id='cal_timestamp_with_space',
        ),
        pytest.param(
            'MSG	7045618 !CAL VALIDATION HV9 R RIGHT GOOD ERROR 0.5 avg. 0.9 max  '
            'OFFSET 0.19 deg. 4.2,6.3 pix.\n',
            [{
                'error': 'GOOD ERROR',
                'grade': 'GOOD',
                'tracked_eye': 'RIGHT',
                'num_points': '9',
                'timestamp': 7045618.0,
                'validation_score_avg': '0.5',
                'validation_score_max': '0.9',
            }],
            [],
            id='validation_single_decimal_scores',
        ),
        pytest.param(
            'MSG	1076158 !CAL VALIDATION HV9 R RIGHT POOR ERROR 12.37 avg. 25.25 max  '
            'OFFSET 0.19 deg. 4.2,6.3 pix.\n',
            [{
                'error': 'POOR ERROR',
                'grade': 'POOR',
                'tracked_eye': 'RIGHT',
                'num_points': '9',
                'timestamp': 1076158.0,
                'validation_score_avg': '12.37',
                'validation_score_max': '25.25',
            }],
            [],
            id='validation_multi_digit_scores',
        ),
        pytest.param(
            'MSG	1076158 !CAL VALIDATION L ABORTED\n'
            'MSG	1076160 !CAL VALIDATION R ABORTED\n',
            [
                {
                    'timestamp': 1076158.0,
                    'tracked_eye': 'LEFT',
                    'grade': 'ABORTED',
                },
                {
                    'timestamp': 1076160.0,
                    'tracked_eye': 'RIGHT',
                    'grade': 'ABORTED',
                },
            ],
            [],
            id='validation_aborted',
        ),
        pytest.param(
            'MSG	7045618 !CAL\n'
            '>>>>>>> CALIBRATION (HV9,P-CR) FOR LEFT: <<<<<<<<<\n',
            [],
            [{
                'num_points': '9',
                'timestamp': 7045618.0,
                'tracked_eye': 'LEFT',
                'type': 'P-CR',
            }],
            id='cal_timestamp_no_space_no_val',
        ),
        pytest.param(
            'MSG	7045618 !CAL\n'
            'MSG	7045618 !CAL\n',
            [],
            [{'timestamp': 7045618.0}],
            id='cal_timestamp_no_cal_no_val',
        ),
        pytest.param(
            'MSG	7045618 !CAL\n'
            'MSG	7045618 >>>>>>> CALIBRATION (HV9,P-CR) FOR LEFT: <<<<<<<<<\n',
            [],
            [{
                'num_points': '9',
                'timestamp': 7045618.0,
                'tracked_eye': 'LEFT',
                'type': 'P-CR',
            }],
            id='cal_with_msg',
        ),
        pytest.param(
            'MSG	7045618 !CAL\n'
            '>>>>>>> CALIBRATION (HV9,P-CR) FOR LEFT: <<<<<<<<<\n'
            'MSG	7045621 !CAL CALIBRATION HV9 L LEFT    GOOD\n',
            [],
            [{
                'num_points': '9',
                'timestamp': 7045618.0,
                'tracked_eye': 'LEFT',
                'type': 'P-CR',
                'grade': 'GOOD',
            }],
            id='cal_grade_good',
        ),
        pytest.param(
            'MSG	7045618 !CAL\n'
            '>>>>>>> CALIBRATION (HV9,P-CR) FOR LEFT: <<<<<<<<<\n'
            'MSG	7045621 !CAL CALIBRATION HV9 L LEFT    FAILED\n',
            [],
            [{
                'num_points': '9',
                'timestamp': 7045618.0,
                'tracked_eye': 'LEFT',
                'type': 'P-CR',
                'grade': 'FAILED',
            }],
            id='cal_grade_failed',
        ),
        pytest.param(
            'MSG	7045618 !CAL\n'
            '>>>>>>> CALIBRATION (HV9,P-CR) FOR LEFT: <<<<<<<<<\n'
            'MSG	7045618 !CAL\n'
            '>>>>>>> CALIBRATION (HV9,P-CR) FOR RIGHT: <<<<<<<<<\n'
            'MSG	7045621 !CAL CALIBRATION HV9 LR LEFT    GOOD\n'
            'MSG	7045621 !CAL CALIBRATION HV9 LR RIGHT   FAILED\n',
            [],
            [
                {
                    'num_points': '9',
                    'timestamp': 7045618.0,
                    'tracked_eye': 'LEFT',
                    'type': 'P-CR',
                    'grade': 'GOOD',
                },
                {
                    'num_points': '9',
                    'timestamp': 7045618.0,
                    'tracked_eye': 'RIGHT',
                    'type': 'P-CR',
                    'grade': 'FAILED',
                },
            ],
            id='cal_grade_binocular',
        ),
        pytest.param(
            'MSG	7045618 !CAL\n'
            '>>>>>>> CALIBRATION (HV9,P-CR) FOR LEFT: <<<<<<<<<\n'
            'MSG	7045621 !CAL CALIBRATION HV9 LR RIGHT   FAILED\n',
            [],
            [{
                'num_points': '9',
                'timestamp': 7045618.0,
                'tracked_eye': 'LEFT',
                'type': 'P-CR',
            }],
            id='cal_grade_eye_mismatch',
        ),
        pytest.param(
            'MSG	7045618 !CAL\n'
            'MSG	7045621 !CAL CALIBRATION HV9 R RIGHT   FAILED\n',
            [],
            [{
                'timestamp': 7045618.0,
                'grade': 'FAILED',
            }],
            id='cal_grade_without_header',
        ),
    ],
)
@pytest.mark.filterwarnings('ignore:No metadata found.')
@pytest.mark.filterwarnings('ignore:No recording configuration found.')
@pytest.mark.filterwarnings('ignore:No samples configuration found.')
def test_val_cal_eyelink(make_text_file, metadata, expected_validation, expected_calibration):
    filepath = make_text_file(filename='sub.asc', body=metadata)

    _, _, parsed_metadata, _ = parsing_eyelink.parse_eyelink(filepath)

    assert parsed_metadata['calibrations'] == expected_calibration
    assert parsed_metadata['validations'] == expected_validation


def test_check_reccfg_key_warnings_and_behavior():
    """Ensure _check_reccfg_key emits expected warnings and returns correct values."""
    # No recording config -> should warn and return None
    with pytest.warns(UserWarning, match='No recording configuration found.'):
        assert parsing_eyelink._check_reccfg_key([], 'sampling_rate') is None

    # Recording config exists but key missing -> silently return None
    rc = [{'timestamp': '1'}]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        assert parsing_eyelink._check_reccfg_key(rc, 'sampling_rate') is None
        assert len(w) == 0

    # Inconsistent values -> should warn and return None
    rc = [{'sampling_rate': '1000'}, {'sampling_rate': '2000'}]
    with pytest.warns(UserWarning, match="Found inconsistent values for 'sampling_rate'"):
        assert parsing_eyelink._check_reccfg_key(rc, 'sampling_rate') is None

    # Casting failure should return None silently (no warning)
    rc = [{'sampling_rate': 'not_a_number'}]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        assert parsing_eyelink._check_reccfg_key(rc, 'sampling_rate', float) is None
        assert len(w) == 0


def test_check_samples_config_key_warnings_and_casting(make_example_file):
    """Ensure _check_samples_config_key emits expected warnings and casts values."""
    # No samples config -> should warn and return None
    with pytest.warns(UserWarning, match='No samples configuration found.'):
        assert parsing_eyelink._check_samples_config_key([], 'sampling_rate') is None

    # Inconsistent values -> should warn and return None
    sc = [{'sampling_rate': '1000.00'}, {'sampling_rate': '2000.00'}]
    with pytest.warns(UserWarning, match="Found inconsistent values for 'sampling_rate'"):
        assert parsing_eyelink._check_samples_config_key(sc, 'sampling_rate') is None

    # Consistent value should be returned and cast when astype provided
    sc = [{'sampling_rate': '1000.00'}]
    assert parsing_eyelink._check_samples_config_key(sc, 'sampling_rate', float) == 1000.0

    example_asc_monocular_path = make_example_file('eyelink_monocular_example.asc')
    _, _, metadata, _ = parsing_eyelink.parse_eyelink(
        example_asc_monocular_path,
    )

    expected_validation = [{
        'error': 'GOOD ERROR',
        'grade': 'GOOD',
        'tracked_eye': 'LEFT',
        'num_points': '9',
        'timestamp': 2148587.0,
        'validation_score_avg': '0.27',
        'validation_score_max': '0.83',
    }]
    expected_calibration = [{
        'num_points': '9', 'type': 'P-CR', 'tracked_eye': 'LEFT', 'timestamp': 2135819.0,
        'grade': 'GOOD',
    }]

    assert metadata['calibrations'] == expected_calibration
    assert metadata['validations'] == expected_validation


@pytest.mark.filterwarnings('ignore:No metadata found.')
@pytest.mark.filterwarnings('ignore:No recording configuration found.')
@pytest.mark.filterwarnings('ignore:No samples configuration found.')
def test_parse_eyelink_datetime(make_text_file):
    metadata = '** DATE: Wed Mar  8 09:25:20 2023\n'
    expected_datetime = datetime.datetime(2023, 3, 8, 9, 25, 20)

    filepath = make_text_file(filename='sub.asc', body=metadata)

    _, _, parsed_metadata, _ = parsing_eyelink.parse_eyelink(filepath)

    assert parsed_metadata['datetime'] == expected_datetime


@pytest.mark.parametrize(
    ('metadata', 'expected_mount_config'),
    [
        pytest.param(
            'MSG	2154555 RECCFG CR 1000 2 1 L\n'
            'MSG	2154555 ELCLCFG BTABLER\n',
            {
                'mount_type': 'Desktop',
                'head_stabilization': 'stabilized',
                'eyes_recorded': 'binocular / monocular',
                'short_name': 'BTABLER',
            },
            id='desktop_stabilized_binocular',
        ),
        pytest.param(
            'MSG	2154555 RECCFG CR 1000 2 1 L\n'
            'MSG	2154555 ELCLCFG MTABLER\n',
            {
                'mount_type': 'Desktop',
                'head_stabilization': 'stabilized',
                'eyes_recorded': 'monocular',
                'short_name': 'MTABLER',
            },
            id='desktop_stabilized_monocular',
        ),
        pytest.param(
            'MSG	2154555 RECCFG CR 1000 2 1 L\n'
            'MSG	2154555 ELCLCFG RTABLER\n',
            {
                'mount_type': 'Desktop',
                'head_stabilization': 'remote',
                'eyes_recorded': 'monocular',
                'short_name': 'RTABLER',
            },
            id='desktop_remote_monocular',
        ),
        pytest.param(
            'MSG	2154555 RECCFG CR 1000 2 1 L\n'
            'MSG	2154555 ELCLCFG RBTABLER\n',
            {
                'mount_type': 'Desktop',
                'head_stabilization': 'remote',
                'eyes_recorded': 'binocular / monocular',
                'short_name': 'RBTABLER',
            },
            id='desktop_remote_binocular',
        ),
        pytest.param(
            'MSG	2154555 RECCFG CR 1000 2 1 L\n'
            'MSG	2154555 ELCLCFG AMTABLER\n',
            {
                'mount_type': 'Arm Mount',
                'head_stabilization': 'stabilized',
                'eyes_recorded': 'monocular',
                'short_name': 'AMTABLER',
            },
            id='arm_stabilized_monocular',
        ),
        pytest.param(
            'MSG	2154555 RECCFG CR 1000 2 1 L\n'
            'MSG	2154555 ELCLCFG ABTABLER\n',
            {
                'mount_type': 'Arm Mount',
                'head_stabilization': 'stabilized',
                'eyes_recorded': 'binocular / monocular',
                'short_name': 'ABTABLER',
            },
            id='arm_stabilized_binocular',
        ),
        pytest.param(
            'MSG	2154555 RECCFG CR 1000 2 1 L\n'
            'MSG	2154555 ELCLCFG ARTABLER\n',
            {
                'mount_type': 'Arm Mount',
                'head_stabilization': 'remote',
                'eyes_recorded': 'monocular',
                'short_name': 'ARTABLER',
            },
            id='arm_remote_monocular',
        ),
        pytest.param(
            'MSG	2154555 RECCFG CR 1000 2 1 L\n'
            'MSG	2154555 ELCLCFG ABRTABLE\n',
            {
                'mount_type': 'Arm Mount',
                'head_stabilization': 'remote',
                'eyes_recorded': 'binocular / monocular',
                'short_name': 'ABRTABLE',
            },
            id='arm_remote_binocular',
        ),
        pytest.param(
            'MSG	2154555 RECCFG CR 1000 2 1 L\n'
            'MSG	2154555 ELCLCFG BTOWER\n',
            {
                'mount_type': 'Binocular Tower Mount',
                'head_stabilization': 'stabilized',
                'eyes_recorded': 'binocular / monocular',
                'short_name': 'BTOWER',
            },
            id='binocular_tower_stabilized_binocular',
        ),
        pytest.param(
            'MSG	2154555 RECCFG CR 1000 2 1 L\n'
            'MSG	2154555 ELCLCFG TOWER\n',
            {
                'mount_type': 'Tower Mount',
                'head_stabilization': 'stabilized',
                'eyes_recorded': 'monocular',
                'short_name': 'TOWER',
            },
            id='tower_stabilized_monocular',
        ),
        pytest.param(
            'MSG	2154555 RECCFG CR 1000 2 1 L\n'
            'MSG	2154555 ELCLCFG MPRIM\n',
            {
                'mount_type': 'Primate Mount',
                'head_stabilization': 'stabilized',
                'eyes_recorded': 'monocular',
                'short_name': 'MPRIM',
            },
            id='primate_stabilized_binocular',
        ),
        pytest.param(
            'MSG	2154555 RECCFG CR 1000 2 1 L\n'
            'MSG	2154555 ELCLCFG BPRIM\n',
            {
                'mount_type': 'Primate Mount',
                'head_stabilization': 'stabilized',
                'eyes_recorded': 'binocular / monocular',
                'short_name': 'BPRIM',
            },
            id='primate_stabilized_monocular',
        ),
        pytest.param(
            'MSG	2154555 RECCFG CR 1000 2 1 L\n'
            'MSG	2154555 ELCLCFG MLRR\n',
            {
                'mount_type': 'Long-Range Mount',
                'head_stabilization': 'stabilized',
                'eyes_recorded': 'monocular',
                'camera_position': 'level',
                'short_name': 'MLRR',
            },
            id='long_range_level_monocular',
        ),
        pytest.param(
            'MSG	2154555 RECCFG CR 1000 2 1 L\n'
            'MSG	2154555 ELCLCFG BLRR\n',
            {
                'mount_type': 'Long-Range Mount',
                'head_stabilization': 'stabilized',
                'eyes_recorded': 'binocular / monocular',
                'camera_position': 'angled',
                'short_name': 'BLRR',
            },
            id='long_range_angled_binocular',
        ),
        pytest.param(
            'MSG	2154555 RECCFG CR 1000 2 1 L\n'
            'MSG	2154555 ELCLCFG XXXXX\n',
            {
                'mount_type': 'unknown',
                'head_stabilization': 'unknown',
                'eyes_recorded': 'unknown',
                'camera_position': 'unknown',
                'short_name': 'XXXXX',
            },
            id='unknown_mount_config',
        ),
    ],
)
@pytest.mark.filterwarnings('ignore:No samples configuration found.')
def test_parse_eyelink_mount_config(make_text_file, metadata, expected_mount_config):
    filepath = make_text_file(filename='sub.asc', body=metadata)

    _, _, parsed_metadata, _ = parsing_eyelink.parse_eyelink(filepath)

    assert parsed_metadata['mount_configuration'] == expected_mount_config


@pytest.mark.parametrize(
    ('bytestring', 'encoding', 'expected_text'),
    [
        pytest.param(
            b'MSG	2154555 H\xe4user\n',
            'latin1',
            'Häuser',
            id='latin1',
        ),
        pytest.param(
            b'MSG	2154555 H\xc3\xa4user\n',
            'utf-8',
            'Häuser',
            id='utf-8',
        ),
    ],
)
@pytest.mark.filterwarnings('ignore:No recording configuration found.')
@pytest.mark.filterwarnings('ignore:No samples configuration found.')
def test_parse_eyelink_encoding(tmp_path, bytestring, encoding, expected_text):
    filepath = tmp_path / 'sub.asc'
    filepath.write_bytes(bytestring)

    _, _, parsed_metadata, _ = parsing_eyelink.parse_eyelink(
        filepath,
        metadata_patterns=[r'(?P<text>.+)'],
        encoding=encoding,
    )

    assert parsed_metadata['text'] == expected_text


def test_parse_eyelink_binocular_simple(make_text_file):
    """Basic test for parsing a binocular ASC snippet."""
    asc_text = r"""
** TYPE: EDF_FILE BINARY EVENT SAMPLE TAGGED
MSG	1408659 RECCFG CR 1000 2 1 LR
MSG	1408659 ELCLCFG BTABLER
MSG	1408659 GAZE_COORDS 0.00 0.00 1919.00 1079.00
PRESCALER	1
VPRESCALER	1
PUPIL	AREA
EVENTS	GAZE	LEFT	RIGHT	RATE	1000.00	TRACKING	CR	FILTER	2
SAMPLES	GAZE	LEFT	RIGHT	RATE	1000.00	TRACKING	CR	FILTER	2
START	1408660 	LEFT	RIGHT	SAMPLES	EVENTS
1408660	 964.3	 541.5	 288.0	 960.5	 538.8	 305.0	.....
1408661	 964.5	 542.2	 288.0	 960.4	 539.5	 306.0	.....
1408662	 964.9	 543.0	 288.0	 960.3	 540.4	 307.0	.....
SFIX L   1408667
SFIX R   1408667
1408667	 963.7	 543.1	 288.0	 959.3	 538.6	 306.0	.....
1408782	 966.9	 565.5	 276.0	 949.4	 545.5	 308.0	.....
1408783	 970.7	 580.5	 271.0	 945.7	 540.8	 308.0	.....
1408784	 974.4	 594.8	 266.0	 942.4	 538.1	 307.0	.....
1408785	 976.7	 604.8	 262.0	 938.9	 540.1	 305.0	.....
1408786	 976.7	 604.8	 262.0	 935.1	 549.1	 303.0	.....
SBLINK L 1408787
1408787	  .	  .	   0.0	 933.4	 568.2	 298.0	.C...
1408788	  .	  .	   0.0	 934.1	 597.2	 289.0	.C...
1408789	  .	  .	   0.0	 937.7	 634.5	 276.0	.C...
1408790	  .	  .	   0.0	 941.1	 661.7	 266.0	.C...
1408791	  .	  .	   0.0	 942.9	 675.4	 259.0	.C...
1408792	  .	  .	   0.0	 942.9	 675.4	 259.0	.C...
SBLINK R 1408793
1408793	  .	  .	   0.0	  .	  .	   0.0	.C.C.
1408794	  .	  .	   0.0	  .	  .	   0.0	.C.C.
1408795	  .	  .	   0.0	  .	  .	   0.0	.C.C.
END	1408795 	SAMPLES	EVENTS	RES	 38.54	 31.12
"""

    filepath = make_text_file(filename='sub_binoc.asc', body=asc_text)

    gaze_df, event_df, metadata, _ = parsing_eyelink.parse_eyelink(filepath)

    assert isinstance(gaze_df, pl.DataFrame)

    # Assert exact binocular sample values (times and left/right coords/pupils)
    expected_gaze = pl.from_dict(
        {
            'time': [
                1408660.0, 1408661.0, 1408662.0, 1408667.0,
                1408782.0, 1408783.0, 1408784.0, 1408785.0, 1408786.0,
                1408787.0, 1408788.0, 1408789.0, 1408790.0, 1408791.0, 1408792.0,
                1408793.0, 1408794.0, 1408795.0,
            ],
            'x_left_pix': [
                964.3, 964.5, 964.9, 963.7,
                966.9, 970.7, 974.4, 976.7, 976.7,
                np.nan, np.nan, np.nan, np.nan, np.nan, np.nan,
                np.nan, np.nan, np.nan,
            ],
            'y_left_pix': [
                541.5, 542.2, 543.0, 543.1,
                565.5, 580.5, 594.8, 604.8, 604.8,
                np.nan, np.nan, np.nan, np.nan, np.nan, np.nan,
                np.nan, np.nan, np.nan,
            ],
            'pupil_left': [
                288.0, 288.0, 288.0, 288.0,
                276.0, 271.0, 266.0, 262.0, 262.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0,
            ],
            'x_right_pix': [
                960.5, 960.4, 960.3, 959.3,
                949.4, 945.7, 942.4, 938.9, 935.1,
                933.4, 934.1, 937.7, 941.1, 942.9, 942.9,
                np.nan, np.nan, np.nan,
            ],
            'y_right_pix': [
                538.8, 539.5, 540.4, 538.6,
                545.5, 540.8, 538.1, 540.1, 549.1,
                568.2, 597.2, 634.5, 661.7, 675.4, 675.4,
                np.nan, np.nan, np.nan,
            ],
            'pupil_right': [
                305.0, 306.0, 307.0, 306.0,
                308.0, 308.0, 307.0, 305.0, 303.0,
                298.0, 289.0, 276.0, 266.0, 259.0, 259.0,
                0.0, 0.0, 0.0,
            ],
        },
    )

    assert_frame_equal(gaze_df, expected_gaze, check_column_order=False, rel_tol=0)

    assert isinstance(event_df, pl.DataFrame)
    assert 'name' in event_df.columns

    # basic metadata expectations
    assert 'sampling_rate' in metadata
    assert metadata['sampling_rate'] == 1000.0
    # resolution should reflect the GAZE_COORDS line (+1 pixel for each
    # dimension because of 0-based indexing, see
    # https://www.sr-research.com/support/thread-9129.html)
    assert metadata.get('resolution') == (
        1920, 1080,
    ) or metadata.get('resolution') == (
        1920.0, 1080.0,
    )


def test_parse_eyelink_binocular_samples_config_after_calibration(make_text_file):
    """Binocular detection must not be missed when SAMPLES follows a calibration line.

    The SAMPLES config line directly follows an ``!CAL`` calibration-timestamp line, which
    sets the parser's internal cal_timestamp state for the next line. Binocular tracking
    still has to be detected so the samples are parsed into left/right columns instead of
    being misparsed as monocular.
    """
    asc_text = (
        '** TYPE: EDF_FILE BINARY EVENT SAMPLE TAGGED\n'
        'MSG\t1408659 RECCFG CR 1000 2 1 LR\n'
        'MSG\t1408659 ELCLCFG BTABLER\n'
        'MSG\t1408659 GAZE_COORDS 0.00 0.00 1919.00 1079.00\n'
        'EVENTS\tGAZE\tLEFT\tRIGHT\tRATE\t1000.00\tTRACKING\tCR\tFILTER\t2\n'
        'MSG\t1408659 !CAL\n'
        'SAMPLES\tGAZE\tLEFT\tRIGHT\tRATE\t1000.00\tTRACKING\tCR\tFILTER\t2\n'
        'START\t1408660 \tLEFT\tRIGHT\tSAMPLES\tEVENTS\n'
        '1408660\t 964.3\t 541.5\t 288.0\t 960.5\t 538.8\t 305.0\t.....\n'
        '1408661\t 964.5\t 542.2\t 288.0\t 960.4\t 539.5\t 306.0\t.....\n'
        'END\t1408661 \tSAMPLES\tEVENTS\tRES\t 38.54\t 31.12\n'
    )

    filepath = make_text_file(filename='sub_binoc_cal.asc', body=asc_text)

    gaze_df, _, _, _ = parsing_eyelink.parse_eyelink(filepath)

    assert set(gaze_df.columns) == {
        'time', 'x_left_pix', 'y_left_pix', 'pupil_left',
        'x_right_pix', 'y_right_pix', 'pupil_right',
    }
    assert gaze_df['x_left_pix'].to_list() == [964.3, 964.5]
    assert gaze_df['x_right_pix'].to_list() == [960.5, 960.4]


# One recording block per tracked-eye configuration. Each entry maps to the SAMPLES/START/
# RECCFG tokens, the channel values of the sample line, and the expected (left, right) channel
# values for that block after promotion to a binocular layout (the non-tracked eye is null).
# Block times follow the block order, see _eye_change_block_time. See issue #1401.
_EYE_CHANGE_BLOCKS = {
    'left': {
        'reccfg_eye': 'L',
        'samples_eye': 'LEFT',
        'start_eye': 'LEFT',
        'sample': '138.1\t131.0\t778.0\t0.0\t.....',
        'left': (138.1, 131.0, 778.0),
        'right': (None, None, None),
    },
    'right': {
        'reccfg_eye': 'R',
        'samples_eye': 'RIGHT',
        'start_eye': 'RIGHT',
        'sample': '500.0\t400.0\t600.0\t0.0\t.....',
        'left': (None, None, None),
        'right': (500.0, 400.0, 600.0),
    },
    'left_again': {
        'reccfg_eye': 'L',
        'samples_eye': 'LEFT',
        'start_eye': 'LEFT',
        'sample': '150.2\t140.0\t790.0\t0.0\t.....',
        'left': (150.2, 140.0, 790.0),
        'right': (None, None, None),
    },
    'both': {
        'reccfg_eye': 'LR',
        'samples_eye': 'LEFT\tRIGHT',
        'start_eye': 'LEFT\tRIGHT',
        'sample': '964.3\t541.5\t288.0\t960.5\t538.8\t305.0\t.....',
        'left': (964.3, 541.5, 288.0),
        'right': (960.5, 538.8, 305.0),
    },
}


def _eye_change_block_time(index):
    """Return the timestamp of the block at ``index``, increasing with the block order."""
    return 1000 * (index + 1)


def _build_eye_change_asc(block_keys, reccfg_eye=None, with_reccfg=True):
    """Build an ASC file with one recording block per tracked-eye configuration.

    ``reccfg_eye`` replaces the RECCFG eye token of every block, ``with_reccfg=False`` drops
    the RECCFG lines altogether.
    """
    lines = [
        '** VERSION: EYELINK II 1',
        '** DATE: Wed Mar 10 12:00:00 2021',
        'MSG\t1 ELCLCFG BTABLER',
    ]
    for index, key in enumerate(block_keys):
        block = _EYE_CHANGE_BLOCKS[key]
        time = _eye_change_block_time(index)
        if with_reccfg:
            lines.append(f"MSG\t{time} RECCFG CR 1000 2 1 {reccfg_eye or block['reccfg_eye']}")
        lines += [
            f"START\t{time} \t{block['start_eye']}\tSAMPLES\tEVENTS",
            f"SAMPLES\tGAZE\t{block['samples_eye']}\tRATE\t1000.00\tTRACKING\tCR\tFILTER\t2",
            f"{time}\t{block['sample']}",
            f'END\t{time} \tSAMPLES\tEVENTS\tRES\t38.54\t31.12',
        ]
    return '\n'.join(lines) + '\n'


@pytest.mark.parametrize(
    'block_keys',
    [
        pytest.param(['left', 'both'], id='left_to_binocular'),
        pytest.param(['right', 'both'], id='right_to_binocular'),
        pytest.param(['left', 'right'], id='left_to_right'),
        pytest.param(['right', 'left'], id='right_to_left'),
        pytest.param(['both', 'left'], id='binocular_to_left'),
        pytest.param(['both', 'right'], id='binocular_to_right'),
        pytest.param(['left', 'right', 'left_again'], id='left_to_right_to_left'),
    ],
)
def test_parse_eyelink_tracked_eye_change_promotes_to_binocular(make_text_file, block_keys):
    """A tracked-eye change within a file yields a four-channel binocular layout (#1401).

    Every block is routed to its tracked eye, with the non-tracked eye set to null, and the
    metadata reports 'LR' without raising an inconsistency warning.
    """
    asc_text = _build_eye_change_asc(block_keys)
    filepath = make_text_file(filename='sub_eye_change.asc', body=asc_text)

    gaze_df, _, metadata, _ = parsing_eyelink.parse_eyelink(filepath)

    expected = {
        'time': [float(_eye_change_block_time(index)) for index in range(len(block_keys))],
        'x_left_pix': [_EYE_CHANGE_BLOCKS[key]['left'][0] for key in block_keys],
        'y_left_pix': [_EYE_CHANGE_BLOCKS[key]['left'][1] for key in block_keys],
        'pupil_left': [_EYE_CHANGE_BLOCKS[key]['left'][2] for key in block_keys],
        'x_right_pix': [_EYE_CHANGE_BLOCKS[key]['right'][0] for key in block_keys],
        'y_right_pix': [_EYE_CHANGE_BLOCKS[key]['right'][1] for key in block_keys],
        'pupil_right': [_EYE_CHANGE_BLOCKS[key]['right'][2] for key in block_keys],
    }

    assert_frame_equal(gaze_df, pl.from_dict(expected), check_column_order=False, rel_tol=0)
    assert metadata['tracked_eye'] == 'LR'
    assert metadata['recorded_eye'] == 'LR'


def test_parse_eyelink_tracked_eye_change_batches_each_layout(make_text_file):
    """Each SAMPLES block is parsed with its own layout when the tracked eye changes."""
    asc_text = (
        '** VERSION: EYELINK II 1\n'
        '** DATE: Wed Mar 10 12:00:00 2021\n'
        'MSG\t1 ELCLCFG BTABLER\n'
        'MSG\t1000 RECCFG CR 1000 2 1 L\n'
        'START\t1000 \tLEFT\tSAMPLES\tEVENTS\n'
        'SAMPLES\tGAZE\tLEFT\tRATE\t1000.00\tTRACKING\tCR\tFILTER\t2\n'
        '1000\t138.1\t131.0\t778.0\t0.0\t.....\n'
        '1001\t138.2\t131.1\t779.0\t0.0\t.....\n'
        'END\t1001 \tSAMPLES\tEVENTS\tRES\t38.54\t31.12\n'
        'MSG\t2000 RECCFG CR 1000 2 1 R\n'
        'START\t2000 \tRIGHT\tSAMPLES\tEVENTS\n'
        'SAMPLES\tGAZE\tRIGHT\tRATE\t1000.00\tTRACKING\tCR\tFILTER\t2\n'
        '2000\t500.0\t400.0\t600.0\t0.0\t.....\n'
        '2001\t501.0\t401.0\t601.0\t0.0\t.....\n'
        'END\t2001 \tSAMPLES\tEVENTS\tRES\t38.54\t31.12\n'
    )
    filepath = make_text_file(filename='sub_eye_change_batches.asc', body=asc_text)

    gaze_df, _, metadata, _ = parsing_eyelink.parse_eyelink(filepath)

    expected = {
        'time': [1000.0, 1001.0, 2000.0, 2001.0],
        'x_left_pix': [138.1, 138.2, None, None],
        'y_left_pix': [131.0, 131.1, None, None],
        'pupil_left': [778.0, 779.0, None, None],
        'x_right_pix': [None, None, 500.0, 501.0],
        'y_right_pix': [None, None, 400.0, 401.0],
        'pupil_right': [None, None, 600.0, 601.0],
    }

    assert_frame_equal(gaze_df, pl.from_dict(expected), check_column_order=False, rel_tol=0)
    assert metadata['tracked_eye'] == 'LR'


def test_parse_eyelink_same_eye_in_two_blocks_stays_monocular(make_text_file):
    """Two recording blocks tracking the same eye are an ordinary monocular file (#1401)."""
    asc_text = _build_eye_change_asc(['left', 'left_again'])
    filepath = make_text_file(filename='sub_left_twice.asc', body=asc_text)

    gaze_df, _, metadata, _ = parsing_eyelink.parse_eyelink(filepath)

    expected = {
        'time': [1000.0, 2000.0],
        'x_pix': [138.1, 150.2],
        'y_pix': [131.0, 140.0],
        'pupil': [778.0, 790.0],
    }

    assert_frame_equal(gaze_df, pl.from_dict(expected), check_column_order=False, rel_tol=0)
    assert metadata['tracked_eye'] == 'L'
    assert metadata['recorded_eye'] == 'L'


def test_parse_eyelink_tracked_eye_change_with_constant_recorded_eye_warns(make_text_file):
    """A changing SAMPLES eye next to a constant single RECCFG eye is a mismatch (#1401)."""
    asc_text = _build_eye_change_asc(['left', 'right'], reccfg_eye='L')
    filepath = make_text_file(filename='sub_eye_change_reccfg_l.asc', body=asc_text)

    with pytest.warns(Warning, match=r'inconsistent: \[L, LR\]'):
        _, _, metadata, _ = parsing_eyelink.parse_eyelink(filepath)

    assert metadata['tracked_eye'] == 'LR'
    assert metadata['recorded_eye'] == 'L'


def test_parse_eyelink_tracked_eye_change_without_reccfg_warns(make_text_file):
    """A promoted file without any RECCFG line warns like a monocular one (#1401)."""
    asc_text = _build_eye_change_asc(['left', 'right'], with_reccfg=False)
    filepath = make_text_file(filename='sub_eye_change_no_reccfg.asc', body=asc_text)

    with pytest.warns(Warning, match='No recording configuration found.'):
        _, _, metadata, _ = parsing_eyelink.parse_eyelink(filepath)

    assert metadata['tracked_eye'] == 'LR'
    assert metadata['recorded_eye'] is None


@pytest.mark.filterwarnings('ignore:No metadata found.')
# @pytest.mark.filterwarnings('ignore:No recording configuration found.')
# @pytest.mark.filterwarnings('ignore:No samples configuration found.')
def test_tracked_vs_recorded_eye_warning(make_text_file):
    """When RECCFG and SAMPLES report different eyes, a warning should be raised."""
    asc_text = (
        'MSG\t2154555 RECCFG CR 1000 2 1 LR\n'
        'SAMPLES\tGAZE\tRIGHT\tRATE\t1000.00\tTRACKING\tCR\tFILTER\t2\n'
    )

    filepath = make_text_file(filename='sub_mismatch.asc', body=asc_text)

    # The parser maps RECCFG 'LR' -> 'LR' and SAMPLES 'RIGHT' -> 'R', so expect [LR, R]
    with pytest.warns(Warning, match=r'inconsistent: \[LR, R\]'):
        parsing_eyelink.parse_eyelink(filepath)


@pytest.mark.filterwarnings('ignore:No metadata found.')
@pytest.mark.filterwarnings('ignore:No recording configuration found.')
@pytest.mark.filterwarnings('ignore:No samples configuration found.')
def test_sampling_rate_inconsistent_warning(make_text_file):
    """When RECCFG and SAMPLES report different sampling rates, a warning should be raised."""
    asc_text = (
        'MSG\t2154555 RECCFG CR 2000 2 1 L\n'
        'SAMPLES\tGAZE\tLEFT\tRATE\t1000.00\tTRACKING\tCR\tFILTER\t2\n'
    )

    filepath = make_text_file(filename='sub_rate_mismatch.asc', body=asc_text)

    # Depending on internal casting, the warning should contain both values; match the float form
    with pytest.warns(
        Warning,
        match=r"inconsistent values for 'sampling_rate': \[1000\.0, 2000\.0\]",
    ):
        parsing_eyelink.parse_eyelink(filepath)


@pytest.mark.parametrize(
    ('samples_line', 'expected_tracked'),
    [
        ('SAMPLES\tGAZE\tLEFT\tRATE\t1000.00\tTRACKING\tCR\tFILTER\t2\n', 'L'),
        ('SAMPLES\tGAZE\tRIGHT\tRATE\t1000.00\tTRACKING\tCR\tFILTER\t2\n', 'R'),
        ('SAMPLES\tGAZE\tLEFT\tRIGHT\tRATE\t1000.00\tTRACKING\tCR\tFILTER\t2\n', 'LR'),
    ],
)
@pytest.mark.filterwarnings('ignore:No metadata found.')
@pytest.mark.filterwarnings('ignore:No recording configuration found.')
def test_tracked_eye_mapping_from_samples(make_text_file, samples_line, expected_tracked):
    """SAMPLES tracked_eye strings should map to metadata['tracked_eye'] correctly."""
    asc_text = samples_line

    filepath = make_text_file(filename='sub_tracked.asc', body=asc_text)

    _, _, metadata, _ = parsing_eyelink.parse_eyelink(filepath)

    assert metadata['tracked_eye'] == expected_tracked


@pytest.mark.filterwarnings('ignore:No metadata found.')
def test_recording_config_missing_sampling_rate_key(monkeypatch, make_text_file):
    """Simulate a recording_config entry missing 'sampling_rate' to trigger KeyError path."""

    class DummyMatch:
        def groupdict(self):
            # deliberately omit 'sampling_rate' to trigger KeyError in parser
            return {
                'timestamp': '2154555',
                'file_sample_filter': '2',
                'link_sample_filter': '1',
                'tracked_eye': 'L',
                'tracking_mode': 'CR',
            }

    class DummyRegex:
        def match(self, line):
            return DummyMatch() if 'RECCFG' in line else None

    # replace the RECORDING_CONFIG_REGEX with our dummy that returns dict without sampling_rate
    monkeypatch.setattr(parsing_eyelink, 'RECORDING_CONFIG_REGEX', DummyRegex())

    asc_text = (
        'MSG\t2154555 RECCFG CR ??? 2 1 L\n'
        'START\t10000018 \tRIGHT\tSAMPLES\tEVENTS\n'
        'SBLINK R 10000019\n'
        '10000019\t  .\t  .\t   0.0\t 0.0\t...\n'
        'EBLINK R 10000019\t10000020\t2\n'
        'END\t10000020 \tSAMPLES\tEVENTS\tRES\t 38.54\t 31.12\n'
    )

    filepath = make_text_file(filename='sub_missing_rate_key.asc', body=asc_text)

    # Now the parser should warn (e.g. missing samples or sampling rate) and
    # set data-loss metrics to None.
    with pytest.warns(Warning):
        _, _, _, _ = parsing_eyelink.parse_eyelink(filepath)


def test_parse_eyelink_stop_recording_preserves_duration_metadata(make_text_file):
    """A matched START/END pair sets total_recording_duration_ms from message timestamps.

    The file contains no samples, so the expected 1000.0 (END at 1000 ms minus
    START at 0 ms) can only come from the START/END messages.
    """
    content = (
        'MSG 0 RECCFG CR 1000 0 0 LR\n'
        'START 0 RIGHT types\n'
        'END 1000 types RES 0 0\n'
    )

    p = make_text_file(filename='test_stop_recording.asc', body=content)

    # parse_eyelink will emit a metadata warning for this minimal file; capture it
    with pytest.warns(UserWarning):
        _, _, metadata, _ = parsing_eyelink.parse_eyelink(str(p))

    assert metadata['total_recording_duration_ms'] == 1000.0


def test_check_reccfg_key_warns_on_empty_config() -> None:
    # Empty recording_config should produce a warning and return None
    with pytest.warns(UserWarning):
        assert parsing_eyelink._check_reccfg_key([], 'sampling_rate') is None


def test_check_reccfg_key_handles_unorderable_values_with_warning() -> None:
    """Ensure the TypeError in sorting unique values is handled and a warning is emitted.

    We create a recording_config with mixed types (int and str) for the same key so
    that sorted(unique_values) raises TypeError and the code falls back to list(unique_values).
    """
    recording_config: list[dict[str, Any]] = [
        {'sampling_rate': 1000},
        {'sampling_rate': '1000'},
    ]

    with pytest.warns(UserWarning) as w:
        result = parsing_eyelink._check_reccfg_key(recording_config, 'sampling_rate')

    # Function should return None when inconsistent values are found
    assert result is None

    # A warning should have been emitted about inconsistent values
    assert len(w) >= 1
    assert any("Found inconsistent values for 'sampling_rate'" in str(rec.message) for rec in w)


@pytest.mark.parametrize(
    ('event_end', 'event_name'),
    [
        ('EBLINK R 1000\t2000\t3', 'blink'),
        ('EFIX\tR\t1000\t2000\t9\t850.7\t717.5\t714.0', 'fixation'),
        (
            'ESACC\tR\t1000\t2000\t12\t850.7\t717.5\t850.7\t717.5\t19.00\t590',
            'saccade',
        ),
        # Left eye variants
        ('EBLINK L 1000\t2000\t3', 'blink'),
        ('EFIX\tL\t1000\t2000\t9\t850.7\t717.5\t714.0', 'fixation'),
        (
            'ESACC\tL\t1000\t2000\t12\t850.7\t717.5\t850.7\t717.5\t19.00\t590',
            'saccade',
        ),
    ],
)
def test_unmatched_event_end_uses_current_context_and_warns(
    make_text_file, event_end, event_name,
):
    """Unmatched end events should not crash, should warn, and should preserve pattern columns.

    We set task=B and trial_id=42 via MSG patterns before the unmatched end line.
    The event row should include these values in the additional columns.
    """
    header = (
        '** DATE: Wed Mar  8 09:25:20 2023\n'
        '** TYPE: EDF_FILE BINARY EVENT SAMPLE TAGGED\n'
        '** VERSION: EYELINK II 1\n'
        'MSG\t0 RECCFG CR 1000 0 0 R\n'
        'SAMPLES\tGAZE\tRIGHT\tRATE\t1000.00\tTRACKING\tCR\tFILTER\t0\n'
        'START\t0 \tRIGHT\tSAMPLES\tEVENTS\n'
        'MSG 1 START_B\n'
        'MSG 2 START_TRIAL_42\n'
    )
    # No matching start event; directly write an end event line
    body = event_end + '\nEND\t2001 \tSAMPLES\tEVENTS\tRES\t 38.54\t 31.12\n'

    filepath = make_text_file(filename='unmatched.asc', header=header, body=body)

    patterns = [
        {'pattern': 'START_B', 'column': 'task', 'value': 'B'},
        r'START_TRIAL_(?P<trial_id>\d+)',
    ]

    # Expect a warning about missing start marker
    with pytest.warns(UserWarning) as warn:
        _, event_df, _, _ = parsing_eyelink.parse_eyelink(filepath, patterns=patterns)

    assert len(event_df) == 1
    assert event_df['name'][0] == f'{event_name}_eyelink'
    # additional columns should be preserved from current context
    assert event_df['task'][0] == 'B'
    assert event_df['trial_id'][0] == '42'

    # Check a warning mentioning missing start and onset/offset
    messages = [str(rec.message) for rec in warn]
    assert any('Missing start marker before end for event' in m for m in messages)
    assert any(event_name in m for m in messages)


@pytest.mark.parametrize(
    ('eye', 'onset', 'offset'),
    [
        ('R', 100, 200),
        ('L', 100, 200),
        ('R', 0, 1),
        ('L', 250, 275),
    ],
)
def test_unmatched_blink_no_patterns_warns_and_records_param(make_text_file, eye, onset, offset):
    """Unmatched blink end without patterns should warn and record event for both eyes.

    Parametrized over left/right eyes and multiple onset/offset pairs to ensure
    robust behavior without relying on pattern-derived additional columns.
    """
    samples_eye = 'RIGHT' if eye == 'R' else 'LEFT'
    header = (
        '** DATE: Wed Mar  8 09:25:20 2023\n'
        '** TYPE: EDF_FILE BINARY EVENT SAMPLE TAGGED\n'
        f'MSG\t0 RECCFG CR 1000 0 0 {"R" if eye == "R" else "L"}\n'
        f'SAMPLES\tGAZE\t{samples_eye}\tRATE\t1000.00\tTRACKING\tCR\tFILTER\t0\n'
        f'START\t0 \t{samples_eye}\tSAMPLES\tEVENTS\n'
    )

    body = (
        f'EBLINK {eye} {onset}\t{offset}\t3\n'
        f'END\t{offset + 1} \tSAMPLES\tEVENTS\tRES\t 0\t 0\n'
    )

    filepath = make_text_file(
        filename=f'unmatched_no_patterns_{eye}_{onset}_{offset}.asc',
        header=header, body=body,
    )

    with pytest.warns(UserWarning) as warn:
        _, event_df, _, _ = parsing_eyelink.parse_eyelink(filepath)

    assert len(event_df) == 1
    assert event_df['name'][0] == 'blink_eyelink'
    expected_eye = 'right' if eye == 'R' else 'left'
    assert event_df['eye'][0] == expected_eye
    assert event_df['onset'][0] == float(onset)
    assert event_df['offset'][0] == float(offset)
    assert event_df['duration'][0] == 3.0

    messages = [str(rec.message) for rec in warn]
    assert any('Missing start marker before end for event' in m for m in messages)


@pytest.mark.parametrize(
    ('reccfg_line', 'has_event_filters', 'tracked_eye'),
    [
        # normal RECCFG without event filter fields
        ('MSG\t0 RECCFG CR 1000 2 1 L\n', False, 'L'),
        ('MSG\t0 RECCFG CR 1000 2 1 R\n', False, 'R'),
        ('MSG\t0 RECCFG CR 1000 2 1 LR\n', False, 'LR'),
        ('MSG\t0 RECCFG CR 1000 2 1\n', False, None),
        # extended RECCFG with file_event_filter and link_event_filter present
        ('MSG\t0 RECCFG CR 1000 2 1 2 1 L\n', True, 'L'),
        ('MSG\t0 RECCFG CR 1000 2 1 2 1 R\n', True, 'R'),
        ('MSG\t0 RECCFG CR 1000 2 1 2 1 LR\n', True, 'LR'),
        ('MSG\t0 RECCFG CR 1000 2 1 2 1 \n', True, None),
    ],
)
@pytest.mark.filterwarnings('ignore:No metadata found.')
@pytest.mark.filterwarnings('ignore:No samples configuration found.')
def test_reccfg_with_optional_fields_parses(
    make_text_file, reccfg_line, has_event_filters, tracked_eye,
):
    """RECCFG lines with and without optional event filters should parse without error.

    Regression test for RECCFG lines of the form:
    MSG xxxxxx RECCFG CR 1000 2 1 2 1 R
    """
    asc_text = reccfg_line

    filepath = make_text_file(filename='sub_reccfg.asc', body=asc_text)

    # Should parse without any warning about missing recording configuration
    _, _, metadata, _ = parsing_eyelink.parse_eyelink(filepath)

    # Ensure we captured a recording_config in metadata
    rec_cfg_list = metadata.get('recording_config', [])
    assert isinstance(rec_cfg_list, list) and len(rec_cfg_list) == 1

    rec_cfg = rec_cfg_list[0]
    # Common fields
    assert rec_cfg['tracking_mode'] == 'CR'
    assert rec_cfg['sampling_rate'] == '1000'
    assert rec_cfg['file_sample_filter'] in {'0', '1', '2'}
    assert rec_cfg['link_sample_filter'] in {'0', '1', '2'}

    # Optional fields
    if has_event_filters:
        assert rec_cfg.get('file_event_filter') in {'0', '1', '2'}
        assert rec_cfg.get('link_event_filter') in {'0', '1', '2'}
    else:
        assert rec_cfg.get('file_event_filter') is None
        assert rec_cfg.get('link_event_filter') is None
    assert rec_cfg.get('tracked_eye') == tracked_eye


@pytest.mark.filterwarnings('ignore:No metadata found.')
@pytest.mark.filterwarnings('ignore:No samples configuration found.')
def test_gaze_coords_without_reccfg_warns_and_skips(make_text_file):
    """GAZE_COORDS before any RECCFG should warn and not crash."""
    asc_text = 'MSG\t12345 GAZE_COORDS 0 0 1919 1079\n'

    filepath = make_text_file(filename='sub_gaze_only.asc', body=asc_text)

    with pytest.warns(
        UserWarning,
        match='GAZE_COORDS encountered before any RECCFG|No recording configuration found',
    ):
        _, _, metadata, _ = parsing_eyelink.parse_eyelink(filepath)

    assert metadata.get('recording_config', []) == []


@pytest.mark.filterwarnings('ignore:No metadata found.')
@pytest.mark.filterwarnings('ignore:No samples configuration found.')
def test_parse_eyelink_event_matching_and_context(make_text_file):
    """Test EyeLink event matching and context association.

    This test covers several scenarios:
    1. Normal event matching (paired SFIX/EFIX)
    2. Orphaned event end (EFIX without SFIX) - should warn and use context from end timestamp
    3. Orphaned event start (SFIX without EFIX) - should be ignored in the final event list
    4. Early event occurring before any pattern matches - context should be None
    5. Correct association of metadata context based on event matching state
    """
    asc_content = """MSG 10 RECCFG CR 1000 2 1 L
MSG 10 GAZE_COORDS 0.00 0.00 1279.00 1023.00
START 100 LEFT
EFIX L 120 150 30 1.0 1.0 100
MSG 200 start_recording_trial_1_stimulus_img1_page_1
SFIX L 210
EFIX L 210 250 40 2.0 2.0 200
MSG 300 stop_recording_
SFIX L 310
END 400 SAMPLES EVENTS RES 0 0
"""
    filepath = make_text_file('event_matching.asc', body=asc_content)

    patterns = [
        r'start_recording_(?P<trial>trial_\d+)_stimulus_(?P<stimulus>[^_]+)_page_(?P<page>\d+)',
        {'pattern': r'stop_recording_', 'column': 'trial', 'value': None},
        {'pattern': r'start_recording_', 'column': 'activity', 'value': 'reading'},
    ]

    with pytest.warns(UserWarning, match='Missing start marker before end for event'):
        _, event_df, _, _ = parsing_eyelink.parse_eyelink(filepath, patterns=patterns)

    # expect 2 finished events:
    # 1. The orphaned EFIX (onset 120, offset 150)
    # 2. The matched EFIX (onset 210, offset 250)
    # Note: SFIX L 310 is orphaned (no end before END/EOF)
    assert len(event_df) == 2

    # 1. Orphaned early event
    assert event_df['name'][0] == 'fixation_eyelink'
    assert event_df['onset'][0] == 120.0
    assert event_df['offset'][0] == 150.0
    # these should be None
    assert event_df['trial'][0] is None
    assert event_df['stimulus'][0] is None
    assert event_df['activity'][0] is None

    # 2. Matched event
    assert event_df['name'][1] == 'fixation_eyelink'
    assert event_df['onset'][1] == 210.0
    assert event_df['offset'][1] == 250.0
    assert event_df['trial'][1] == 'trial_1'
    assert event_df['stimulus'][1] == 'img1'
    assert event_df['activity'][1] == 'reading'


@pytest.mark.filterwarnings('ignore:No metadata found.')
@pytest.mark.filterwarnings('ignore:No samples configuration found.')
def test_parse_eyelink_overlapping_context(make_text_file):
    """Test how context is handled when it changes between start and end of an event."""
    asc_content = """MSG 10 RECCFG CR 1000 2 1 L
MSG 10 GAZE_COORDS 0.00 0.00 1279.00 1023.00
START 100 LEFT
SFIX L 200
MSG 250 start_trial_1
EFIX L 200 300 100 1.0 1.0 100
END 400 SAMPLES EVENTS RES 0 0
"""
    filepath = make_text_file('overlap_context.asc', body=asc_content)

    patterns = [
        r'start_trial_(?P<trial>\d+)',
    ]

    _, event_df, _, _ = parsing_eyelink.parse_eyelink(filepath, patterns=patterns)

    assert len(event_df) == 1
    # 1. SFIX L 200 matches. current_event_additional is set to {trial: None}
    # 2. MSG 250 matches. current_additional is set to {trial: 1}
    # 3. EFIX L 200 300 matches. It uses the context stored at START.
    assert event_df['trial'][0] is None


@pytest.mark.parametrize(
    ('line', 'expected'),
    [
        ('SFIX L 100', ('fixation', 'left', 100.0)),
        ('SFIX R 100', ('fixation', 'right', 100.0)),
        ('SSACC L 100', ('saccade', 'left', 100.0)),
        ('SSACC R 100', ('saccade', 'right', 100.0)),
        ('SBLINK L 100', ('blink', 'left', 100.0)),
        ('SBLINK R 100', ('blink', 'right', 100.0)),
        ('INVALID', None),
    ],
)
def test_parse_eyelink_event_start_helper(line, expected):
    assert parsing_eyelink.parse_eyelink_event_start(line) == expected


@pytest.mark.parametrize(
    ('line', 'expected'),
    [
        ('EFIX L 100 200 101 1.0 1.0 100', ('fixation', 'left', 100.0, 200.0, 101.0)),
        ('EFIX R 100 200 101 1.0 1.0 100', ('fixation', 'right', 100.0, 200.0, 101.0)),
        ('ESACC L 100 200 101 1.0 1.0 2.0 2.0 1.0 100', ('saccade', 'left', 100.0, 200.0, 101.0)),
        ('ESACC R 100 200 101 1.0 1.0 2.0 2.0 1.0 100', ('saccade', 'right', 100.0, 200.0, 101.0)),
        ('EBLINK L 100 200 101', ('blink', 'left', 100.0, 200.0, 101.0)),
        ('EBLINK R 100 200 101', ('blink', 'right', 100.0, 200.0, 101.0)),
        ('INVALID', None),
    ],
)
def test_parse_eyelink_event_end_helper(line, expected):
    assert parsing_eyelink.parse_eyelink_event_end(line) == expected


@pytest.mark.parametrize(
    ('configs', 'key', 'astype', 'expected_value', 'expected_warning'),
    [
        pytest.param([], 'key', None, None, 'No samples configuration found.', id='empty'),
        pytest.param(
            [{'key': '1000'}, {'key': '500'}], 'key', None, None,
            'Found inconsistent values', id='inconsistent',
        ),
        pytest.param([{'key': '1000'}], 'key', float, 1000.0, None, id='cast'),
        pytest.param([{'key': '1000'}], 'key', None, '1000', None, id='no_cast'),
    ],
)
def test_check_samples_config_key_helper(configs, key, astype, expected_value, expected_warning):
    """Test EyeLink samples config key check."""
    if expected_warning:
        with pytest.warns(UserWarning, match=expected_warning):
            assert parsing_eyelink._check_samples_config_key(
                configs, key, astype=astype,
            ) == expected_value
    else:
        assert parsing_eyelink._check_samples_config_key(
            configs, key, astype=astype,
        ) == expected_value


@pytest.mark.parametrize(
    ('configs', 'key', 'astype', 'expected_value', 'expected_warning'),
    [
        pytest.param([], 'key', None, None, 'No recording configuration found.', id='empty'),
        pytest.param([{'other': 'value'}], 'key', None, None, None, id='missing_key'),
        pytest.param(
            [{'key': '1000'}, {'key': '500'}], 'key', None, None,
            'Found inconsistent values', id='inconsistent',
        ),
        pytest.param(
            [{'key': 1000}, {'key': '500'}], 'key', None, None,
            'Found inconsistent values', id='unorderable_inconsistent',
        ),
        pytest.param([{'key': 'abc'}], 'key', float, None, None, id='cast_fail'),
    ],
)
def test_check_reccfg_key_helper(configs, key, astype, expected_value, expected_warning):
    """Test EyeLink recording config key check."""
    if expected_warning:
        with pytest.warns(UserWarning, match=expected_warning):
            assert parsing_eyelink._check_reccfg_key(configs, key, astype=astype) == expected_value
    else:
        assert parsing_eyelink._check_reccfg_key(configs, key, astype=astype) == expected_value


def test_parse_tracked_eye_layout_helper_raises_on_unknown_token():
    """An eye token outside the SAMPLES regex alternatives raises instead of mislabelling."""
    with pytest.raises(ValueError, match="Unknown tracked-eye token 'BOTH'"):
        parsing_eyelink._parse_tracked_eye_layout('BOTH')


@pytest.mark.filterwarnings('ignore:No metadata found.')
@pytest.mark.filterwarnings('ignore:No samples configuration found.')
def test_parse_eyelink_unmatched_stop_recording_warns(make_text_file):
    """Test that a STOP recording message without a START message warns."""
    asc_content = """MSG 10 RECCFG CR 1000 2 1 L
END 20 SAMPLES EVENTS RES 0 0
"""
    filepath = make_text_file('unmatched_stop.asc', body=asc_content)

    with pytest.warns(UserWarning, match='END recording message without associated START'):
        parsing_eyelink.parse_eyelink(filepath)


@pytest.mark.filterwarnings('ignore:No metadata found.')
@pytest.mark.filterwarnings('ignore:No samples configuration found.')
def test_parse_eyelink_second_unmatched_stop_recording_warns(make_text_file):
    """Test that a second STOP recording message cannot reuse an earlier START message."""
    asc_content = """MSG 10 RECCFG CR 1000 2 1 L
START 15 SAMPLES EVENTS
END 20 SAMPLES EVENTS RES 0 0
END 30 SAMPLES EVENTS RES 0 0
"""
    filepath = make_text_file('second_unmatched_stop.asc', body=asc_content)

    with pytest.warns(UserWarning, match='END recording message without associated START'):
        parsing_eyelink.parse_eyelink(filepath)


@pytest.mark.parametrize(
    ('asc_body', 'expected_res', 'expected_recorded_by', 'extend_resolution'),
    [
        pytest.param(
            """MSG 10 RECCFG CR 1000 2 1 L
MSG 20 DISPLAY_COORDS 0 0 1279 1023
MSG 30 GAZE_COORDS 0.00 0.00 1279.00 1023.00
""",
            (1280.0, 1024.0),
            '',
            None,
            id='odd_resolution_increment',
        ),
        pytest.param(
            """MSG 10 RECCFG CR 1000 2 1 L
MSG 20 DISPLAY_COORDS 0 0 1280 1024
MSG 30 GAZE_COORDS 0.00 0.00 1280.00 1024.00
""",
            (1281.0, 1025.0),
            '',
            None,
            id='even_resolution_increment',
        ),
        pytest.param(
            """** RECORDED BY libeyelink.py
MSG 10 RECCFG CR 1000 2 1 L
MSG 20 DISPLAY_COORDS 0 0 1279 1023
MSG 30 GAZE_COORDS 0.00 0.00 1279.00 1023.00
""",
            (1279.0, 1023.0),
            'libeyelink.py',
            None,
            id='libeyelink_odd_no_increment',
        ),
        pytest.param(
            """** RECORDED BY libeyelink.py
MSG 10 RECCFG CR 1000 2 1 L
MSG 20 DISPLAY_COORDS 0 0 1280 1024
MSG 30 GAZE_COORDS 0.00 0.00 1280.00 1024.00
""",
            (1280.0, 1024.0),
            'libeyelink.py',
            None,
            id='libeyelink_even_no_increment',
        ),
        pytest.param(
            """** RECORDED BY some_user
MSG 10 RECCFG CR 1000 2 1 L
MSG 20 DISPLAY_COORDS 0 0 1279 1023
MSG 30 GAZE_COORDS 0.00 0.00 1279.00 1023.00
""",
            (1280.0, 1024.0),
            'some_user',
            None,
            id='other_user_odd_increment',
        ),
        pytest.param(
            """** RECORDED BY some_user
MSG 10 RECCFG CR 1000 2 1 L
MSG 20 DISPLAY_COORDS 0 0 1280 1024
MSG 30 GAZE_COORDS 0.00 0.00 1280.00 1024.00
""",
            (1281.0, 1025.0),
            'some_user',
            None,
            id='other_user_even_increment',
        ),
        pytest.param(
            """** RECORDED BY some_user
MSG 10 RECCFG CR 1000 2 1 L
MSG 20 DISPLAY_COORDS 0 0 1279 1023
MSG 30 GAZE_COORDS 0.00 0.00 1279.00 1023.00
""",
            (1280.0, 1024.0),
            'some_user',
            True,
            id='force_extend_true',
        ),
        pytest.param(
            """** RECORDED BY some_user
MSG 10 RECCFG CR 1000 2 1 L
MSG 20 DISPLAY_COORDS 0 0 1279 1023
MSG 30 GAZE_COORDS 0.00 0.00 1279.00 1023.00
""",
            (1279.0, 1023.0),
            'some_user',
            False,
            id='force_extend_false',
        ),
        pytest.param(
            """** RECORDED BY libeyelink.py
MSG 10 RECCFG CR 1000 2 1 L
MSG 20 DISPLAY_COORDS 0 0 1279 1023
MSG 30 GAZE_COORDS 0.00 0.00 1279.00 1023.00
""",
            (1280.0, 1024.0),
            'libeyelink.py',
            True,
            id='libeyelink_force_extend_true',
        ),
    ],
)
@pytest.mark.filterwarnings('ignore:No metadata found.')
@pytest.mark.filterwarnings('ignore:No samples configuration found.')
def test_parse_eyelink_resolution_handling(
        make_text_file, asc_body, expected_res, expected_recorded_by, extend_resolution,
):
    """Test EyeLink GAZE_COORDS resolution handling (increments for odd values)."""
    filepath = make_text_file('res_test.asc', body=asc_body)
    _, _, metadata, _ = parsing_eyelink.parse_eyelink(
        filepath, extend_resolution=extend_resolution,
    )
    res = metadata['recording_config'][0]['resolution']
    assert res == expected_res
    if expected_recorded_by:
        assert metadata['recorded_by'] == expected_recorded_by
    else:
        assert 'recorded_by' not in metadata


@pytest.mark.filterwarnings('ignore:No metadata found.')
@pytest.mark.filterwarnings('ignore:No samples configuration found.')
def test_parse_eyelink_no_patterns_empty_additional_columns(make_text_file):
    """Test parse_eyelink without patterns, covering empty additional_columns branches."""
    asc_content = """MSG 10 RECCFG CR 1000 2 1 L
START 100 LEFT SAMPLES EVENTS
SFIX L 110
EFIX L 110 150 40 1.0 1.0 100
EFIX L 160 200 40 2.0 2.0 200
END 300 SAMPLES EVENTS RES 0 0
"""
    filepath = make_text_file('no_patterns.asc', body=asc_content)

    # calling without patterns -> additional_columns will be an empty set
    with pytest.warns(UserWarning, match='Missing start marker'):
        _, event_df, _, _ = parsing_eyelink.parse_eyelink(filepath, patterns=None)

    assert len(event_df) == 2
    assert 'trial' not in event_df.columns


@pytest.mark.parametrize(
    ('asc_content', 'expected_warning_match'),
    [
        pytest.param(
            """MSG 10 RECCFG CR 1000 2 1 L
SAMPLES GAZE LEFT RATE 500.00
START 100 LEFT SAMPLES EVENTS
END 200 SAMPLES EVENTS RES 0 0
""",
            'give inconsistent values for \'sampling_rate\'',
            id='inconsistent_sampling_rate',
        ),
        pytest.param(
            """MSG 10 RECCFG CR 1000 2 1 L
SAMPLES GAZE RIGHT RATE 1000.00
START 100 RIGHT SAMPLES EVENTS
END 200 SAMPLES EVENTS RES 0 0
""",
            'recorded eye in the recording configuration message',
            id='inconsistent_eye',
        ),
    ],
)
@pytest.mark.filterwarnings('ignore:No metadata found.')
@pytest.mark.filterwarnings('ignore:No samples configuration found.')
def test_parse_eyelink_warnings(make_text_file, asc_content, expected_warning_match):
    """Test various EyeLink parser warnings."""
    filepath = make_text_file('warnings_test.asc', body=asc_content)
    with pytest.warns(UserWarning, match=expected_warning_match):
        parsing_eyelink.parse_eyelink(filepath)


@pytest.mark.parametrize(
    ('messages_param', 'expected_result'),
    [
        pytest.param(['MESSAGE_.*'], ['MESSAGE_A', 'MESSAGE_B'], id='regex_list'),
        pytest.param(
            True, [
                'RECCFG CR 1000 2 1 L', 'MESSAGE_A',
                'MESSAGE_B', 'OTHER',
            ], id='bool_true',
        ),
    ],
)
@pytest.mark.filterwarnings('ignore:No metadata found.')
@pytest.mark.filterwarnings('ignore:No samples configuration found.')
def test_parse_eyelink_messages_filtering(make_text_file, messages_param, expected_result):
    """Test messages filtering in parse_eyelink."""
    asc_content = """MSG 10 RECCFG CR 1000 2 1 L
MSG 20 MESSAGE_A
MSG 30 MESSAGE_B
MSG 40 OTHER
"""
    filepath = make_text_file('msg_filter.asc', body=asc_content)
    _, _, _, msg_df = parsing_eyelink.parse_eyelink(filepath, messages=messages_param)

    assert len(msg_df) == len(expected_result)
    for i, content in enumerate(expected_result):
        assert msg_df['content'][i] == content


@pytest.mark.parametrize(
    ('messages_param', 'expected_error_match'),
    [
        pytest.param(123, 'Make sure to pass either a bool or a list', id='invalid_type'),
        pytest.param([123], 'Make sure to pass either a bool or a list', id='list_invalid_content'),
    ],
)
@pytest.mark.filterwarnings('ignore:No metadata found.')
@pytest.mark.filterwarnings('ignore:No samples configuration found.')
def test_parse_eyelink_messages_parameter_validation(
        make_text_file, messages_param, expected_error_match,
):
    """Test validation of the 'messages' parameter in parse_eyelink."""
    asc_content = 'MSG 10 RECCFG CR 1000 2 1 L'
    filepath = make_text_file('msg_val.asc', body=asc_content)

    with pytest.raises(ValueError, match=expected_error_match):
        parsing_eyelink.parse_eyelink(filepath, messages=messages_param)


@pytest.mark.parametrize(
    ('line', 'expected'),
    [
        pytest.param('MSG 123', {'val': '123'}, id='msg_match'),
        pytest.param('FIX 456', {'fix_col': 'fixed'}, id='fix_match'),
        pytest.param('OTHER', {}, id='no_match'),
    ],
)
def test_check_patterns(line, expected):
    """Test _check_patterns function."""
    compiled_patterns = [
        {'pattern': re.compile(r'MSG (?P<val>\d+)'), 'column': 'col'},
        {'pattern': re.compile(r'FIX (?P<val>\d+)'), 'column': 'fix_col', 'value': 'fixed'},
    ]
    assert _check_patterns(line, compiled_patterns) == expected
