# Copyright (c) 2023-2027 The pymovements Project Authors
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
"""Test read from eyelink asc files."""
import io
import re
import warnings
from datetime import timedelta

import polars as pl
import pytest
import yaml
from polars.testing import assert_frame_equal
from polars.testing import assert_series_equal

from pymovements import DatasetLibrary
from pymovements import Experiment
from pymovements import EyeTracker
from pymovements import Screen
from pymovements.gaze import from_asc


@pytest.mark.parametrize(
    ('header', 'body', 'kwargs', 'expected_samples'),
    [
        pytest.param(
            '',
            '\n',
            {'patterns': 'eyelink'},
            pl.DataFrame(
                schema={'time': pl.Int64, 'pupil': pl.Float64, 'pixel': pl.List(pl.Float64)},
            ),
            marks=[
                pytest.mark.filterwarnings('ignore:.*No metadata.*:UserWarning'),
                pytest.mark.filterwarnings('ignore:.*No mount configuration.*:UserWarning'),
                pytest.mark.filterwarnings('ignore:.*No recording configuration.*:UserWarning'),
                pytest.mark.filterwarnings('ignore:.*No samples configuration.*:UserWarning'),
                pytest.mark.filterwarnings('ignore:.*No screen resolution.*:UserWarning'),
                pytest.mark.filterwarnings('ignore:.*No sampling rate found.*:UserWarning'),
                pytest.mark.filterwarnings(
                    'ignore:.*No tracked eye information found.*:UserWarning',
                ),
                pytest.mark.filterwarnings('ignore:.*No eye tracker vendor found.*:UserWarning'),
                pytest.mark.filterwarnings('ignore:.*No eye tracker model found.*:UserWarning'),
                pytest.mark.filterwarnings(
                    'ignore:.*No eye tracker software version found.*:UserWarning',
                ),
            ],
            id='empty_file',
        ),

    ],
)
def test_from_asc_has_expected_samples(
        header, body, kwargs, expected_samples, make_text_file,
):
    filepath = make_text_file('test_eyelink.asc', header=header, body=body)
    gaze = from_asc(filepath, **kwargs)

    if 'time' in expected_samples.columns:
        expected_samples = expected_samples.with_columns(
            (pl.col('time') * 1000).round().cast(pl.Duration('us')),
        )
    assert_frame_equal(gaze.samples, expected_samples, check_column_order=False)


@pytest.mark.parametrize(
    ('filename', 'kwargs', 'expected_samples'),
    [
        pytest.param(
            'eyelink_monocular_example.asc',
            {'patterns': 'eyelink'},
            pl.from_dict(
                data={
                    'time': [
                        2154556, 2154557, 2154560, 2154564, 2154596, 2154598, 2154599, 2154695,
                        2154696, 2339227, 2339245, 2339246, 2339271, 2339272, 2339290, 2339291,
                    ],
                    'pupil': [
                        778.0, 778.0, 777.0, 778.0, 784.0, 784.0, 784.0, 798.0,
                        799.0, 619.0, 621.0, 622.0, 617.0, 617.0, 618.0, 618.0,
                    ],
                    'pixel': [
                        [138.1, 132.8], [138.2, 132.7], [137.9, 131.6], [138.1, 131.0],
                        [139.6, 132.1], [139.5, 131.9], [139.5, 131.8], [147.2, 134.4],
                        [147.3, 134.1], [673.2, 523.8], [629.0, 531.4], [629.9, 531.9],
                        [639.4, 531.9], [639.0, 531.9], [637.6, 531.4], [637.3, 531.2],
                    ],
                },
                schema={
                    'time': pl.Float64,
                    'pupil': pl.Float64,
                    'pixel': pl.List(pl.Float64),
                },
            ),
            id='eyelink_asc_mono_pattern_eyelink',
        ),

        pytest.param(
            'eyelink_monocular_example.asc',
            {
                'experiment': DatasetLibrary.get('ToyDatasetEyeLink').experiment,
                **DatasetLibrary.get('ToyDatasetEyeLink').resources.filter('gaze')[0].load_kwargs,
            },
            pl.DataFrame(
                data={
                    'time': [
                        2154556, 2154557, 2154560, 2154564, 2154596, 2154598, 2154599, 2154695,
                        2154696, 2339227, 2339245, 2339246, 2339271, 2339272, 2339290, 2339291,
                    ],
                    'pupil': [
                        778.0, 778.0, 777.0, 778.0, 784.0, 784.0, 784.0, 798.0,
                        799.0, 619.0, 621.0, 622.0, 617.0, 617.0, 618.0, 618.0,
                    ],
                    'pixel': [
                        [138.1, 132.8], [138.2, 132.7], [137.9, 131.6], [138.1, 131.0],
                        [139.6, 132.1], [139.5, 131.9], [139.5, 131.8], [147.2, 134.4],
                        [147.3, 134.1], [673.2, 523.8], [629.0, 531.4], [629.9, 531.9],
                        [639.4, 531.9], [639.0, 531.9], [637.6, 531.4], [637.3, 531.2],
                    ],
                    'trial_id': [0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3, 3, 4, 4, None],
                    'point_id': 3 * [None] + [0, 1, 2, 3] + [None, 0] + [0, 0, 1, 2] + [0, 1, None],
                    'screen_id': [None, 0, 1] + 13 * [None],
                    'task': 3 * ['reading'] + 12 * ['judo'] + [None],
                },
                schema={
                    'time': pl.Float64,
                    'pupil': pl.Float64,
                    'task': pl.Utf8,
                    'screen_id': pl.Int64,
                    'point_id': pl.Int64,
                    'trial_id': pl.Int64,
                    'pixel': pl.List(pl.Float64),
                },
            ),
            id='eyelink_asc_mono_pattern_list',
        ),

        pytest.param(
            'eyelink_monocular_2khz_example.asc',
            {'patterns': 'eyelink'},
            pl.from_dict(
                data={
                    'time': [
                        2154556.5, 2154557.0, 2154560.5, 2154564.0, 2154596.0, 2154598.5, 2154599.0,
                        2154695.0, 2154696.0, 2339227.0, 2339245.0, 2339246.0, 2339271.5, 2339272.0,
                        2339290.0, 2339291.0,
                    ],
                    'pupil': [
                        778.0, 778.0, 777.0, 778.0, 784.0, 784.0, 784.0, 798.0,
                        799.0, 619.0, 621.0, 622.0, 617.0, 617.0, 618.0, 618.0,
                    ],
                    'pixel': [
                        [138.1, 132.8], [138.2, 132.7], [137.9, 131.6], [138.1, 131.0],
                        [139.6, 132.1], [139.5, 131.9], [139.5, 131.8], [147.2, 134.4],
                        [147.3, 134.1], [673.2, 523.8], [629.0, 531.4], [629.9, 531.9],
                        [639.4, 531.9], [639.0, 531.9], [637.6, 531.4], [637.3, 531.2],
                    ],
                },
                schema={
                    'time': pl.Float64,
                    'pupil': pl.Float64,
                    'pixel': pl.List(pl.Float64),
                },
            ),
            id='eyelink_asc_mono_2khz_pattern_eyelink',
        ),
    ],
)
def test_from_asc_example_file_has_expected_samples(
        filename, kwargs, expected_samples, make_example_file,
):
    filepath = make_example_file(filename)
    gaze = from_asc(filepath, **kwargs)
    if 'time' in expected_samples.columns:
        expected_samples = expected_samples.with_columns(
            (pl.col('time') * 1000).round().cast(pl.Duration('us')),
        )
    assert_frame_equal(gaze.samples, expected_samples, check_column_order=False)


@pytest.mark.parametrize(
    ('filename', 'kwargs', 'shape', 'schema'),
    [
        pytest.param(
            'eyelink_monocular_example.asc',
            {'patterns': 'eyelink'},
            (16, 3),
            {
                'time': pl.Duration('us'),
                'pupil': pl.Float64,
                'pixel': pl.List(pl.Float64),
            },
            id='eyelink_asc_mono_pattern_eyelink',
        ),

        pytest.param(
            'eyelink_monocular_example.asc',
            {'patterns': 'eyelink', 'add_columns': {'test': 'A'}},
            (16, 4),
            {
                'time': pl.Duration('us'),
                'pupil': pl.Float64,
                'pixel': pl.List(pl.Float64),
                'test': pl.String,
            },
            id='eyelink_asc_mono_pattern_eyelink_add_columns',
        ),

        pytest.param(
            'eyelink_monocular_example.asc',
            {
                'patterns': 'eyelink',
                'add_columns': {'test': 1}, 'column_schema_overrides': {'test': pl.Float64},
            },
            (16, 4),
            {
                'time': pl.Duration('us'),
                'pupil': pl.Float64,
                'pixel': pl.List(pl.Float64),
                'test': pl.Float64,
            },
            id='eyelink_asc_mono_pattern_eyelink_add_columns_with_schema',
        ),

        pytest.param(
            'eyelink_monocular_example.asc',
            {
                'experiment': DatasetLibrary.get('ToyDatasetEyeLink').experiment,
                **DatasetLibrary.get('ToyDatasetEyeLink').resources.filter('gaze')[0].load_kwargs,
            },
            (16, 7),
            {
                'time': pl.Duration('us'),
                'pupil': pl.Float64,
                'task': pl.Utf8,
                'screen_id': pl.Int64,
                'point_id': pl.Int64,
                'trial_id': pl.Int64,
                'pixel': pl.List(pl.Float64),
            },
            id='eyelink_asc_mono_toydataset_eyelink',
        ),

        pytest.param(
            'eyelink_monocular_2khz_example.asc',
            {'patterns': 'eyelink'},
            (16, 3),
            {
                'time': pl.Duration('us'),
                'pupil': pl.Float64,
                'pixel': pl.List(pl.Float64),
            },
            id='eyelink_asc_mono_2khz_pattern_eyelink',
        ),

        pytest.param(
            'eyelink_monocular_no_dummy_example.asc',
            {
                'patterns': 'eyelink',
                'encoding': 'latin1',
            },
            (297, 3),
            {
                'time': pl.Duration('us'),
                'pupil': pl.Float64,
                'pixel': pl.List(pl.Float64),
            },
            id='eyelink_asc_mono_no_dummy_pattern_eyelink',
        ),

        pytest.param(
            'eyelink_monocular_no_dummy_example.asc',
            {
                'patterns': 'eyelink',
                'encoding': 'latin1',
            },
            (297, 3),
            {
                'time': pl.Duration('us'),
                'pupil': pl.Float64,
                'pixel': pl.List(pl.Float64),
            },
            id='eyelink_asc_mono_no_dummy_pattern_eyelink_encoding_latin1',
        ),
        pytest.param(
            'eyelink_binocular_example.asc',
            {'patterns': 'eyelink'},
            (368, 3),
            {
                'time': pl.Duration('us'),
                'pixel': pl.List(pl.Float64),
                'pupil': pl.List(pl.Float64),
            },
            id='eyelink_asc_bino_pattern_eyelink',
        ),
    ],
)
def test_from_asc_example_file_has_shape_and_schema(
        filename, kwargs, shape, schema, make_example_file,
):
    filepath = make_example_file(filename)

    gaze = from_asc(filepath, **kwargs)

    assert gaze.samples.shape == shape
    assert dict(gaze.samples.schema) == schema


@pytest.mark.parametrize(
    ('filename', 'kwargs', 'exception', 'message_prefix'),
    [
        pytest.param(
            'eyelink_monocular_example.asc',
            {'patterns': 'foobar'},
            ValueError,
            "unknown pattern key 'foobar'. Supported keys are: eyelink",
            id='unknown_pattern',
        ),

        pytest.param(
            'eyelink_monocular_no_dummy_example.asc',
            {
                'metadata_patterns': [
                    {'pattern': r'ENCODING TEST (?P<foobar>.+)'},
                ],
                'encoding': 'ascii',
            },
            UnicodeDecodeError,
            'ascii',
            id='eyelink_monocular_no_dummy_example_encoding_ascii',
        ),
    ],
)
def test_from_asc_example_file_raises_exception(
        filename, kwargs, exception, message_prefix, make_example_file,
):
    filepath = make_example_file(filename)
    with pytest.raises(exception) as excinfo:
        from_asc(filepath, **kwargs)

    msg = excinfo.value.args[0]
    assert msg.startswith(message_prefix)


@pytest.mark.parametrize(
    ('filename', 'kwargs', 'expected_experiment'),
    [
        pytest.param(
            'eyelink_monocular_example.asc',
            {},
            Experiment(
                screen=Screen(
                    width_px=1280,
                    height_px=1024,
                ),
                eyetracker=EyeTracker(
                    sampling_rate=1000.0,
                    left=True,
                    right=False,
                    model='EyeLink Portable Duo',
                    version='6.12',
                    vendor='EyeLink',
                    mount='Desktop',
                ),
            ),
            id='monocular_1khz',
        ),

        pytest.param(
            'eyelink_monocular_example.asc',
            {
                'experiment': Experiment(
                    screen_width_cm=40, screen_height_cm=30, sampling_rate=1000,
                ),
            },
            Experiment(
                screen=Screen(
                    width_cm=40,
                    height_cm=30,
                    width_px=1280,
                    height_px=1024,
                ),
                eyetracker=EyeTracker(
                    sampling_rate=1000.0,
                    left=True,
                    right=False,
                    model='EyeLink Portable Duo',
                    version='6.12',
                    vendor='EyeLink',
                    mount='Desktop',
                ),
            ),
            id='monocular_1khz_experiment',
        ),

        pytest.param(
            'eyelink_monocular_2khz_example.asc',
            {},
            Experiment(
                screen=Screen(
                    width_px=1280,
                    height_px=1024,
                ),
                eyetracker=EyeTracker(
                    sampling_rate=2000.0,
                    left=True,
                    right=False,
                    model='EyeLink Portable Duo',
                    version='6.12',
                    vendor='EyeLink',
                    mount='Desktop',
                ),
            ),
            id='monocular_2khz',
        ),

        pytest.param(
            'eyelink_monocular_no_dummy_example.asc',
            {'encoding': 'latin1'},
            Experiment(
                screen=Screen(
                    width_px=1920,
                    height_px=1080,
                ),
                eyetracker=EyeTracker(
                    sampling_rate=500.0,
                    left=True,
                    right=False,
                    model='EyeLink 1000 Plus',
                    version='5.50',
                    vendor='EyeLink',
                    mount='Desktop',
                ),
            ),
            id='monocular_500hz_no_dummy',
        ),

        pytest.param(
            'eyelink_binocular_example.asc',
            {'encoding': 'latin1'},
            Experiment(
                screen=Screen(
                    width_px=1921,
                    height_px=1081,
                ),
                eyetracker=EyeTracker(
                    sampling_rate=1000.0,
                    left=True,
                    right=True,
                    model='EyeLink Portable Duo',
                    version='6.14',
                    vendor='EyeLink',
                    mount='Desktop',
                ),
            ),
            id='binocular_1kHz_nonstandard_resolution',
        ),

        pytest.param(
            'eyelink_binocular_example.asc',
            # asc file was not recorded by SR Research software but misses required header
            # for auto-inferring if screen resolution needs to be extended or not.
            # The following header line is needed in the source asc file for auto-inferring:
            # ** Recorded by: libeyelink.py
            {'encoding': 'latin1', 'extend_resolution': False},
            Experiment(
                screen=Screen(
                    width_px=1920,
                    height_px=1080,
                ),
                eyetracker=EyeTracker(
                    sampling_rate=1000.0,
                    left=True,
                    right=True,
                    model='EyeLink Portable Duo',
                    version='6.14',
                    vendor='EyeLink',
                    mount='Desktop',
                ),
            ),
            id='binocular_1kHz_force_extend',
        ),
    ],
)
def test_from_asc_example_file_has_expected_experiment(
        filename, kwargs, expected_experiment, make_example_file,
):
    filepath = make_example_file(filename)
    gaze = from_asc(filepath, **kwargs)
    assert gaze.experiment == expected_experiment


@pytest.mark.parametrize(
    ('filename', 'kwargs', 'expected_trial_columns'),
    [
        pytest.param(
            'eyelink_monocular_example.asc',
            {
                'experiment': DatasetLibrary.get('ToyDatasetEyeLink').experiment,
                **DatasetLibrary.get('ToyDatasetEyeLink').resources.filter('gaze')[0].load_kwargs,
            },
            ['task', 'trial_id'],
            id='eyelink_asc_mono',
        ),
    ],
)
def test_from_asc_example_file_has_expected_trial_columns(
        filename, kwargs, expected_trial_columns, make_example_file,
):
    filepath = make_example_file(filename)
    gaze = from_asc(filepath, **kwargs)
    assert gaze.trial_columns == expected_trial_columns


@pytest.mark.parametrize(
    ('filename', 'kwargs', 'expected_n_components'),
    [
        pytest.param(
            'eyelink_monocular_example.asc',
            {
                'experiment': DatasetLibrary.get('ToyDatasetEyeLink').experiment,
                **DatasetLibrary.get('ToyDatasetEyeLink').resources.filter('gaze')[0].load_kwargs,
            },
            2,
            id='eyelink_asc_mono',
        ),

        pytest.param(
            'eyelink_binocular_example.asc',
            {},
            4,
            id='eyelink_asc_bino',
        ),

    ],
)
def test_from_asc_example_file_has_expected_n_components(
        filename, kwargs, expected_n_components, make_example_file,
):
    filepath = make_example_file(filename)
    gaze = from_asc(filepath, **kwargs)
    assert gaze.n_components == expected_n_components


@pytest.mark.parametrize(
    ('experiment_kwargs', 'issues'),
    [
        pytest.param(
            {
                'screen_width_px': 1920,
                'screen_height_px': 1080,
                'sampling_rate': 1000,
            },
            ['Screen resolution: 1920x1080 != 1280x1024'],
            id='screen_resolution',
        ),
        pytest.param(
            {
                'eyetracker': EyeTracker(sampling_rate=500),
            },
            ['Sampling rate: 500 != 1000.0'],
            id='eyetracker_sampling_rate',
        ),
        pytest.param(
            {
                'eyetracker': EyeTracker(
                    left=False,
                    right=True,
                    sampling_rate=1000,
                    mount='Desktop',
                ),
            },
            [
                'Left eye tracked: False != True',
                'Right eye tracked: True != False',
            ],
            id='eyetracker_tracked_eye',
        ),
        pytest.param(
            {
                'eyetracker': EyeTracker(
                    vendor='Tobii',
                    model='Tobii Pro Spectrum',
                    version='1.0',
                    sampling_rate=1000,
                    left=True,
                    right=False,
                ),
            },
            [
                'Eye tracker vendor: Tobii != EyeLink',
                'Eye tracker model: Tobii Pro Spectrum != EyeLink Portable Duo',
                'Eye tracker software version: 1.0 != 6.12',
            ],
            id='eyetracker_vendor_model_version',
        ),
        pytest.param(
            {
                'eyetracker': EyeTracker(
                    mount='Remote',
                    sampling_rate=1000,
                    vendor='EyeLink',
                    model='EyeLink Portable Duo',
                    version='6.12',
                ),
            },
            ['Mount configuration: Remote != Desktop'],
            id='eyetracker_mount',
        ),
    ],
)
def test_from_asc_detects_mismatches_in_experiment_metadata(
        experiment_kwargs, issues, make_example_file,
):
    filepath = make_example_file('eyelink_monocular_example.asc')
    expected_message = (
        'Experiment metadata does not match the metadata parsed from the ASC file:\n'
        + '\n'.join(f'- {issue}' for issue in issues)
    )

    with pytest.warns(UserWarning, match=expected_message):
        from_asc(filepath, experiment=Experiment(**experiment_kwargs))


@pytest.mark.parametrize(
    ('filename', 'kwargs', 'expected_metadata'),
    [
        pytest.param(
            'eyelink_monocular_example.asc',
            {
                'metadata_patterns': [
                    {'pattern': r'!V TRIAL_VAR SUBJECT_ID (?P<subject_id>-?\d+)'},
                ],
            },
            {
                'subject_id': '-1',
            },
            id='eyelink_asc_mono_subject_id_metadata_patterns',
        ),

        pytest.param(
            'eyelink_monocular_no_dummy_example.asc',
            {
                'metadata_patterns': [
                    {'pattern': r'ENCODING TEST (?P<foobar>.+)'},
                ],
                'encoding': 'utf8',
            },
            {
                'foobar': 'ÄÖÜ',
            },
            id='eyelink_monocular_no_dummy_example_encoding_utf8',
        ),

        pytest.param(
            'eyelink_monocular_no_dummy_example.asc',
            {
                'metadata_patterns': [
                    {'pattern': r'ENCODING TEST (?P<foobar>.+)'},
                ],
                'encoding': 'latin1',
            },
            {
                'foobar': 'Ã\x84Ã\x96Ã\x9c',
            },
            id='eyelink_monocular_no_dummy_example_encoding_latin1',
        ),
    ],
)
def test_from_asc_example_file_has_expected_metadata(
        filename, kwargs, expected_metadata, make_example_file,
):
    filepath = make_example_file(filename)
    gaze = from_asc(filepath, **kwargs)

    for key, value in expected_metadata.items():
        assert key in gaze._metadata
        assert gaze._metadata[key] == value


@pytest.mark.parametrize(
    ('filename', 'expected_grade'), [
        pytest.param('eyelink_monocular_example.asc', ['GOOD'], id='mono'),
        pytest.param('eyelink_binocular_example.asc', ['GOOD', 'GOOD'], id='bino'),
    ],
)
def test_from_asc_sets_public_cal_interfaces(filename, expected_grade, make_example_file):
    filepath = make_example_file(filename)
    gaze = from_asc(filepath)

    # Calibrations DataFrame present with the expected schema
    assert isinstance(gaze.calibrations, pl.DataFrame)
    assert gaze.calibrations.schema == {
        'time': pl.Duration('us'),
        'num_points': pl.Int64,
        'eye': pl.Utf8,
        'tracking_mode': pl.Utf8,
        'grade': pl.Utf8,
    }

    # Example file should contain at least one calibration
    assert gaze.calibrations.height >= 1
    assert gaze.calibrations['grade'].to_list() == expected_grade


@pytest.mark.parametrize(
    ('body', 'expected_eye', 'expected_grade'),
    [
        pytest.param(
            'MSG	524874 !CAL\n'
            '>>>>>>> CALIBRATION (HV9,P-CR) FOR LEFT: <<<<<<<<<\n'
            'MSG	524879 !CAL CALIBRATION HV9 L LEFT    FAILED\n',
            ['left'],
            ['FAILED'],
            id='header_match',
        ),
        pytest.param(
            'MSG	524874 !CAL\n'
            '>>>>>>> CALIBRATION (HV9,P-CR) FOR LEFT: <<<<<<<<<\n'
            'MSG	524879 !CAL CALIBRATION HV9 LR RIGHT    FAILED\n',
            ['left'],
            [None],
            id='eye_mismatch',
        ),
        pytest.param(
            'MSG	524874 !CAL\n'
            'MSG	524879 !CAL CALIBRATION HV9 R RIGHT    FAILED\n',
            [None],
            ['FAILED'],
            id='header_missing',
        ),
    ],
)
@pytest.mark.filterwarnings('ignore:.*No metadata.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No mount configuration.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No recording configuration.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No samples configuration.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No screen resolution.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No sampling rate found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No tracked eye information found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker vendor found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker model found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker software version found.*:UserWarning')
def test_from_asc_attaches_calibration_grade_only_with_matching_header(
        body, expected_eye, expected_grade, make_text_file,
):
    filepath = make_text_file(
        filename='cal_grade.asc',
        body=(
            'MSG	524874 RECCFG CR 1000 2 1 L\n'
            'MSG	524874 GAZE_COORDS 0 0 1919 1079\n'
            f'{body}'
        ),
    )

    gaze = from_asc(filepath)

    assert gaze.calibrations['eye'].to_list() == expected_eye
    assert gaze.calibrations['grade'].to_list() == expected_grade


@pytest.mark.filterwarnings('ignore:.*No metadata.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No mount configuration.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No recording configuration.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No samples configuration.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No screen resolution.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No sampling rate found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No tracked eye information found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker vendor found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker model found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker software version found.*:UserWarning')
def test_from_asc_parses_calibration_grades(make_text_file):
    body = (
        'MSG	524874 RECCFG CR 1000 2 1 L\n'
        'MSG	524874 GAZE_COORDS 0 0 1919 1079\n'
        'MSG	524875 !CAL\n'
        '>>>>>>> CALIBRATION (HV9,P-CR) FOR LEFT: <<<<<<<<<\n'
        'MSG	524878 !CAL CALIBRATION HV9 L LEFT    GOOD\n'
        'MSG	524885 !CAL\n'
        '>>>>>>> CALIBRATION (HV5,P-CR) FOR RIGHT: <<<<<<<<<\n'
        'MSG	524888 !CAL CALIBRATION HV5 R RIGHT    FAILED\n'
    )
    filepath = make_text_file(filename='cal_grades.asc', body=body)

    gaze = from_asc(filepath)

    assert gaze.calibrations.rows() == [
        (timedelta(milliseconds=524_875), 9, 'left', 'P-CR', 'GOOD'),
        (timedelta(milliseconds=524_885), 5, 'right', 'P-CR', 'FAILED'),
    ]


@pytest.mark.filterwarnings('ignore:.*No metadata.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No mount configuration.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No recording configuration.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No samples configuration.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No screen resolution.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No sampling rate found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No tracked eye information found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker vendor found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker model found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker software version found.*:UserWarning')
def test_from_asc_parses_validation_grades_and_full_scores(make_text_file):
    body = (
        'MSG	524874 RECCFG CR 1000 2 1 L\n'
        'MSG	524874 GAZE_COORDS 0 0 1919 1079\n'
        'MSG	524879 !CAL VALIDATION HV9 R RIGHT GOOD ERROR 0.5 avg. 0.9 max  '
        'OFFSET 0.19 deg. 4.2,6.3 pix.\n'
        'MSG	524880 !CAL VALIDATION L ABORTED\n'
        'MSG	524881 !CAL VALIDATION HV9 R RIGHT POOR ERROR 12.37 avg. 25.25 max  '
        'OFFSET 0.19 deg. 4.2,6.3 pix.\n'
    )
    filepath = make_text_file(filename='val_grades.asc', body=body)

    gaze = from_asc(filepath)

    assert gaze.validations.rows() == [
        (timedelta(milliseconds=524_879), 9, 'right', 0.5, 0.9, 'GOOD'),
        (timedelta(milliseconds=524_880), None, 'left', None, None, 'ABORTED'),
        (timedelta(milliseconds=524_881), 9, 'right', 12.37, 25.25, 'POOR'),
    ]


@pytest.mark.parametrize(
    'filename', [
        pytest.param('eyelink_monocular_example.asc', id='mono'),
    ],
)
def test_from_asc_sets_public_val_interfaces(filename, make_example_file):
    filepath = make_example_file(filename)
    gaze = from_asc(filepath)

    # Validations DataFrame present with the expected schema
    assert isinstance(gaze.validations, pl.DataFrame)
    assert gaze.validations.schema == {
        'time': pl.Duration('us'),
        'num_points': pl.Int64,
        'eye': pl.Utf8,
        'accuracy_avg': pl.Float64,
        'accuracy_max': pl.Float64,
        'grade': pl.Utf8,
    }

    # Example file should contain at least one validation
    assert gaze.validations.height >= 1
    assert gaze.validations['grade'].to_list() == ['GOOD']


@pytest.mark.parametrize(
    ('filename', 'kwargs', 'expected_event_frame'),
    [
        pytest.param(
            'eyelink_monocular_example.asc',
            {'events': False},
            pl.from_dict(
                data={
                    'onset': [],
                    'duration': [],
                    'name': [],
                },
                schema={
                    'onset': pl.Duration('ms'),
                    'duration': pl.Duration('ms'),
                    'name': pl.Utf8,
                },
            ),
            id='eyelink_asc_mono_without_events',
        ),
        pytest.param(
            'eyelink_monocular_example.asc',
            {'events': True},
            pl.from_dict(
                data={
                    'name': [
                        'fixation_eyelink',
                        'saccade_eyelink',
                        'fixation_eyelink',
                    ],
                    'eye': ['left', 'left', 'left'],
                    'onset': [2154563, 2339227, 2339246],
                    'duration': [133, 19, 45],
                },
                schema={
                    'name': pl.Utf8,
                    'eye': pl.Utf8,
                    'onset': pl.Duration('ms'),
                    'duration': pl.Duration('ms'),
                },
            ),
            id='eyelink_asc_mono_with_events',
        ),
        pytest.param(
            'eyelink_monocular_2khz_example.asc',
            {'events': True},
            pl.from_dict(
                data={
                    'name': [
                        'fixation_eyelink',
                        'saccade_eyelink',
                        'fixation_eyelink',
                    ],
                    'eye': ['left', 'left', 'left'],
                    'onset': [2154563, 2339227, 2339246],
                    'duration': [132_500, 18_500, 44_500],
                },
                schema={
                    'name': pl.Utf8,
                    'eye': pl.Utf8,
                    'onset': pl.Duration('ms'),
                    'duration': pl.Duration('us'),
                },
            ),
            id='eyelink_asc_mono_2khz_with_events',
        ),
        pytest.param(
            'eyelink_binocular_example.asc',
            {'events': True},
            pl.from_dict(
                data={
                    'name': [
                        'fixation_eyelink',
                        'fixation_eyelink',
                        'blink_eyelink',
                        'blink_eyelink',
                        'saccade_eyelink',
                        'saccade_eyelink',
                        'fixation_eyelink',
                        'fixation_eyelink',
                    ],
                    'eye': ['left', 'right', 'right', 'left', 'left', 'right', 'left', 'right'],
                    'onset': [
                        1408667, 1408667, 1408793, 1408787, 1408774, 1408778, 1408897, 1408899,
                    ],
                    'duration': [107, 111, 80, 97, 123, 121, 129, 129],
                },
                schema={
                    'name': pl.Utf8,
                    'eye': pl.Utf8,
                    'onset': pl.Duration('ms'),
                    'duration': pl.Duration('ms'),
                },
            ),
            id='eyelink_asc_bino_with_events',
        ),
    ],
)
def test_from_asc_example_file_has_expected_events(
        filename, kwargs, expected_event_frame, make_example_file,
):
    filepath = make_example_file(filename)
    gaze = from_asc(filepath, **kwargs)

    expected_event_frame = expected_event_frame.with_columns(
        pl.col(pl.Duration('ms')).cast(pl.Duration('us')),
    )
    assert_frame_equal(gaze.events.frame, expected_event_frame, check_column_order=False)


@pytest.mark.parametrize(
    ('events', 'expected_names'),
    [
        pytest.param('blink', ['blink_eyelink'] * 2, id='single_type'),
        pytest.param(['blink'], ['blink_eyelink'] * 2, id='single_type_list'),
        pytest.param(
            ['fixation', 'saccade'],
            ['fixation_eyelink'] * 2 + ['saccade_eyelink'] * 2 + ['fixation_eyelink'] * 2,
            id='two_types',
        ),
        pytest.param(
            ['fixation', 'saccade', 'blink'],
            ['fixation_eyelink'] * 2 + ['blink_eyelink'] * 2 + ['saccade_eyelink'] * 2
            + ['fixation_eyelink'] * 2,
            id='all_types',
        ),
    ],
)
def test_from_asc_parses_selected_event_types(events, expected_names, make_example_file):
    filepath = make_example_file('eyelink_binocular_example.asc')
    gaze = from_asc(filepath, events=events)
    all_events = from_asc(filepath, events=True).events.frame

    assert gaze.events.frame['name'].to_list() == expected_names
    assert_frame_equal(
        gaze.events.frame,
        all_events.filter(pl.col('name').is_in(expected_names)),
    )


@pytest.mark.parametrize('events', [[], False])
def test_from_asc_parses_no_events(events, make_example_file):
    filepath = make_example_file('eyelink_binocular_example.asc')
    gaze = from_asc(filepath, events=events)

    assert gaze.events.frame.is_empty()


@pytest.mark.parametrize('events', ['microsaccade', ['fixation', 'Blink']])
def test_from_asc_unknown_event_type_raises(events, make_example_file):
    filepath = make_example_file('eyelink_binocular_example.asc')

    with pytest.raises(ValueError, match='unknown event types'):
        from_asc(filepath, events=events)


@pytest.mark.parametrize(
    ('filename', 'expected_offsets', 'expected_sampling_rate'),
    [
        pytest.param(
            'eyelink_monocular_example.asc',
            [2154695, 2339245, 2339290],
            1000.0,
            id='eyelink_asc_mono',
        ),
        pytest.param(
            'eyelink_monocular_2khz_example.asc',
            [2154695, 2339245, 2339290],
            2000.0,
            id='eyelink_asc_mono_2khz',
        ),
        pytest.param(
            'eyelink_binocular_example.asc',
            [1408773, 1408777, 1408872, 1408883, 1408896, 1408898, 1409025, 1409027],
            1000.0,
            id='eyelink_asc_bino',
        ),
    ],
)
def test_from_asc_parse_offset_keeps_inclusive_offsets(
        filename, expected_offsets, expected_sampling_rate, make_example_file,
):
    filepath = make_example_file(filename)
    gaze_without_offsets = from_asc(filepath, events=True)

    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*contradict.*')
        gaze = from_asc(filepath, events=True, parse_offset=True)

    expected_offset = pl.Series(
        'offset', expected_offsets, dtype=pl.Duration('ms'),
    ).cast(pl.Duration('us'))
    assert_series_equal(gaze.events.frame['offset'], expected_offset)
    assert_series_equal(
        gaze.events.frame['duration'], gaze_without_offsets.events.frame['duration'],
    )
    assert gaze.events.metadata['offset'] == {'inclusive': True}
    assert gaze.events.metadata['sampling_rate'] == expected_sampling_rate


def test_from_asc_without_parse_offset_stores_no_offset_entry(make_example_file):
    filepath = make_example_file('eyelink_monocular_example.asc')
    gaze = from_asc(filepath, events=True)

    assert 'offset' not in gaze.events.frame.columns
    assert 'offset' not in gaze.events.metadata
    assert gaze.events.metadata['sampling_rate'] == 1000.0


@pytest.mark.filterwarnings('ignore:.*No metadata.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No mount configuration.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No samples configuration.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No screen resolution.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker vendor found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker model found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker software version found.*:UserWarning')
def test_from_asc_parse_offset_end_timestamp_disagreeing_with_dur_raises(make_text_file):
    body = (
        'MSG\t999 RECCFG CR 1000 2 1 R\n'
        'SAMPLES\tGAZE\tRIGHT\tRATE\t1000.00\tTRACKING\tCR\tFILTER\t2\n'
        'SFIX R 1000\n'
        'EFIX R 1000 1100 50 500.0 500.0 1000\n'
    )
    filepath = make_text_file(filename='dur_disagrees.asc', body=body)

    gaze = from_asc(filepath, events=True)
    assert gaze.events.frame['duration'].to_list() == [timedelta(milliseconds=50)]

    with pytest.raises(ValueError, match='every row contradicts offsets_inclusive=True'):
        from_asc(filepath, events=True, parse_offset=True)


def test_from_asc_parse_offset_without_events_warns(make_example_file):
    filepath = make_example_file('eyelink_monocular_example.asc')

    with pytest.warns(UserWarning, match='parse_offset=True ignored: events=False'):
        gaze = from_asc(filepath, parse_offset=True)

    assert gaze.events.frame.height == 0


@pytest.mark.filterwarnings('ignore:.*No metadata.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No mount configuration.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No recording configuration.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No samples configuration.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No screen resolution.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No sampling rate found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No tracked eye information found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker vendor found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker model found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker software version found.*:UserWarning')
def test_from_asc_parse_offset_without_sampling_rate_keeps_offset(make_text_file):
    body = (
        'SFIX R 1000\n'
        'EFIX R 1000 1100 101 500.0 500.0 1000\n'
    )
    filepath = make_text_file(filename='no_rate.asc', body=body)

    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*contradict.*')
        gaze = from_asc(filepath, events=True, parse_offset=True)

    assert gaze.events.frame['offset'].to_list() == [timedelta(milliseconds=1100)]
    assert gaze.events.frame['duration'].to_list() == [timedelta(milliseconds=101)]
    assert gaze.events.metadata['offset'] == {'inclusive': True}
    assert 'sampling_rate' not in gaze.events.metadata


@pytest.mark.filterwarnings('ignore:ivt. No events were detected:UserWarning')
def test_from_asc_events_survive_detect(make_example_file):
    # Detection on top of the parsed events carries their offset convention and the rate entry
    # and leaves the parsed rows as they are.
    filepath = make_example_file('eyelink_monocular_example.asc')
    experiment = Experiment(1280, 1024, 38, 30, 60, 'upper left', 1000)
    gaze = from_asc(filepath, experiment=experiment, events=True, parse_offset=True)
    parsed_events = gaze.events.frame.clone()

    gaze.pix2deg()
    gaze.pos2vel()
    gaze.detect('ivt')

    assert gaze.events.metadata['offset'] == {'inclusive': True}
    assert gaze.events.metadata['sampling_rate'] == 1000
    assert_frame_equal(gaze.events.frame, parsed_events)


@pytest.mark.filterwarnings('ignore:.*No metadata.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No mount configuration.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No recording configuration.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No samples configuration.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No screen resolution.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No sampling rate found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No tracked eye information found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker vendor found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker model found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker software version found.*:UserWarning')
@pytest.mark.parametrize(
    ('header', 'body', 'expected_warning', 'expected_message', 'from_asc_kwargs'),
    [
        pytest.param(
            '', 'END	1408901 	SAMPLES	EVENTS	RES	  47.75	  45.92',
            UserWarning, 'END recording message without associated START recording message',
            {},
            id='no_start_recording',
        ),
    ],
)
def test_from_asc_warns(
        header, body, expected_warning, expected_message,
        make_text_file, from_asc_kwargs,
):
    filepath = make_text_file(filename='test.asc', header=header, body=body)

    with pytest.warns(expected_warning, match=expected_message):
        from_asc(filepath, **from_asc_kwargs)


@pytest.mark.filterwarnings('ignore:.*No metadata.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No mount configuration.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No recording configuration.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No samples configuration.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No screen resolution.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No sampling rate found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No tracked eye information found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker vendor found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker model found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker software version found.*:UserWarning')
def test_from_asc_corrupted_file_warning_contains_full_path(make_text_file):
    """Test that the corrupted file warning prints the full path for a Path input."""
    filepath = make_text_file(
        filename='test.asc',
        body='END	1408901 	SAMPLES	EVENTS	RES	  47.75	  45.92',
    )

    with pytest.warns(UserWarning, match=f"File '{re.escape(str(filepath))}' may be corrupted"):
        from_asc(filepath)


@pytest.mark.filterwarnings('ignore:.*No metadata.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No mount configuration.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No recording configuration.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No samples configuration.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No screen resolution.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No sampling rate found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No tracked eye information found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker vendor found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker model found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker software version found.*:UserWarning')
@pytest.mark.parametrize(
    ('body', 'messages', 'expected_data'),
    [
        pytest.param(
            'MSG 123 message here\nMSG 152 TEST 1',
            True,
            [(123_000, 152_000), ('message here', 'TEST 1')],
            id='multiple_messages',
        ),
        pytest.param(
            'MSG 123 -2 message here\nMSG 124 TEST 1',
            True,
            [(124_000, 125_000), ('TEST 1', 'message here')],
            id='message_offset',
        ),
        pytest.param(
            'MSG 123 message here\nMSG 152 TEST 1',
            [r'^.*TEST.*$'],
            [(152_000,), ('TEST 1',)],
            id='filter_messages',
        ),
        pytest.param(
            'MSG 123 message here\nMSG 152 TEEST 1',
            [r'^.*TEST.*$'],
            [],
            id='no_match',
        ),
        pytest.param(
            'MSG 123 message here\nMSG 152 TEEST 1',
            False,
            None,
            id='no_parsing',
        ),
    ],
)
def test_from_asc_messages(make_text_file, body, messages, expected_data):
    filepath = make_text_file(filename='test.asc', header='', body=body)

    gaze = from_asc(filepath, messages=messages)

    if expected_data is None:
        assert gaze.messages is None
    else:
        assert_frame_equal(
            gaze.messages,
            pl.DataFrame(
                schema={'time': pl.Duration('us'), 'content': pl.String},
                data=expected_data,
            ),
        )


def test_from_asc_keeps_remaining_metadata_private_and_pops_cal_val(make_example_file):
    filepath = make_example_file('eyelink_monocular_example.asc')
    gaze = from_asc(filepath)

    # Public frames exist
    assert isinstance(gaze.calibrations, pl.DataFrame)
    assert isinstance(gaze.validations, pl.DataFrame)

    # Private _metadata exists and does NOT contain cal/val anymore
    assert isinstance(gaze._metadata, dict)
    assert 'calibrations' not in gaze._metadata
    assert 'validations' not in gaze._metadata


@pytest.mark.filterwarnings('ignore:.*No metadata.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No mount configuration.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No recording configuration.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No samples configuration.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No screen resolution.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No sampling rate found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No tracked eye information found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker vendor found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker model found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker software version found.*:UserWarning')
def test_from_asc_orphaned_event_end_marker_with_custom_patterns_does_not_raise_keyerror(
        make_text_file,
):
    """Orphaned event end markers with custom patterns should not raise KeyError, but should warn.

    This test reproduces a scenario where an event end marker appears before the
    associated context dictionary has been populated with keys from custom patterns.
    """
    body = (
        'EFIX R 1000 1100 100 500.0 500.0 1000\n'
        'MSG 1200 START_TRIAL_1\n'
    )
    patterns = [r'START_TRIAL_(?P<trial_id>\d+)']
    filepath = make_text_file(filename='orphaned_event.asc', body=body)

    with pytest.warns(UserWarning, match='Missing start marker before end for event'):
        gaze = from_asc(filepath, patterns=patterns, events=True)

    expected_events = pl.from_dict(
        data={
            'name': ['fixation_eyelink'],
            'eye': ['right'],
            'onset': [1000],
            'duration': [100],
            'trial_id': [None],
        },
        schema={
            'name': pl.Utf8,
            'eye': pl.Utf8,
            'onset': pl.Duration('ms'),
            'duration': pl.Duration('ms'),
            'trial_id': pl.Null,
        },
    )
    expected_events = expected_events.with_columns(
        pl.col('onset', 'duration').cast(pl.Duration('us')),
    )

    assert_frame_equal(gaze.events.frame, expected_events, check_column_order=False)


@pytest.mark.filterwarnings('ignore:.*No screen resolution.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker vendor found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker model found.*:UserWarning')
@pytest.mark.filterwarnings('ignore:.*No eye tracker software version found.*:UserWarning')
def test_from_asc_tracked_eye_change_yields_binocular_gaze(make_text_file):
    """A file that switches the tracked eye loads as a binocular recording (#1401).

    Each sample carries its own eye, the non-tracked eye is null, and the experiment reports
    both eyes as tracked.
    """
    asc_text = (
        '** VERSION: EYELINK II 1\n'
        '** DATE: Wed Mar 10 12:00:00 2021\n'
        'MSG\t1 ELCLCFG BTABLER\n'
        'MSG\t1000 RECCFG CR 1000 2 1 R\n'
        'START\t1000 \tRIGHT\tSAMPLES\tEVENTS\n'
        'SAMPLES\tGAZE\tRIGHT\tRATE\t1000.00\tTRACKING\tCR\tFILTER\t2\n'
        '1000\t500.0\t400.0\t600.0\t0.0\t.....\n'
        'END\t1000 \tSAMPLES\tEVENTS\tRES\t38.54\t31.12\n'
        'MSG\t2000 RECCFG CR 1000 2 1 L\n'
        'START\t2000 \tLEFT\tSAMPLES\tEVENTS\n'
        'SAMPLES\tGAZE\tLEFT\tRATE\t1000.00\tTRACKING\tCR\tFILTER\t2\n'
        '2000\t138.1\t131.0\t778.0\t0.0\t.....\n'
        'END\t2000 \tSAMPLES\tEVENTS\tRES\t38.54\t31.12\n'
    )
    filepath = make_text_file(filename='sub_eye_change.asc', body=asc_text)

    gaze = from_asc(filepath)

    expected_samples = pl.DataFrame(
        {
            'time': [1_000_000, 2_000_000],
            'pixel': [[None, None, 500.0, 400.0], [138.1, 131.0, None, None]],
            'pupil': [[None, 600.0], [778.0, None]],
        },
        schema={
            'time': pl.Duration('us'),
            'pixel': pl.List(pl.Float64),
            'pupil': pl.List(pl.Float64),
        },
    )
    assert_frame_equal(gaze.samples, expected_samples, check_column_order=False)
    assert gaze.experiment.eyetracker.left is True
    assert gaze.experiment.eyetracker.right is True


@pytest.mark.parametrize(
    ('mode', 'encoding', 'buffering'), [
        pytest.param('r', 'utf-8', -1, id='text_mode'),
        pytest.param('rb', None, -1, id='binary_mode'),
        pytest.param('rb', None, 0, id='binary_mode_unbuffered'),
    ],
)
def test_from_asc_accepts_file_object(make_example_file, mode, encoding, buffering):
    """Test that from_asc reads a file object equivalently to a path and keeps it open."""
    filepath = make_example_file('eyelink_monocular_example.asc')
    expected_gaze = from_asc(filepath)

    with open(filepath, mode, encoding=encoding, buffering=buffering) as asc_file:
        gaze = from_asc(asc_file)

        assert not asc_file.closed

    assert_frame_equal(gaze.samples, expected_gaze.samples)


def test_from_asc_rejects_nonfile_objects():
    """Test that from_asc raises an error when given a non-file object."""
    with pytest.raises(TypeError, match='Expected a file path or a file-like object'):
        from_asc(12345)


_MONOCULAR_HEADER = (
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
)
_MONOCULAR_HEADER_MESSAGE_TIME = timedelta(milliseconds=100)


def test_from_asc_skips_malformed_sample_line():
    """A digit-first line that is not a valid sample is skipped."""
    content = (
        _MONOCULAR_HEADER
        + '1000\t10.0\t20.0\t3.0\t0.0\t.....\n'
        + '1234567'  # no trailing newline: starts with a digit but is not a sample line
    )

    gaze = from_asc(io.StringIO(content))

    assert gaze.samples['time'].to_list() == [timedelta(seconds=1)]


def test_from_asc_calibration_timestamp_followed_by_sample_line():
    """A sample line right after !CAL ends the calibration entry with its timestamp only."""
    content = (
        _MONOCULAR_HEADER
        + 'MSG\t300 !CAL\n'
        + '1000\t10.0\t20.0\t3.0\t0.0\t.....\n'
        + '>>>>>>> CALIBRATION (HV9,P-CR) FOR LEFT: <<<<<<<<<\n'
    )

    gaze = from_asc(io.StringIO(content))

    assert gaze.calibrations.height == 1
    assert gaze.calibrations['time'].to_list() == [timedelta(milliseconds=300)]
    assert gaze.calibrations['num_points'].to_list() == [None]
    assert gaze.calibrations['eye'].to_list() == [None]
    assert gaze.samples['time'].to_list() == [timedelta(seconds=1)]


@pytest.mark.parametrize(
    ('prefix', 'expected_time'),
    [
        pytest.param('MSG\t2154562', timedelta(milliseconds=2_154_562), id='no_offset'),
        pytest.param('MSG\t456119 -10', timedelta(milliseconds=456_129), id='negative_offset'),
        pytest.param(
            'MSG\t14108943 173', timedelta(milliseconds=14_108_770), id='positive_offset',
        ),
        pytest.param('MSG\t524874 +5', timedelta(milliseconds=524_869), id='plus_signed_offset'),
        pytest.param('MSG\t3977219 0', timedelta(milliseconds=3_977_219), id='zero_offset'),
        pytest.param(
            'MSG\t2135819.5', timedelta(milliseconds=2_135_819.5), id='2khz_timestamp',
        ),
        pytest.param(
            'MSG\t2154599.5 -11', timedelta(milliseconds=2_154_610.5),
            id='2khz_timestamp_with_offset',
        ),
        pytest.param(
            'MSG\t2096367.0 -4', timedelta(milliseconds=2_096_371),
            id='2khz_integer_timestamp_with_offset',
        ),
        pytest.param('MSG 2091659 -4', timedelta(milliseconds=2_091_663), id='space_separator'),
    ],
)
class TestFromAscMessageTimeFormats:

    def test_message_time(self, prefix, expected_time):
        content = _MONOCULAR_HEADER + f'{prefix} TRIAL 1\n'

        gaze = from_asc(io.StringIO(content), messages=True)

        messages = gaze.messages.filter(pl.col('time') > _MONOCULAR_HEADER_MESSAGE_TIME)
        assert messages.rows() == [(expected_time, 'TRIAL 1')]

    def test_calibration_time(self, prefix, expected_time):
        content = (
            _MONOCULAR_HEADER
            + f'{prefix} !CAL\n'
            + '>>>>>>> CALIBRATION (HV9,P-CR) FOR LEFT: <<<<<<<<<\n'
            + f'{prefix} !CAL CALIBRATION HV9 L LEFT    GOOD\n'
        )

        gaze = from_asc(io.StringIO(content))

        assert gaze.calibrations['time'].to_list() == [expected_time]

    def test_validation_time(self, prefix, expected_time):
        content = (
            _MONOCULAR_HEADER
            + f'{prefix} !CAL VALIDATION HV9 L LEFT GOOD ERROR 0.5 avg. 0.9 max\n'
        )

        gaze = from_asc(io.StringIO(content))

        assert gaze.validations['time'].to_list() == [expected_time]

    def test_validation_aborted_time(self, prefix, expected_time):
        content = _MONOCULAR_HEADER + f'{prefix} !CAL VALIDATION L ABORTED\n'

        gaze = from_asc(io.StringIO(content))

        assert gaze.validations['time'].to_list() == [expected_time]


@pytest.mark.parametrize(
    ('line', 'expected_content'),
    [
        pytest.param('MSG 1000 12', '12', id='bare_integer'),
        pytest.param('MSG 1000 -12', '-12', id='bare_negative_integer'),
        pytest.param('MSG 1000 0.5 contrast', '0.5 contrast', id='float'),
    ],
)
def test_from_asc_message_leading_number_is_content(line, expected_content):
    gaze = from_asc(io.StringIO(_MONOCULAR_HEADER + line + '\n'), messages=True)

    messages = gaze.messages.filter(pl.col('time') > _MONOCULAR_HEADER_MESSAGE_TIME)
    assert messages.rows() == [(timedelta(milliseconds=1000), expected_content)]


def test_from_asc_negative_corrected_time_warns_and_keeps_rows():
    content = (
        _MONOCULAR_HEADER
        + 'MSG\t1000 1100 TRIALID 7\n'
        + '1001\t10.0\t20.0\t3.0\t0.0\t.....\n'
        + 'MSG\t1000 1100 !CAL\n'
        + '>>>>>>> CALIBRATION (HV9,P-CR) FOR LEFT: <<<<<<<<<\n'
        + 'MSG\t1000 1100 !CAL CALIBRATION HV9 L LEFT    GOOD\n'
        + 'MSG\t1000 1100 !CAL VALIDATION L ABORTED\n'
    )

    with pytest.warns(UserWarning, match='4 message lines in file .* have an offset larger'):
        gaze = from_asc(
            io.StringIO(content),
            patterns=[r'TRIALID (?P<trial_id>\d+)'],
            messages=True,
        )

    assert gaze.messages.filter(pl.col('time') < timedelta(0)).rows() == [
        (timedelta(milliseconds=-100), 'TRIALID 7'),
        (timedelta(milliseconds=-100), '!CAL'),
        (timedelta(milliseconds=-100), '!CAL CALIBRATION HV9 L LEFT    GOOD'),
        (timedelta(milliseconds=-100), '!CAL VALIDATION L ABORTED'),
    ]
    assert gaze.samples['trial_id'].to_list() == ['7']
    assert gaze.calibrations.select(['time', 'grade']).rows() == [
        (timedelta(milliseconds=-100), 'GOOD'),
    ]
    assert gaze.validations.select(['time', 'grade']).rows() == [
        (timedelta(milliseconds=-100), 'ABORTED'),
    ]


def test_from_asc_patterns_match_behind_message_offset():
    content = (
        _MONOCULAR_HEADER
        + 'MSG 999 -3 DISPLAY_COORDS 0 0 1279 1023\n'
        + 'MSG 1000 -14 TRIALID 7\n'
        + '1001\t10.0\t20.0\t3.0\t0.0\t.....\n'
        + 'MSG 1002 0 !V TRIAL_VAR SUBJECT_ID 42\n'
    )

    gaze = from_asc(
        io.StringIO(content),
        patterns=[r'TRIALID (?P<trial_id>\d+)'],
        metadata_patterns=[r'!V TRIAL_VAR SUBJECT_ID (?P<subject_id>\d+)'],
    )

    assert gaze.samples['trial_id'].to_list() == ['7']
    assert gaze._metadata['subject_id'] == '42'
    assert gaze._metadata['DISPLAY_COORDS'] == (0.0, 0.0, 1279.0, 1023.0)


def test_from_asc_pattern_does_not_match_message_offset():
    content = (
        _MONOCULAR_HEADER
        + 'MSG 1000 -14 SYNCTIME\n'
        + '1001\t10.0\t20.0\t3.0\t0.0\t.....\n'
    )

    gaze = from_asc(
        io.StringIO(content),
        patterns=[{'pattern': r'-14 SYNCTIME', 'column': 'synced', 'value': True}],
    )

    assert gaze.samples['synced'].to_list() == [None]


def test_from_asc_messages_sorted_by_corrected_time():
    content = (
        _MONOCULAR_HEADER
        + 'MSG 1000 A\n'
        + 'MSG 1001 B\n'
        + 'MSG 1001 -2 C\n'
        + 'MSG 1002 D\n'
        + 'MSG 1003 E\n'
        + 'MSG 1005 3 F\n'
    )

    gaze = from_asc(io.StringIO(content), messages=True)

    messages = gaze.messages.filter(pl.col('time') > _MONOCULAR_HEADER_MESSAGE_TIME)
    assert messages['time'].to_list() == [
        timedelta(milliseconds=ms) for ms in (1000, 1001, 1002, 1002, 1003, 1003)
    ]
    assert messages['content'].to_list() == ['A', 'B', 'D', 'F', 'C', 'E']


def test_from_asc_repeated_metadata(tmp_path):
    content = (
        _MONOCULAR_HEADER
        + 'MSG 1000.5 CONDITION A\n'
        + 'MSG 1006.5 6 CONDITION B\n'
        + 'MSG 1006 -2 CONDITION C\n'
        + 'MSG 1008 CONDITION D\n'
        + 'MSG 1009 3 CONDITION E\n'
        + 'MSG 1008 FLAG\n'
        + 'MSG 1009 FLAG_ALT\n'
        + 'MSG 1010 SERIAL one\n'
        + 'MSG 1011 SERIAL two\n'
        + '1001\t10.0\t20.0\t3.0\t0.0\t.....\n'
    )
    patterns = [
        {'pattern': r'CONDITION (?P<condition>\w+)', 'repeat': True},
        # Overlapping alternatives must not double count the same message.
        {'pattern': (r'FLAG', r'FLAG_ALT'), 'key': 'flags', 'value': True, 'repeat': True},
        {'pattern': r'UNKNOWN (?P<unknown>\w+)', 'repeat': True},
        r'SERIAL (?P<serial>\w+)',
    ]
    gaze = from_asc(io.StringIO(content), metadata_patterns=patterns, messages=True)
    assert gaze.metadata['condition'] == [
        {'timestamp': 1000.5, 'value': 'A'},
        {'timestamp': 1000.5, 'value': 'B'},
        {'timestamp': 1008.0, 'value': 'C'},
        {'timestamp': 1008.0, 'value': 'D'},
        {'timestamp': 1006.0, 'value': 'E'},
    ]
    assert gaze.metadata['flags'] == [
        {'timestamp': 1008.0, 'value': True},
        {'timestamp': 1009.0, 'value': True},
    ]
    assert gaze.metadata['unknown'] == []
    assert gaze._metadata['serial'] == 'one'
    assert 'serial' not in gaze.metadata
    assert gaze.samples.height == 1
    assert gaze.messages.filter(pl.col('content').str.starts_with('CONDITION')).height == 5
    gaze.save(
        tmp_path, save_metadata=True, save_samples=False, save_events=False,
        save_experiment=False, save_messages=False, save_calibrations=False,
        save_validations=False, verbose=0,
    )
    assert yaml.safe_load((tmp_path / 'metadata.yaml').read_text()) == gaze.metadata


def test_repeated_metadata_user_metadata_takes_precedence():
    content = _MONOCULAR_HEADER + 'MSG 1000 CONDITION A\n'
    gaze = from_asc(
        io.StringIO(content),
        metadata_patterns=[{'pattern': r'CONDITION (?P<condition>\w+)', 'repeat': True}],
        metadata={'condition': 'user-defined'},
    )
    assert gaze.metadata['condition'] == 'user-defined'
    assert gaze._metadata['condition'] == [{'timestamp': 1000.0, 'value': 'A'}]


@pytest.mark.parametrize(
    ('metadata_patterns', 'message'),
    [
        (
            [{'pattern': r'CONDITION (?P<condition>\w+)', 'repeat': 'yes'}],
            'metadata pattern repeat must be a bool',
        ),
        (
            [{'pattern': r'CONDITION', 'repeat': True}],
            'Repeated metadata patterns must define a named group or key/value',
        ),
        (
            [
                {'pattern': r'CONDITION (?P<condition>\w+)', 'repeat': True},
                r'CONDITION (?P<condition>\w+)',
            ],
            'Repeated metadata keys cannot also be scalar or built-in keys',
        ),
        (
            [{'pattern': r'FLAG', 'value': True, 'repeat': True}],
            'Repeated metadata patterns with a value require a key',
        ),
        (
            [{'pattern': r'RATE (?P<sampling_rate>\w+)', 'repeat': True}],
            'Repeated metadata keys cannot also be scalar or built-in keys',
        ),
    ],
)
def test_repeated_metadata_rejects_ambiguous_keys(metadata_patterns, message):
    with pytest.raises(ValueError, match=message):
        from_asc(io.StringIO(_MONOCULAR_HEADER), metadata_patterns=metadata_patterns)
