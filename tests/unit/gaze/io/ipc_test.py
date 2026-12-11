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
"""Test read from IPC/feather."""
import io
from datetime import timedelta

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from pymovements.gaze import from_ipc


@pytest.mark.parametrize(
    ('filename', 'kwargs', 'shape'),
    [
        pytest.param(
            'monocular_example.feather',
            {},
            (10, 2),
            id='feather_mono_shape',
        ),
        pytest.param(
            'binocular_example.feather',
            {},
            (10, 3),
            id='feather_bino_shape',
        ),
        pytest.param(
            'monocular_example.feather',
            {
                'read_ipc_kwargs': {'columns': ['time']},
            },
            (10, 1),
            marks=pytest.mark.filterwarnings(
                'ignore:Gaze contains samples but no.*:UserWarning',
            ),
            id='read_ipc_kwargs',
        ),
        pytest.param(
            'monocular_example.feather',
            {
                'column_map': {'pixel': 'pixel_coordinates'},
            },
            (10, 2),
            marks=pytest.mark.filterwarnings(
                'ignore:Gaze contains samples but no.*:UserWarning',
            ),
            id='feather_mono_shape_column_map',
        ),
        pytest.param(
            'monocular_example.feather',
            {
                'add_columns': {'subject_id': '1'},
            },
            (10, 3),
            marks=pytest.mark.filterwarnings(
                'ignore:Gaze contains samples but no.*:UserWarning',
            ),
            id='feather_mono_shape_add_columns',
        ),
        pytest.param(
            'monocular_example.feather',
            {
                'column_schema_overrides': {'time': float},
            },
            (10, 2),
            marks=pytest.mark.filterwarnings(
                'ignore:Gaze contains samples but no.*:UserWarning',
            ),
            id='feather_mono_shape_column_schema_overrides',
        ),
    ],
)
def test_shapes(filename, kwargs, shape, make_example_file):
    filepath = make_example_file(filename)
    gaze = from_ipc(file=filepath, **kwargs)

    assert gaze.samples.shape == shape


def test_from_ipc_accepts_file_object(make_example_file):
    """Test that from_ipc reads a file object equivalently to a path and keeps it open."""
    filepath = make_example_file('monocular_example.feather')
    expected_gaze = from_ipc(file=filepath)

    with open(filepath, 'rb') as ipc_file:
        buffer = io.BytesIO(ipc_file.read())
    gaze = from_ipc(file=buffer)

    assert not buffer.closed
    assert_frame_equal(gaze.samples, expected_gaze.samples)


@pytest.fixture(name='flat_ipc_file')
def fixture_flat_ipc_file(tmp_path):
    """Write a flat IPC file with unnested sample columns."""
    filepath = tmp_path / 'flat.feather'
    pl.DataFrame({
        't': [0, 1, 2],
        'x_pix': [1.0, 2.0, 3.0],
        'y_pix': [4.0, 5.0, 6.0],
        'x_pos': [0.1, 0.2, 0.3],
        'y_pos': [0.4, 0.5, 0.6],
        'x_vel': [1.0, 1.0, 1.0],
        'y_vel': [2.0, 2.0, 2.0],
        'x_acc': [0.5, 0.5, 0.5],
        'y_acc': [0.6, 0.6, 0.6],
        'dist': [600.0, 601.0, 602.0],
        'trial': [1, 1, 1],
    }).write_ipc(filepath)
    return filepath


def test_from_ipc_nests_columns_like_from_csv(flat_ipc_file):
    """Test that column parameters of from_ipc behave like those of from_csv."""
    gaze = from_ipc(
        flat_ipc_file,
        trial_columns='trial',
        time_column='t',
        time_unit='ms',
        pixel_columns=['x_pix', 'y_pix'],
        position_columns=['x_pos', 'y_pos'],
        velocity_columns=['x_vel', 'y_vel'],
        acceleration_columns=['x_acc', 'y_acc'],
        distance_column='dist',
    )

    assert set(gaze.samples.columns) == {
        'trial', 'time', 'pixel', 'position', 'velocity', 'acceleration', 'distance',
    }
    assert gaze.samples['time'].dtype == pl.Duration('us')
    assert gaze.samples['time'].to_list() == [
        timedelta(milliseconds=0), timedelta(milliseconds=1), timedelta(milliseconds=2),
    ]
    assert gaze.samples['pixel'].to_list() == [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
    assert gaze.samples['position'].to_list() == [[0.1, 0.4], [0.2, 0.5], [0.3, 0.6]]
    assert gaze.samples['velocity'].to_list() == [[1.0, 2.0]] * 3
    assert gaze.samples['acceleration'].to_list() == [[0.5, 0.6]] * 3
    assert gaze.samples['distance'].to_list() == [600.0, 601.0, 602.0]
    assert gaze.trial_columns == ['trial']


@pytest.mark.filterwarnings('ignore:Gaze contains samples but no.*:UserWarning')
def test_from_ipc_without_column_parameters_keeps_samples(flat_ipc_file):
    """Test that omitting the column parameters leaves the loaded columns unchanged."""
    gaze = from_ipc(flat_ipc_file)

    assert gaze.samples.columns == pl.read_ipc(flat_ipc_file).columns


def test_from_ipc_casts_text_component_columns_to_float(tmp_path):
    """Test that a numeric component column stored as text nests as Float64, as in from_csv."""
    filepath = tmp_path / 'text_column.feather'
    pl.DataFrame({
        't': [0, 1, 2],
        'x_pix': ['1.0', '2.0', '3.0'],
        'y_pix': ['4.0', '5.0', '6.0'],
    }).write_ipc(filepath)

    gaze = from_ipc(filepath, time_column='t', time_unit='ms', pixel_columns=['x_pix', 'y_pix'])

    assert gaze.samples.schema['pixel'] == pl.List(pl.Float64)
    assert gaze.samples['pixel'].to_list() == [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
