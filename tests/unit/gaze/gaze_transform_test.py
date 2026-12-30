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
"""Test Gaze transform method."""
import math

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import pymovements as pm


@pytest.fixture(name='experiment')
def fixture_experiment():
    return pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000)


@pytest.mark.parametrize(
    ('gaze_init_kwargs', 'transform_method', 'transform_kwargs', 'expected'),
    [
        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': np.arange(1000, 1100, 1),
                        'x_pix': np.arange(0, 10, 0.1),
                        'y_pix': np.arange(20, 30, 0.1),
                    },
                ),
                'pixel_columns': ['x_pix', 'y_pix'],
            },
            pm.transforms.downsample, {'factor': 1},
            pm.Gaze(
                samples=pl.from_dict(
                    {
                        'time': np.arange(1000, 1100, 1),
                        'x_pix': np.arange(0, 10, 0.1),
                        'y_pix': np.arange(20, 30, 0.1),
                    },
                ),
                pixel_columns=['x_pix', 'y_pix'],
            ),
            id='downsample_factor_1_method_pass',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': np.arange(1000, 1100, 1),
                        'x_pix': np.arange(0, 10, 0.1),
                        'y_pix': np.arange(20, 30, 0.1),
                    },
                ),
                'pixel_columns': ['x_pix', 'y_pix'],
            },
            'downsample', {'factor': 1},
            pm.Gaze(
                samples=pl.from_dict(
                    {
                        'time': np.arange(1000, 1100, 1),
                        'x_pix': np.arange(0, 10, 0.1),
                        'y_pix': np.arange(20, 30, 0.1),
                    },
                ),
                pixel_columns=['x_pix', 'y_pix'],
            ),
            id='downsample_factor_1',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': np.arange(1000, 1010, 1),
                        'x_pix': np.arange(0, 1, 0.1),
                        'y_pix': np.arange(20, 21, 0.1),
                    },
                ),
                'pixel_columns': ['x_pix', 'y_pix'],
            },
            'downsample', {'factor': 2},
            pm.Gaze(
                samples=pl.from_dict(
                    {
                        'time': np.arange(1000, 1010, 2),
                        'x_pix': np.arange(0, 1, 0.2),
                        'y_pix': [20.0, 20.2, 20.4, 20.6, 20.8],
                    },
                ),
                pixel_columns=['x_pix', 'y_pix'],
            ),
            id='downsample_factor_2',
        ),
        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': [1000],
                        'x_pix': [(100 - 1) / 2],
                        'y_pix': [0.0],
                    },
                ),
                'experiment': pm.Experiment(
                    sampling_rate=1000,
                    screen_width_px=100,
                    screen_height_px=100,
                    screen_width_cm=100,
                    screen_height_cm=100,
                    distance_cm=100,
                    origin='center',
                ),
                'pixel_columns': ['x_pix', 'y_pix'],
            },
            'center_origin', {},
            pm.Gaze(
                samples=pl.from_dict(
                    {
                        'time': [1000],
                        'x_pix': [(100 - 1) / 2],
                        'y_pix': [0.0],
                    },
                ),
                pixel_columns=['x_pix', 'y_pix'],
            ),
            id='center_origin_center',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': [1000, 1000],
                        'x_pix': [(100 - 1) / 2, (100 - 1) / 2],
                        'y_pix': [0.0, 0.0],
                    },
                ),
                'experiment': pm.Experiment(
                    sampling_rate=1000,
                    screen_width_px=100,
                    screen_height_px=100,
                    screen_width_cm=100,
                    screen_height_cm=100,
                    distance_cm=100,
                    origin='upper left',
                ),
                'pixel_columns': ['x_pix', 'y_pix'],
            },
            'center_origin', {},
            pm.Gaze(
                samples=pl.from_dict(
                    {
                        'time': [1000, 1000],
                        'x_pix': [0.0, 0.0],
                        'y_pix': [-(100 - 1) / 2, -(100 - 1) / 2],
                    },
                ),
                pixel_columns=['x_pix', 'y_pix'],
            ),
            id='center_origin_upper_left',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': [1000, 1000],
                        'x_pix': [(100 - 1) / 2, (100 - 1) / 2],
                        'y_pix': [0.0, 0.0],
                    },
                ),
                'experiment': pm.Experiment(
                    sampling_rate=1000,
                    screen_width_px=100,
                    screen_height_px=100,
                    screen_width_cm=100,
                    screen_height_cm=100,
                    distance_cm=100,
                    origin='center',
                ),
                'pixel_columns': ['x_pix', 'y_pix'],
            },
            'pix2deg', {},
            pm.Gaze(
                samples=pl.from_dict(
                    {
                        'time': [1000, 1000],
                        'x_pix': [49.5, 49.5],
                        'y_pix': [0.0, 0.0],
                        'x_dva': [26.3354, 26.3354],
                        'y_dva': [0.0, 0.0],
                    },
                ),
                pixel_columns=['x_pix', 'y_pix'],
                position_columns=['x_dva', 'y_dva'],
            ),
            id='pix2deg_origin_center',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': [1000, 1000],
                        'x_pix': [(100 - 1) / 2, (100 - 1) / 2],
                        'y_pix': [0.0, 0.0],
                    },
                ),
                'experiment': pm.Experiment(
                    sampling_rate=1000,
                    screen_width_px=100,
                    screen_height_px=100,
                    screen_width_cm=100,
                    screen_height_cm=100,
                    distance_cm=100,
                    origin='center',
                ),
                'pixel_columns': ['x_pix', 'y_pix'],
            },
            'pix2deg', {'n_components': 2},
            pm.Gaze(
                samples=pl.from_dict(
                    {
                        'time': [1000, 1000],
                        'x_pix': [49.5, 49.5],
                        'y_pix': [0.0, 0.0],
                        'x_dva': [26.3354, 26.3354],
                        'y_dva': [0.0, 0.0],
                    },
                ),
                pixel_columns=['x_pix', 'y_pix'],
                position_columns=['x_dva', 'y_dva'],
            ),
            id='pix2deg_origin_center_explicit_n_components',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': [1000],
                        'x_pix': [(100 - 1) / 2],
                        'y_pix': [0.0],
                    },
                ),
                'experiment': pm.Experiment(
                    sampling_rate=1000,
                    screen_width_px=100,
                    screen_height_px=100,
                    screen_width_cm=100,
                    screen_height_cm=100,
                    distance_cm=100,
                    origin='upper left',
                ),
                'pixel_columns': ['x_pix', 'y_pix'],
            },
            'pix2deg', {},
            pm.Gaze(
                samples=pl.from_dict(
                    {
                        'time': [1000],
                        'x_pix': [49.5],
                        'y_pix': [0.0],
                        'x_dva': [0.0],
                        'y_dva': [-26.3354],
                    },
                ),
                pixel_columns=['x_pix', 'y_pix'],
                position_columns=['x_dva', 'y_dva'],
            ),
            id='pix2deg_origin_upper_left',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': [1000, 1000],
                        'x_pix': [(100 - 1) / 2, (100 - 1) / 2],
                        'y_pix': [0.0, 0.0],
                        'distance': [1000, 1000],
                    },
                ),
                'experiment': pm.Experiment(
                    sampling_rate=1000,
                    screen_width_px=100,
                    screen_height_px=100,
                    screen_width_cm=100,
                    screen_height_cm=100,
                    distance_cm=None,
                    origin='center',
                ),
                'pixel_columns': ['x_pix', 'y_pix'],
                'distance_column': 'distance',
            },
            'pix2deg', {},
            pm.Gaze(
                samples=pl.from_dict(
                    {
                        'time': [1000, 1000],
                        'x_pix': [49.5, 49.5],
                        'y_pix': [0.0, 0.0],
                        'x_dva': [26.3354, 26.3354],
                        'y_dva': [0.0, 0.0],
                        'distance': [1000, 1000],
                    },
                ),
                pixel_columns=['x_pix', 'y_pix'],
                position_columns=['x_dva', 'y_dva'],
            ),
            id='pix2deg_origin_center_distance_column',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': [1000, 1000],
                        'x_pix': [(100 - 1) / 2, (100 - 1) / 2],
                        'y_pix': [0.0, 0.0],
                        'distance': [1000, 1000],
                    },
                ),
                'experiment': pm.Experiment(
                    sampling_rate=1000,
                    screen_width_px=100,
                    screen_height_px=100,
                    screen_width_cm=100,
                    screen_height_cm=100,
                    distance_cm=None,
                    origin='center',
                ),
                'pixel_columns': ['x_pix', 'y_pix'],
                'distance_column': 'distance',
            },
            'pix2deg', {'n_components': 2},
            pm.Gaze(
                samples=pl.from_dict(
                    {
                        'time': [1000, 1000],
                        'x_pix': [49.5, 49.5],
                        'y_pix': [0.0, 0.0],
                        'x_dva': [26.3354, 26.3354],
                        'y_dva': [0.0, 0.0],
                        'distance': [1000, 1000],
                    },
                ),
                pixel_columns=['x_pix', 'y_pix'],
                position_columns=['x_dva', 'y_dva'],
                distance_column='distance',
            ),
            id='pix2deg_origin_center_explicit_n_components_distance_column',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': [1000, 1000],
                        'x_pix': [(100 - 1) / 2, (100 - 1) / 2],
                        'y_pix': [0.0, 0.0],
                        'distance': [1000, 1000],
                    },
                ),
                'experiment': pm.Experiment(
                    sampling_rate=1000,
                    screen_width_px=100,
                    screen_height_px=100,
                    screen_width_cm=100,
                    screen_height_cm=100,
                    distance_cm=None,
                    origin='center',
                ),
                'pixel_columns': ['x_pix', 'y_pix'],
            },
            'pix2deg', {'distance': 'distance'},
            pm.Gaze(
                samples=pl.from_dict(
                    {
                        'time': [1000, 1000],
                        'x_pix': [49.5, 49.5],
                        'y_pix': [0.0, 0.0],
                        'x_dva': [26.3354, 26.3354],
                        'y_dva': [0.0, 0.0],
                        'distance': [1000, 1000],
                    },
                ),
                pixel_columns=['x_pix', 'y_pix'],
                position_columns=['x_dva', 'y_dva'],
            ),
            id='pix2deg_origin_center_explicit_distance_column',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': [1000],
                        'x_pix': [(100 - 1) / 2],
                        'y_pix': [0.0],
                        'distance': [1000],
                    },
                ),
                'experiment': pm.Experiment(
                    sampling_rate=1000,
                    screen_width_px=100,
                    screen_height_px=100,
                    screen_width_cm=100,
                    screen_height_cm=100,
                    distance_cm=None,
                ),
                'pixel_columns': ['x_pix', 'y_pix'],
                'distance_column': 'distance',
            },
            'pix2deg', {},
            pm.Gaze(
                samples=pl.from_dict(
                    {
                        'time': [1000],
                        'x_pix': [49.5],
                        'y_pix': [0.0],
                        'x_dva': [0.0],
                        'y_dva': [-26.3354],
                        'distance': [1000],
                    },
                ),
                pixel_columns=['x_pix', 'y_pix'],
                position_columns=['x_dva', 'y_dva'],
                distance_column='distance',
            ),
            id='pix2deg_origin_upper_left_default_distance_column',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': [1000],
                        'x_pix': [(100 - 1) / 2],
                        'y_pix': [0.0],
                        'distance': [1000],
                    },
                ),
                'experiment': pm.Experiment(
                    sampling_rate=1000,
                    screen_width_px=100,
                    screen_height_px=100,
                    screen_width_cm=100,
                    screen_height_cm=100,
                    distance_cm=None,
                    origin='upper left',
                ),
                'pixel_columns': ['x_pix', 'y_pix'],
                'distance_column': 'distance',
            },
            'pix2deg', {},
            pm.Gaze(
                samples=pl.from_dict(
                    {
                        'time': [1000],
                        'x_pix': [49.5],
                        'y_pix': [0.0],
                        'x_dva': [0.0],
                        'y_dva': [-26.3354],
                        'distance': [1000],
                    },
                ),
                pixel_columns=['x_pix', 'y_pix'],
                position_columns=['x_dva', 'y_dva'],
                distance_column='distance',
            ),
            id='pix2deg_origin_upper_left_from_experiment_distance_column',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': [1000, 1000],
                        'x_dva': [26.335410003881346, 26.335410003881346],
                        'y_dva': [0.0, 0.0],
                    },
                ),
                'experiment': pm.Experiment(
                    sampling_rate=1000,
                    screen_width_px=100,
                    screen_height_px=100,
                    screen_width_cm=100,
                    screen_height_cm=100,
                    distance_cm=100,
                    origin='center',
                ),
                'position_columns': ['x_dva', 'y_dva'],
            },
            'deg2pix', {'pixel_origin': 'center'},
            pm.Gaze(
                samples=pl.from_dict(
                    {
                        'time': [1000, 1000],
                        'x_pix': [49.5, 49.5],
                        'y_pix': [0.0, 0.0],
                        'x_dva': [26.335410003881346, 26.335410003881346],
                        'y_dva': [0.0, 0.0],
                    },
                ),
                pixel_columns=['x_pix', 'y_pix'],
                position_columns=['x_dva', 'y_dva'],
            ),
            id='deg2pix_origin_center',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': [1000],
                        'x_dva': [0.0],
                        'y_dva': [-26.335410003881346],
                    },
                ),
                'experiment': pm.Experiment(
                    sampling_rate=1000,
                    screen_width_px=100,
                    screen_height_px=100,
                    screen_width_cm=100,
                    screen_height_cm=100,
                    distance_cm=100,
                ),
                'position_columns': ['x_dva', 'y_dva'],
            },
            'deg2pix', {},
            pm.Gaze(
                samples=pl.from_dict(
                    {
                        'time': [1000],
                        'x_pix': [49.5],
                        'y_pix': [0.0],
                        'x_dva': [0.0],
                        'y_dva': [-26.335410003881346],
                    },
                ),
                pixel_columns=['x_pix', 'y_pix'],
                position_columns=['x_dva', 'y_dva'],
            ),
            id='deg2pix_origin_upper_left_default',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': [1000],
                        'x_dva': [0.0],
                        'y_dva': [-26.335410003881346],
                    },
                ),
                'experiment': pm.Experiment(
                    sampling_rate=1000,
                    screen_width_px=100,
                    screen_height_px=100,
                    screen_width_cm=100,
                    screen_height_cm=100,
                    distance_cm=100,
                    origin='upper left',
                ),
                'position_columns': ['x_dva', 'y_dva'],
            },
            'deg2pix', {},
            pm.Gaze(
                samples=pl.from_dict(
                    {
                        'time': [1000],
                        'x_pix': [49.5],
                        'y_pix': [0.0],
                        'x_dva': [0.0],
                        'y_dva': [-26.335410003881346],
                    },
                ),
                pixel_columns=['x_pix', 'y_pix'],
                position_columns=['x_dva', 'y_dva'],
            ),
            id='deg2pix_origin_upper_left_from_experiment',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': [1000, 1000],
                        'x_dva': [26.3354, 26.3354],
                        'y_dva': [0.0, 0.0],
                        'distance': [1000, 1000],
                    },
                ),
                'experiment': pm.Experiment(
                    sampling_rate=1000,
                    screen_width_px=100,
                    screen_height_px=100,
                    screen_width_cm=100,
                    screen_height_cm=100,
                    distance_cm=None,
                    origin='center',
                ),
                'position_columns': ['x_dva', 'y_dva'],
                'distance_column': 'distance',
            },
            'deg2pix', {'pixel_origin': 'center'},
            pm.Gaze(
                samples=pl.from_dict(
                    {
                        'time': [1000, 1000],
                        'x_pix': [49.5, 49.5],
                        'y_pix': [0.0, 0.0],
                        'x_dva': [26.3354, 26.3354],
                        'y_dva': [0.0, 0.0],
                        'distance': [1000, 1000],
                    },
                ),
                pixel_columns=['x_pix', 'y_pix'],
                position_columns=['x_dva', 'y_dva'],
            ),
            id='deg2pix_origin_center_distance_column',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'trial_id': [1, 1, 1, 2, 2, 2],
                        'time': [1000, 1001, 1002, 1003, 1004, 1005],
                        'x_dva': [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                        'y_dva': [1.0, 1.1, 1.2, 1.0, 1.1, 1.2],
                    },
                ),
                'experiment': pm.Experiment(
                    sampling_rate=1000,
                    screen_width_px=100,
                    screen_height_px=100,
                    screen_width_cm=100,
                    screen_height_cm=100,
                    distance_cm=100,
                    origin='upper left',
                ),
                'position_columns': ['x_dva', 'y_dva'],
            },
            'pos2vel', {'method': 'preceding'},
            pm.Gaze(
                samples=pl.from_dict(
                    {
                        'trial_id': [1, 1, 1, 2, 2, 2],
                        'time': [1000, 1001, 1002, 1003, 1004, 1005],
                        'x_dva': [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                        'y_dva': [1.0, 1.1, 1.2, 1.0, 1.1, 1.2],
                        'x_vel': [None, 0.0, 0.0, 0.0, 0.0, 0.0],
                        'y_vel': [None, 100.0, 100.0, -200.0, 100.0, 100.0],
                    },
                ),
                position_columns=['x_dva', 'y_dva'],
                velocity_columns=['x_vel', 'y_vel'],
            ),
            id='pos2vel_preceding',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': [1000, 1001, 1002],
                        'x_dva': [1.0, 1.0, 1.0],
                        'y_dva': [1.0, 1.1, 1.2],
                    },
                ),
                'experiment': pm.Experiment(
                    sampling_rate=1000,
                    screen_width_px=100,
                    screen_height_px=100,
                    screen_width_cm=100,
                    screen_height_cm=100,
                    distance_cm=100,
                    origin='upper left',
                ),
                'position_columns': ['x_dva', 'y_dva'],
            },
            'pos2vel', {'method': 'neighbors'},
            pm.Gaze(
                samples=pl.from_dict(
                    {
                        'time': [1000, 1001, 1002],
                        'x_dva': [1.0, 1.0, 1.0],
                        'y_dva': [1.0, 1.1, 1.2],
                        'x_vel': [None, 0.0, None],
                        'y_vel': [None, 100.0, None],
                    },
                ),
                position_columns=['x_dva', 'y_dva'],
                velocity_columns=['x_vel', 'y_vel'],
            ),
            id='pos2vel_neighbors',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': [1000, 1001, 1002, 1003, 1004],
                        'x_dva': [1.0, 1.0, 1.0, 1.0, 1.0],
                        'y_dva': [1.0, 1.1, 1.2, 1.3, 1.4],
                    },
                ),
                'experiment': pm.Experiment(
                    sampling_rate=1000,
                    screen_width_px=100,
                    screen_height_px=100,
                    screen_width_cm=100,
                    screen_height_cm=100,
                    distance_cm=100,
                    origin='upper left',
                ),
                'position_columns': ['x_dva', 'y_dva'],
            },
            'pos2vel', {'method': 'fivepoint'},
            pm.Gaze(
                samples=pl.from_dict(
                    {
                        'time': [1000, 1001, 1002, 1003, 1004],
                        'x_dva': [1.0, 1.0, 1.0, 1.0, 1.0],
                        'y_dva': [1.0, 1.1, 1.2, 1.3, 1.4],
                        'x_vel': [None, None, 0.0, None, None],
                        'y_vel': [None, None, 100.0, None, None],
                    },
                ),
                position_columns=['x_dva', 'y_dva'],
                velocity_columns=['x_vel', 'y_vel'],
            ),
            id='pos2vel_fivepoint',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'trial_id': [1, 1, 1, 2, 2, 2],
                        'time': [1000, 1001, 1002, 1003, 1004, 1005],
                        'x_dva': [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                        'y_dva': [1.0, 1.1, 1.2, 1.0, 1.1, 1.2],
                    },
                ),
                'experiment': pm.Experiment(
                    sampling_rate=1000,
                    screen_width_px=100,
                    screen_height_px=100,
                    screen_width_cm=100,
                    screen_height_cm=100,
                    distance_cm=100,
                    origin='upper left',
                ),
                'position_columns': ['x_dva', 'y_dva'],
                'trial_columns': 'trial_id',
            },
            'pos2vel', {'method': 'preceding'},
            pm.Gaze(
                samples=pl.from_dict(
                    {
                        'trial_id': [1, 1, 1, 2, 2, 2],
                        'time': [1000, 1001, 1002, 1003, 1004, 1005],
                        'x_dva': [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                        'y_dva': [1.0, 1.1, 1.2, 1.0, 1.1, 1.2],
                        'x_vel': [None, 0.0, 0.0, None, 0.0, 0.0],
                        'y_vel': [None, 100.0, 100.0, None, 100.0, 100.0],
                    },
                ),
                position_columns=['x_dva', 'y_dva'],
                velocity_columns=['x_vel', 'y_vel'],
            ),
            id='pos2vel_preceding_trialize_single_column_str',
        ),
        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': [1000, 1001, 1002, 1003, 1004, 1005],
                        'x_dva': [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                        'y_dva': [2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
                    },
                ),
                'position_columns': ['x_dva', 'y_dva'],
            },
            'smooth', {'method': 'moving_average', 'window_length': 3},
            pm.Gaze(
                samples=pl.from_dict(
                    {
                        'time': [1000, 1001, 1002, 1003, 1004, 1005],
                        'x_dva': [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                        'y_dva': [2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
                    },
                ),
                position_columns=['x_dva', 'y_dva'],
            ),
            id='smooth',
        ),
        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': [1000, 1001, 1002, 1003, 1004, 1005],
                        'x_dva': [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                        'y_dva': [2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
                    },
                ),
                'position_columns': ['x_dva', 'y_dva'],
            },
            pm.transforms.smooth, {'method': 'moving_average', 'window_length': 3},
            pm.Gaze(
                samples=pl.from_dict(
                    {
                        'time': [1000, 1001, 1002, 1003, 1004, 1005],
                        'x_dva': [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                        'y_dva': [2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
                    },
                ),
                position_columns=['x_dva', 'y_dva'],
            ),
            id='smooth_method_pass',
        ),

        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': [1000, 1001, 1002, 1003],
                        'x_pix': [-50, 5, 50, None],
                        'y_pix': [4, 5, 6, 7],
                    },
                ),
                'pixel_columns': ['x_pix', 'y_pix'],
            },
            'clip', {
                'input_column': 'pixel', 'output_column': 'pixel', 'n_components': 2,
                'lower_bound': 1, 'upper_bound': 10,
            },
            pm.Gaze(
                samples=pl.from_dict(
                    {
                        'time': [1000, 1001, 1002, 1003],
                        'x_pix': [1, 5, 10, None],
                        'y_pix': [4, 5, 6, 7],
                    },
                ),
                pixel_columns=['x_pix', 'y_pix'],
            ),
            id='clip',
        ),

    ],
)
def test_gaze_transform_expected_frame(
        gaze_init_kwargs, transform_method, transform_kwargs, expected,
):
    gaze = pm.Gaze(**gaze_init_kwargs)
    gaze.transform(transform_method, **transform_kwargs)

    # the deg2pix test cases result in a column order different to the default ordering
    check_column_order = not transform_method == 'deg2pix'

    assert_frame_equal(
        gaze.samples,
        expected.samples,
        check_column_order=check_column_order,
    )


@pytest.mark.parametrize(
    (
        'gaze_init_kwargs',
        'transform_method',
        'transform_kwargs',
        'expected_result',
        'expected_warning',
    ),
    [
        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': [1000],
                        'x_pix': [(100 - 1) / 2],
                        'y_pix': [0.0],
                        'distance': [1000],
                    },
                ),
                'experiment': pm.Experiment(
                    sampling_rate=1000,
                    screen_width_px=100,
                    screen_height_px=100,
                    screen_width_cm=100,
                    screen_height_cm=100,
                    distance_cm=1,
                    origin='upper left',
                ),
                'pixel_columns': ['x_pix', 'y_pix'],
                'distance_column': 'distance',
            },
            'pix2deg', {},
            pm.Gaze(
                samples=pl.from_dict(
                    {
                        'time': [1000],
                        'x_pix': [49.5],
                        'y_pix': [0.0],
                        'x_dva': [0.0],
                        'y_dva': [-26.3354],
                        'distance': [1000],
                    },
                ),
                pixel_columns=['x_pix', 'y_pix'],
                position_columns=['x_dva', 'y_dva'],
                distance_column='distance',
            ),
            UserWarning,
            id='pix2deg_distance_experiment_and_distance_column_defaults_to_column',
        ),
    ],
)
def test_gaze_transform_expected_samples_warning(
        gaze_init_kwargs, transform_method, transform_kwargs, expected_result, expected_warning,
):
    with pytest.warns(expected_warning):
        gaze = pm.Gaze(**gaze_init_kwargs)
        gaze.transform(transform_method, **transform_kwargs)

        assert_frame_equal(gaze.samples, expected_result.samples)


@pytest.mark.parametrize(
    ('init_kwargs', 'exception', 'exception_msg'),
    [
        pytest.param(
            {
                'samples': pl.DataFrame(schema={'x': pl.Float64, 'y': pl.Float64}),
                'pixel_columns': 1,
            },
            TypeError,
            'pixel_columns must be of type list, but is of type int',
            id='pixel_columns_int',
        ),
    ],
)
def test_gaze_transform_raises_exception(init_kwargs, exception, exception_msg):
    with pytest.raises(exception) as excinfo:
        pm.Gaze(**init_kwargs)

    msg, = excinfo.value.args
    assert msg == exception_msg


@pytest.mark.parametrize(
    ('samples', 'pixel_columns'),
    [
        pytest.param(
            {'x': [0.0], 'y': [0.0]},
            ['x', 'y'],
            id='two_components',
        ),
        pytest.param(
            {'t': [0], 'x': [0.0], 'y': [0.0]},
            ['x', 'y'],
            id='two_components_and_time',
        ),
        pytest.param(
            {'xl': [0.0], 'yl': [0.0], 'xr': [0.0], 'yr': [0.0]},
            ['xl', 'yl', 'xr', 'yr'],
            id='four_components',
        ),
        pytest.param(
            {'xl': [0.0], 'yl': [0.0], 'xr': [0.0], 'yr': [0.0], 'xa': [0.0], 'ya': [0.0]},
            ['xl', 'yl', 'xr', 'yr', 'xa', 'ya'],
            id='six_components',
        ),
    ],
)
def test_gaze_pix2deg_creates_position_column(samples, experiment, pixel_columns):
    gaze = pm.Gaze(
        samples=pl.from_dict(samples),
        experiment=experiment,
        pixel_columns=pixel_columns,
    )
    gaze.pix2deg()
    assert 'position' in gaze.columns


@pytest.mark.parametrize(
    ('init_kwargs', 'exception', 'expected_msg'),
    [
        pytest.param(
            {
                'samples': pl.DataFrame(schema={'x': pl.Float64, 'y': pl.Float64}),
                'experiment': pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            },
            AttributeError,
            'Number of components required but no gaze components could be inferred.',
            id='no_column_components',
        ),
        pytest.param(
            {
                'samples': pl.from_dict({'x': [0.1], 'y': [0.2]}),
                'experiment': pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
                'acceleration_columns': ['x', 'y'],
            },
            pl.exceptions.ColumnNotFoundError,
            (
                "Neither is 'pixel' in the samples dataframe columns, "
                'nor is a pixel column explicitly specified. '
                'You can specify the pixel column via: '
                'pix2deg(pixel_column="name_of_your_pixel_column"). '
                "Available columns in samples dataframe are: ['time', 'acceleration']"
            ),
            id='no_pixel_column',
        ),
        pytest.param(
            {
                'samples': pl.DataFrame(schema={'x': pl.Float64, 'y': pl.Float64}),
                'pixel_columns': ['x', 'y'],
            },
            AttributeError,
            'experiment must not be None for this method to work',
            id='no_experiment',
        ),
        pytest.param(
            {
                'samples': pl.DataFrame(schema={'x': pl.Float64, 'y': pl.Float64}),
                'experiment': pm.Experiment(1024, 768, 38, 30, None, 'center', 1000),
                'pixel_columns': ['x', 'y'],
            },
            AttributeError,
            'Neither eye-to-screen distance is in the columns of the samples dataframe '
            'nor experiment eye-to-screen distance is specified.',
            id='no_distance_column_no_experiment_distance',
        ),
        pytest.param(
            {
                'samples': pl.DataFrame(schema={'x': pl.Float64, 'y': pl.Float64}),
                'experiment': pm.Experiment(1024, 768, 38, 30, None, 'center', 1000),
                'pixel_columns': ['x', 'y'],
                'distance_column': 'distance',
            },
            AttributeError,
            'Neither eye-to-screen distance is in the columns of the samples dataframe '
            'nor experiment eye-to-screen distance is specified.',
            id='distance_column_not_in_dataframe',
        ),
    ],
)
def test_gaze_pix2deg_exceptions(init_kwargs, exception, expected_msg):
    gaze = pm.Gaze(**init_kwargs)

    with pytest.raises(exception) as excinfo:
        gaze.pix2deg()

    msg, = excinfo.value.args
    assert msg.startswith(expected_msg)


@pytest.mark.parametrize(
    ('init_kwargs', 'warning', 'expected_msg'),
    [
        pytest.param(
            {
                'samples': pl.DataFrame(schema={'d': pl.Float64, 'x': pl.Float64, 'y': pl.Float64}),
                'experiment': pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
                'pixel_columns': ['x', 'y'],
                'distance_column': 'd',
            },
            UserWarning,
            "Both a distance column and experiment's "
            'eye-to-screen distance are specified. '
            'Using eye-to-screen distances from column '
            "'distance' in the samples dataframe.",
            id='both_distance_column_and_experiment_distance',
        ),
    ],
)
def test_gaze_pix2deg_warnings(init_kwargs, warning, expected_msg):
    gaze = pm.Gaze(**init_kwargs)

    with pytest.warns(warning) as excinfo:
        gaze.pix2deg()

    msg = excinfo[0].message.args[0]
    assert msg == expected_msg


@pytest.mark.parametrize(
    ('init_kwargs', 'exception', 'expected_msg'),
    [
        pytest.param(
            {
                'samples': pl.DataFrame(schema={'x': pl.Float64, 'y': pl.Float64}),
                'experiment': pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            },
            AttributeError,
            'Number of components required but no gaze components could be inferred.',
            id='no_column_components',
        ),
        pytest.param(
            {
                'samples': pl.from_dict({'x': [0.1], 'y': [0.2]}),
                'experiment': pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
                'acceleration_columns': ['x', 'y'],
            },
            pl.exceptions.ColumnNotFoundError,
            "The specified 'position_column' (position) "
            'is not found in the samples dataframe columns. '
            'You can specify the position column via: '
            'deg2pix'
            '(position_column="name_of_your_position_column"). '
            "Available columns in samples dataframe are: ['time', 'acceleration']",
            id='no_position_column',
        ),
        pytest.param(
            {
                'samples': pl.DataFrame(schema={'x': pl.Float64, 'y': pl.Float64}),
                'pixel_columns': ['x', 'y'],
            },
            AttributeError,
            'experiment must not be None for this method to work',
            id='no_experiment',
        ),
        pytest.param(
            {
                'samples': pl.DataFrame(schema={'x': pl.Float64, 'y': pl.Float64}),
                'experiment': pm.Experiment(1024, 768, 38, 30, None, 'center', 1000),
                'position_columns': ['x', 'y'],
            },
            AttributeError,
            'Neither eye-to-screen distance is in the columns of the samples dataframe '
            'nor experiment eye-to-screen distance is specified.',
            id='no_distance_column_no_experiment_distance',
        ),
        pytest.param(
            {
                'samples': pl.DataFrame(schema={'x': pl.Float64, 'y': pl.Float64}),
                'experiment': pm.Experiment(1024, 768, 38, 30, None, 'center', 1000),
                'position_columns': ['x', 'y'],
                'distance_column': 'distance',
            },
            AttributeError,
            'Neither eye-to-screen distance is in the columns of the samples dataframe '
            'nor experiment eye-to-screen distance is specified.',
            id='distance_column_not_in_dataframe',
        ),
    ],
)
def test_gaze_deg2pix_exceptions(init_kwargs, exception, expected_msg):
    gaze = pm.Gaze(**init_kwargs)

    with pytest.raises(exception) as excinfo:
        gaze.deg2pix()

    msg, = excinfo.value.args
    assert msg.startswith(expected_msg)


@pytest.mark.parametrize(
    ('samples', 'position_columns'),
    [
        pytest.param(
            {'x': [0.0], 'y': [0.0]},
            ['x', 'y'],
            id='two_components',
        ),
        pytest.param(
            {'t': [0], 'x': [0.0], 'y': [0.0]},
            ['x', 'y'],
            id='two_components_and_time',
        ),
        pytest.param(
            {'xl': [0.0], 'yl': [0.0], 'xr': [0.0], 'yr': [0.0]},
            ['xl', 'yl', 'xr', 'yr'],
            id='four_components',
        ),
        pytest.param(
            {'xl': [0.0], 'yl': [0.0], 'xr': [0.0], 'yr': [0.0], 'xa': [0.0], 'ya': [0.0]},
            ['xl', 'yl', 'xr', 'yr', 'xa', 'ya'],
            id='six_components',
        ),
    ],
)
def test_gaze_pos2acc_creates_acceleration_column(samples, experiment, position_columns):
    gaze = pm.Gaze(
        samples=pl.from_dict(samples),
        experiment=experiment,
        position_columns=position_columns,
    )
    gaze.pos2acc()
    assert 'acceleration' in gaze.columns


@pytest.mark.parametrize(
    ('init_kwargs', 'exception', 'expected_msg'),
    [
        pytest.param(
            {
                'samples': pl.DataFrame(schema={'x': pl.Float64, 'y': pl.Float64}),
                'experiment': pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            },
            AttributeError,
            'Number of components required but no gaze components could be inferred.',
            id='no_column_components',
        ),
        pytest.param(
            {
                'samples': pl.from_dict({'x': [0.1], 'y': [0.2]}),
                'experiment': pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
                'pixel_columns': ['x', 'y'],
            },
            pl.exceptions.ColumnNotFoundError,
            (
                "Neither is 'position' in the samples dataframe columns, "
                'nor is a position column explicitly specified. '
                "Since the samples dataframe has a 'pixel' column, "
                'consider running pix2deg() before pos2acc(). If you want to run transformations '
                "in pixel units, you can do so by using pos2acc(position_column='pixel'). "
                "Available columns in samples dataframe are: ['time', 'pixel']"
            ),
            id='no_position_column_but_has_pixel_column',
        ),
        pytest.param(
            {
                'samples': pl.from_dict({'x': [0.1], 'y': [0.2]}),
                'experiment': pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
                'acceleration_columns': ['x', 'y'],
            },
            pl.exceptions.ColumnNotFoundError,
            (
                "Neither is 'position' in the samples dataframe columns, "
                'nor is a position column explicitly specified. '
                'You can specify the position column via: '
                'pos2acc(position_column="your_position_column"). '
                "Available columns in samples dataframe are: ['time', 'acceleration']"
            ),
            id='no_position_column',
        ),
        pytest.param(
            {
                'samples': pl.DataFrame(schema={'x': pl.Float64, 'y': pl.Float64}),
                'position_columns': ['x', 'y'],
            },
            AttributeError,
            'experiment must not be None for this method to work',
            id='no_experiment',
        ),
    ],
)
def test_gaze_pos2acc_exceptions(init_kwargs, exception, expected_msg):
    gaze = pm.Gaze(**init_kwargs)

    with pytest.raises(exception) as excinfo:
        gaze.pos2acc()

    msg, = excinfo.value.args
    assert msg.startswith(expected_msg)


@pytest.mark.parametrize(
    ('samples', 'position_columns'),
    [
        pytest.param(
            {'x': [0.0], 'y': [0.0]},
            ['x', 'y'],
            id='two_components',
        ),
        pytest.param(
            {'t': [0], 'x': [0.0], 'y': [0.0]},
            ['x', 'y'],
            id='two_components_and_time',
        ),
        pytest.param(
            {'xl': [0.0], 'yl': [0.0], 'xr': [0.0], 'yr': [0.0]},
            ['xl', 'yl', 'xr', 'yr'],
            id='four_components',
        ),
        pytest.param(
            {'xl': [0.0], 'yl': [0.0], 'xr': [0.0], 'yr': [0.0], 'xa': [0.0], 'ya': [0.0]},
            ['xl', 'yl', 'xr', 'yr', 'xa', 'ya'],
            id='six_components',
        ),
    ],
)
def test_gaze_pos2vel_creates_velocity_column(samples, experiment, position_columns):
    gaze = pm.Gaze(
        samples=pl.from_dict(samples),
        experiment=experiment,
        position_columns=position_columns,
    )
    gaze.pos2vel(method='savitzky_golay', window_length=7, degree=2)
    assert 'velocity' in gaze.columns


def test_gaze_clip_creates_new_column(experiment):
    gaze = pm.Gaze(
        samples=pl.from_dict(
            {
                'time': [1000, 1001, 1002, 1003],
                'x_pix': [1, 5, 10, None],
                'y_pix': [4, 5, 6, 7],
            },
        ),
        experiment=experiment,
        pixel_columns=['x_pix', 'y_pix'],
    )
    gaze.clip(
        input_column='pixel',
        output_column='pixel_new',
        n_components=2,
        lower_bound=1,
        upper_bound=10,
    )
    assert 'pixel_new' in gaze.columns


@pytest.mark.parametrize(
    ('init_kwargs', 'exception', 'expected_msg'),
    [
        pytest.param(
            {
                'samples': pl.DataFrame(schema={'x': pl.Float64, 'y': pl.Float64}),
                'experiment': pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            },
            AttributeError,
            'Number of components required but no gaze components could be inferred.',
            id='no_column_components',
        ),
        pytest.param(
            {
                'samples': pl.from_dict({'x': [0.1], 'y': [0.2]}),
                'experiment': pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
                'pixel_columns': ['x', 'y'],
            },
            pl.exceptions.ColumnNotFoundError,
            (
                "Neither is 'position' in the samples dataframe columns, "
                'nor is a position column explicitly specified. '
                "Since the samples dataframe has a 'pixel' column, "
                'consider running pix2deg() before pos2vel(). If you want to run transformations '
                "in pixel units, you can do so by using pos2vel(position_column='pixel'). "
                "Available columns in samples dataframe are: ['time', 'pixel']"
            ),
            id='no_position_column_but_has_pixel_column',
        ),
        pytest.param(
            {
                'samples': pl.from_dict({'x': [0.1], 'y': [0.2]}),
                'experiment': pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
                'acceleration_columns': ['x', 'y'],
            },
            pl.exceptions.ColumnNotFoundError,
            (
                "Neither is 'position' in the samples dataframe columns, "
                'nor is a position column explicitly specified. '
                'You can specify the position column via: '
                'pos2vel(position_column="your_position_column"). '
                "Available columns in samples dataframe are: ['time', 'acceleration']"
            ),
            id='no_position_column',
        ),
        pytest.param(
            {
                'samples': pl.DataFrame(schema={'x': pl.Float64, 'y': pl.Float64}),
                'position_columns': ['x', 'y'],
            },
            AttributeError,
            'experiment must not be None for this method to work',
            id='no_experiment',
        ),
    ],
)
def test_gaze_pos2vel_exceptions(init_kwargs, exception, expected_msg):
    gaze = pm.Gaze(**init_kwargs)

    with pytest.raises(exception) as excinfo:
        gaze.pos2vel()

    msg, = excinfo.value.args
    assert msg.startswith(expected_msg)


@pytest.mark.parametrize(
    ('gaze_init_kwargs', 'kwargs', 'expected'),
    [
        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': [1000, 1001, 1002, 1003, 1004, 1005],
                        'x_pix': [0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
                        'y_pix': [0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
                        'x_dva': [0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
                        'y_dva': [0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
                    },
                ),
                'pixel_columns': ['x_pix', 'y_pix'],
                'position_columns': ['x_dva', 'y_dva'],
            },
            {'method': 'moving_average', 'column': 'pixel', 'window_length': 3},
            pm.Gaze(
                samples=pl.from_dict(
                    {
                        'time': [1000, 1001, 1002, 1003, 1004, 1005],
                        'x_pix': [1 / 3, 1 / 3, 1 / 3, 1 / 3, 1 / 3, 1 / 3],
                        'y_pix': [1 / 3, 1 / 3, 1 / 3, 1 / 3, 1 / 3, 1 / 3],
                        'x_dva': [0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
                        'y_dva': [0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
                    },
                ),
                pixel_columns=['x_pix', 'y_pix'],
                position_columns=['x_dva', 'y_dva'],
            ),
            id='pixel',
        ),
        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': [1000, 1001, 1002, 1003, 1004, 1005],
                        'x_pix': [0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
                        'y_pix': [0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
                        'x_dva': [0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
                        'y_dva': [0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
                    },
                ),
                'pixel_columns': ['x_pix', 'y_pix'],
                'position_columns': ['x_dva', 'y_dva'],
            },
            {'method': 'moving_average', 'column': 'position', 'window_length': 3},
            pm.Gaze(
                samples=pl.from_dict(
                    {
                        'time': [1000, 1001, 1002, 1003, 1004, 1005],
                        'x_pix': [0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
                        'y_pix': [0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
                        'x_dva': [1 / 3, 1 / 3, 1 / 3, 1 / 3, 1 / 3, 1 / 3],
                        'y_dva': [1 / 3, 1 / 3, 1 / 3, 1 / 3, 1 / 3, 1 / 3],
                    },
                ),
                pixel_columns=['x_pix', 'y_pix'],
                position_columns=['x_dva', 'y_dva'],
            ),
            id='position',
        ),
    ],
)
def test_gaze_smooth_expected_column(
        gaze_init_kwargs, kwargs, expected,
):
    gaze = pm.Gaze(**gaze_init_kwargs)
    gaze.smooth(**kwargs)

    assert_frame_equal(gaze.samples, expected.samples)


@pytest.mark.parametrize(
    ('gaze_init_kwargs', 'kwargs', 'expected_samples'),
    [
        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': [1000, 1001],
                        'x_pix': [0.0, 1.0],
                        'y_pix': [0.0, 1.0],
                        'd': [1, 0],
                    },
                ),
                'pixel_columns': ['x_pix', 'y_pix'],
                'distance_column': 'd',
            },
            {
                'resampling_rate': 2000,
            },
            pl.from_dict(
                {
                    'time': [1000000, 1000500, 1001000],
                    'distance': [1, 0.5, 0],
                    'pixel': [[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]],
                },
                schema={
                    'time': pl.Duration('us'),
                    'distance': pl.Float64,
                    'pixel': pl.List(pl.Float64),
                },
            ),
            id='resample_all_columns_no_trials',
        ),
        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': [1000, 1001, 2000, 2001, 3000, 3001],
                        'x_pix': [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                        'y_pix': [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                        'd': [1, 0, 1, 0, 1, 0],
                        'trial_id': [1, 1, 2, 2, 3, 3],
                    },
                ),
                'pixel_columns': ['x_pix', 'y_pix'],
                'trial_columns': 'trial_id',
                'distance_column': 'd',
            },
            {
                'resampling_rate': 2000,
            },
            pl.from_dict(
                {
                    'time': [
                        1000000, 1000500, 1001000,
                        2000000, 2000500, 2001000,
                        3000000, 3000500, 3001000,
                    ],
                    'distance': [1, 0.5, 0, 1, 0.5, 0, 1, 0.5, 0],
                    'trial_id': [1, 1, 1, 2, 2, 2, 3, 3, 3],
                    'pixel': [
                        [0.0, 0.0], [0.5, 0.5], [1.0, 1.0],
                        [0.0, 0.0], [0.5, 0.5], [1.0, 1.0],
                        [0.0, 0.0], [0.5, 0.5], [1.0, 1.0],
                    ],
                },
                schema={
                    'time': pl.Duration('us'),
                    'distance': pl.Float64,
                    'trial_id': pl.Int64,
                    'pixel': pl.List(pl.Float64),
                },
            ),
            id='resample_all_columns_multiple_trials',
        ),
        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': [1000, 1001, 2000, 2001, 3000, 3001],
                        'x_pix': [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                        'y_pix': [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                        'd': [1, 0, 1, 0, 1, 0],
                        'trial_id': [1, 1, 2, 2, 3, 3],
                    },
                ),
                'pixel_columns': ['x_pix', 'y_pix'],
                'trial_columns': 'trial_id',
                'distance_column': 'd',
            },
            {
                'resampling_rate': 2000,
                'columns': None,
            },
            pl.from_dict(
                {
                    'time': [
                        1000000, 1000500, 1001000,
                        2000000, 2000500, 2001000,
                        3000000, 3000500, 3001000,
                    ],
                    'distance': [1, None, 0, 1, None, 0, 1, None, 0],
                    'trial_id': [1, 1, 1, 2, 2, 2, 3, 3, 3],
                    'pixel': [
                        [0.0, 0.0], None, [1.0, 1.0],
                        [0.0, 0.0], None, [1.0, 1.0],
                        [0.0, 0.0], None, [1.0, 1.0],
                    ],

                },
                schema_overrides={'time': pl.Duration('us')},
            ),
            id='resample_no_columns_multiple_trials',
        ),
        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': [1000, 1001, 2000, 2001, 3000, 3001],
                        'x_pix': [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                        'y_pix': [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                        'd': [1, 0, 1, 0, 1, 0],
                        'trial_id': [1, 1, 2, 2, 3, 3],
                    },
                ),
                'pixel_columns': ['x_pix', 'y_pix'],
                'trial_columns': 'trial_id',
                'distance_column': 'd',
            },
            {
                'resampling_rate': 2000,
                'columns': 'pixel',
            },
            pl.from_dict(
                {
                    'time': [
                        1000000, 1000500, 1001000,
                        2000000, 2000500, 2001000,
                        3000000, 3000500, 3001000,
                    ],
                    'distance': [1, None, 0, 1, None, 0, 1, None, 0],
                    'trial_id': [1, 1, 1, 2, 2, 2, 3, 3, 3],
                    'pixel': [
                        [0.0, 0.0], [0.5, 0.5], [1.0, 1.0],
                        [0.0, 0.0], [0.5, 0.5], [1.0, 1.0],
                        [0.0, 0.0], [0.5, 0.5], [1.0, 1.0],
                    ],
                },
                schema_overrides={'time': pl.Duration('us')},
            ),
            id='resample_single_column_string_multiple_trials',
        ),
        pytest.param(
            {
                'samples': pl.from_dict(
                    {
                        'time': [1000, 1001, 2000, 2001, 3000, 3001],
                        'x_pix': [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                        'y_pix': [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                        'd': [1, 0, 1, 0, 1, 0],
                        'trial_id': [1, 1, 2, 2, 3, 3],
                    },
                ),
                'pixel_columns': ['x_pix', 'y_pix'],
                'trial_columns': 'trial_id',
                'distance_column': 'd',
            },
            {
                'resampling_rate': 2000,
                'columns': ['pixel'],
            },
            pl.from_dict(
                {
                    'time': [
                        1000000, 1000500, 1001000,
                        2000000, 2000500, 2001000,
                        3000000, 3000500, 3001000,
                    ],
                    'distance': [1, None, 0, 1, None, 0, 1, None, 0],
                    'trial_id': [1, 1, 1, 2, 2, 2, 3, 3, 3],
                    'pixel': [
                        [0.0, 0.0], [0.5, 0.5], [1.0, 1.0],
                        [0.0, 0.0], [0.5, 0.5], [1.0, 1.0],
                        [0.0, 0.0], [0.5, 0.5], [1.0, 1.0],
                    ],
                },
                schema_overrides={'time': pl.Duration('us')},
            ),
            id='resample_single_column_list_multiple_trials',
        ),
    ],
)
def test_gaze_resample_expected(
        gaze_init_kwargs, kwargs, expected_samples,
):
    gaze = pm.Gaze(**gaze_init_kwargs)
    gaze.resample(**kwargs)

    assert_frame_equal(gaze.samples, expected_samples)


def test_gaze_resample_replaces_nan_in_list_columns_with_null():
    # Regression: NaN inside multi-component (list) columns such as pixel must be replaced with
    # null during resampling. Filtering the replacement by is_numeric() excluded list columns.
    gaze = pm.Gaze(
        samples=pl.DataFrame(
            {
                'time': [0, 1, 2],
                'x': [1.0, math.nan, 3.0],
                'y': [1.0, math.nan, 3.0],
            },
        ),
        time_column='time',
        pixel_columns=['x', 'y'],
    )

    gaze.resample(resampling_rate=1000, fill_null_strategy='interpolate_linear', columns=['pixel'])

    assert gaze.samples['pixel'].to_list() == [[1.0, 1.0], [None, None], [3.0, 3.0]]


def test_gaze_resample_changes_experiemnt_sampling_rate(experiment):
    gaze = pm.Gaze(
        samples=pl.from_dict(
            {
                'time': [1000, 1001, 1002, 1003],
                'x_pix': [1, 5, 10, None],
                'y_pix': [4, 5, 6, 7],
            },
        ),
        experiment=experiment,
        pixel_columns=['x_pix', 'y_pix'],
    )
    gaze.resample(resampling_rate=500)
    assert gaze.experiment.sampling_rate == 500


@pytest.mark.parametrize(
    ('column_init_kwargs', 'transform_method', 'transform_kwargs', 'column', 'dtype'),
    [
        pytest.param(
            {'pixel_columns': ['x', 'y']}, 'pix2deg', {}, 'pixel', 'List(String)',
            id='pix2deg_string_pixel',
        ),
        pytest.param(
            {'position_columns': ['x', 'y']}, 'pos2vel', {'method': 'smooth'}, 'position',
            'List(String)',
            id='pos2vel_string_position',
        ),
        pytest.param(
            {'pixel_columns': ['x', 'y']}, 'pos2vel',
            {'method': 'smooth', 'position_column': 'pixel'}, 'pixel', 'List(String)',
            id='pos2vel_string_custom_position_column',
        ),
        pytest.param(
            {'position_columns': ['x', 'y']}, 'deg2pix', {}, 'position', 'List(String)',
            id='deg2pix_string_position',
        ),
        pytest.param(
            {'pixel_columns': ['x', 'y']}, 'center_origin',
            {'pixel_column': 'pixel', 'output_column': 'centered'}, 'pixel', 'List(String)',
            id='center_origin_string_pixel',
        ),
        pytest.param(
            {'position_columns': ['x', 'y']}, 'clip',
            {
                'lower_bound': 0, 'upper_bound': 1,
                'input_column': 'position', 'output_column': 'clipped',
            },
            'position', 'List(String)',
            id='clip_string_input_column',
        ),
    ],
)
def test_gaze_transform_string_column_raises_column_dtype_error(
        experiment, column_init_kwargs, transform_method, transform_kwargs, column, dtype,
):
    gaze = pm.Gaze(
        samples=pl.DataFrame(
            {'time': [0, 1, 2, 3, 4], 'x': ['1', '2', '3', '4', '5'], 'y': ['1'] * 5},
        ),
        experiment=experiment,
        **column_init_kwargs,
    )

    with pytest.raises(pm.ColumnDtypeError) as excinfo:
        gaze.transform(transform_method, **transform_kwargs)

    assert excinfo.value.transform == transform_method
    assert excinfo.value.column == column
    assert excinfo.value.actual == dtype
    assert excinfo.value.expected == 'List(Float64)'

    msg = str(excinfo.value)
    assert f"transformation '{transform_method}'" in msg
    assert f"column '{column}'" in msg
    assert f'dtype {dtype}' in msg
    assert 'List(Float64) is expected' in msg
    assert 'Cast the column' in msg
    assert 'column_schema_overrides' in msg
    assert 'schema_overrides' in msg
    assert isinstance(excinfo.value, TypeError)
    assert isinstance(excinfo.value.__cause__, pl.exceptions.PolarsError)


def test_gaze_transform_string_column_raises_column_dtype_error_with_trial_columns(experiment):
    gaze = pm.Gaze(
        samples=pl.DataFrame(
            {
                'time': [0, 1, 2, 3],
                'trial': [1, 1, 2, 2],
                'x': ['1', '2', '3', '4'],
                'y': ['1', '2', '3', '4'],
            },
        ),
        experiment=experiment,
        position_columns=['x', 'y'],
        trial_columns='trial',
    )

    with pytest.raises(pm.ColumnDtypeError, match="transformation 'pos2vel'"):
        gaze.pos2vel()


def test_gaze_transform_numeric_columns_do_not_raise_column_dtype_error(experiment):
    gaze = pm.Gaze(
        samples=pl.DataFrame({'time': [0, 1, 2], 'x': [1.0, 2.0, 3.0], 'y': [1.0, 2.0, 3.0]}),
        experiment=experiment,
        pixel_columns=['x', 'y'],
    )

    gaze.pix2deg()

    assert 'position' in gaze.columns


def test_gaze_transform_unrelated_error_is_passed_on_unchanged(experiment):
    gaze = pm.Gaze(
        samples=pl.DataFrame({'time': [0, 1, 2], 'x': [1.0, 2.0, 3.0], 'y': [1.0, 2.0, 3.0]}),
        experiment=experiment,
        pixel_columns=['x', 'y'],
    )

    def failing_transform(*, column: str = 'pixel') -> pl.Expr:
        return pl.col(column).str.to_uppercase()

    with pytest.raises(pl.exceptions.PolarsError, match='expected `String`') as excinfo:
        gaze.transform(failing_transform)

    assert not isinstance(excinfo.value, pm.ColumnDtypeError)


def test_gaze_transform_error_without_input_column_parameter_is_passed_on_unchanged(experiment):
    gaze = pm.Gaze(
        samples=pl.DataFrame({'time': [0, 1, 2], 'x': ['1', '2', '3'], 'y': ['1', '2', '3']}),
        experiment=experiment,
        pixel_columns=['x', 'y'],
    )

    def failing_transform() -> pl.Expr:
        return pl.col('pixel').list.get(0) + 1

    with pytest.raises(pl.exceptions.PolarsError, match='arithmetic on dtypes') as excinfo:
        gaze.transform(failing_transform)

    assert not isinstance(excinfo.value, pm.ColumnDtypeError)


def test_gaze_transform_error_with_missing_input_column_is_passed_on_unchanged(experiment):
    gaze = pm.Gaze(
        samples=pl.DataFrame({'time': [0, 1, 2], 'x': [1.0, 2.0, 3.0], 'y': [1.0, 2.0, 3.0]}),
        experiment=experiment,
        pixel_columns=['x', 'y'],
    )

    def failing_transform(*, column: str | None = None) -> pl.Expr:
        del column  # only declared so that the transform names an input column
        return pl.col('pixel').str.to_uppercase()

    with pytest.raises(pl.exceptions.PolarsError, match='expected `String`') as excinfo:
        gaze.transform(failing_transform)

    assert not isinstance(excinfo.value, pm.ColumnDtypeError)


@pytest.mark.parametrize(
    ('transform_method', 'column'),
    [('deg2pix', 'position'), ('pix2deg', 'pixel')],
)
def test_gaze_transform_reports_input_when_both_columns_are_strings(
        experiment, transform_method, column,
):
    gaze = pm.Gaze(
        samples=pl.DataFrame(
            {'time': [0], 'pixel': [['1', '2']], 'position': [['3', '4']]},
        ),
        experiment=experiment,
    )

    with pytest.raises(pm.ColumnDtypeError) as excinfo:
        gaze.transform(transform_method)

    assert excinfo.value.column == column
    assert f"transformation '{transform_method}' to column '{column}'" in str(excinfo.value)


def test_gaze_transform_pix2deg_error_does_not_name_string_output_column(experiment):
    gaze = pm.Gaze(
        samples=pl.DataFrame(
            {'time': [0], 'pixel': [[1.0, 2.0]], 'position': [['3', '4']], 'distance': ['60']},
        ),
        experiment=experiment,
    )

    with pytest.raises(pl.exceptions.InvalidOperationError, match='String'):
        gaze.transform('pix2deg', distance='distance')


def failing_cast(*, column: str) -> pl.Expr:
    return pl.lit('invalid').cast(pl.Int64, strict=True).alias(column)


@pytest.mark.parametrize(
    'dtype',
    [
        pytest.param(pl.Float64, id='float'),
        pytest.param(pl.Int32, id='int'),
        pytest.param(pl.Null, id='null'),
        pytest.param(pl.List(pl.Float32), id='list_float'),
        pytest.param(pl.Array(pl.Int64, 2), id='array_int'),
        pytest.param(pl.Struct({'x': pl.Float64, 'y': pl.Int64}), id='struct_numeric'),
    ],
)
def test_gaze_transform_numeric_or_null_dtype_propagates_polars_error(experiment, dtype):
    gaze = pm.Gaze(
        samples=pl.DataFrame(
            {'time': [0], 'pixel': [[1.0, 2.0]], 'extra': pl.Series([None], dtype=dtype)},
        ),
        experiment=experiment,
    )

    with pytest.raises(pl.exceptions.InvalidOperationError, match='conversion from `str`'):
        gaze.transform(failing_cast, column='extra')


@pytest.mark.parametrize(
    ('dtype', 'expected'),
    [
        pytest.param(pl.String, pl.Float64, id='string'),
        pytest.param(pl.Boolean, pl.Float64, id='boolean'),
        pytest.param(pl.List(pl.String), pl.List(pl.Float64), id='list_string'),
        pytest.param(pl.Array(pl.String, 2), pl.Array(pl.Float64, 2), id='array_string'),
        pytest.param(
            pl.Struct({'x': pl.String, 'y': pl.Int64}),
            pl.Struct({'x': pl.Float64, 'y': pl.Int64}),
            id='struct_partly_string',
        ),
        pytest.param(
            pl.List(pl.List(pl.String)), pl.List(pl.List(pl.Float64)), id='nested_list_string',
        ),
    ],
)
def test_gaze_transform_non_numeric_dtype_reports_expected_dtype(experiment, dtype, expected):
    gaze = pm.Gaze(
        samples=pl.DataFrame(
            {'time': [0], 'pixel': [[1.0, 2.0]], 'extra': pl.Series([None], dtype=dtype)},
        ),
        experiment=experiment,
    )

    with pytest.raises(pm.ColumnDtypeError) as excinfo:
        gaze.transform(failing_cast, column='extra')

    assert excinfo.value.expected == str(expected)
    assert f'dtype {dtype}, but {expected} is expected' in str(excinfo.value)
