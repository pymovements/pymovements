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
"""Test Gaze detect method."""
# pylint: disable=too-many-lines
import warnings
from datetime import timedelta

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import pymovements as pm
from pymovements.synthetic import step_function


@pytest.mark.parametrize(
    ('method', 'kwargs', 'gaze', 'expected'),
    [


        pytest.param(
            'idt',
            {
                'dispersion_threshold': 1,
                'minimum_duration': 2,
            },
            pm.gaze.from_numpy(
                position=step_function(length=100, steps=[0], values=[(0, 0)]),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.Events(
                name='fixation', onsets=[0], offsets=[99],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='idt_constant_position_single_fixation',
        ),

        pytest.param(
            'idt',
            {
                'dispersion_threshold': 1,
                'minimum_duration': 2,
                'name': 'custom_fixation',
            },
            pm.gaze.from_numpy(
                position=step_function(length=100, steps=[0], values=[(0, 0)]),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.Events(
                name='custom_fixation', onsets=[0], offsets=[99],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='idt_constant_position_single_fixation_custom_name',
        ),

        pytest.param(
            'idt',
            {
                'dispersion_threshold': 1,
                'minimum_duration': 2,
            },
            pm.gaze.from_numpy(
                time=np.arange(0, 50, 0.5),
                position=step_function(length=100, steps=[0], values=[(0, 0)]),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 2000),
            ),
            pm.Events(
                name='fixation', onsets=[0], offsets=[49.5],
                offsets_inclusive=True, sampling_rate=2000,
            ),
            id='idt_2khz_half_millisecond_timesteps_single_fixation',
        ),

        pytest.param(
            'idt',
            {
                'dispersion_threshold': 1,
                'minimum_duration': 2,
            },
            pm.gaze.from_numpy(
                position=step_function(
                    length=100, steps=[49, 50], values=[(9, 9), (1, 1)], start_value=(0, 0),
                ),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.events.Events(
                name='fixation', onsets=[0, 50], offsets=[48, 99],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='idt_three_steps_two_fixations',
        ),

        pytest.param(
            'idt',
            {
                'dispersion_threshold': 1,
                'minimum_duration': 2,
            },
            pm.gaze.from_numpy(
                position=step_function(
                    length=100, steps=[10, 20, 90],
                    values=[(np.nan, np.nan), (0, 0), (np.nan, np.nan)],
                ),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.events.Events(
                name='fixation', onsets=[0, 20], offsets=[9, 89],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='idt_two_fixations_interrupted_by_nan',
        ),

        pytest.param(
            'idt',
            {
                'dispersion_threshold': 1,
                'minimum_duration': 2,
                'include_nan': True,
            },
            pm.gaze.from_numpy(
                position=step_function(
                    length=100, steps=[10, 20, 90],
                    values=[(np.nan, np.nan), (0, 0), (np.nan, np.nan)],
                ),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.events.Events(
                name='fixation', onsets=[0], offsets=[89],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='idt_one_fixation_including_nan',
        ),

        pytest.param(
            'idt',
            {
                'dispersion_threshold': 1,
                'minimum_duration': 2,
            },
            pm.gaze.from_numpy(
                time=np.arange(1000, 1100, dtype=int),
                position=step_function(length=100, steps=[0], values=[(0, 0)]),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.events.Events(
                name='fixation',
                onsets=[1000],
                offsets=[1099],
                offsets_inclusive=True,
                sampling_rate=1000,
            ),
            id='idt_constant_position_single_fixation_with_timesteps_int',
        ),

        pytest.param(
            'idt',
            {
                'dispersion_threshold': 1,
                'minimum_duration': 2,
            },
            pm.gaze.from_numpy(
                time=np.arange(1000, 1010, 0.1, dtype=float),
                position=step_function(length=100, steps=[0], values=[(0, 0)]),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.events.Events(
                name='fixation',
                onsets=[1000],
                offsets=[1009.9],
                offsets_inclusive=True,
                sampling_rate=1000,
            ),
            id='idt_constant_position_single_fixation_with_timesteps_float',
        ),

        pytest.param(
            'idt',
            {
                'dispersion_threshold': 1,
                'minimum_duration': 2,
            },
            pm.gaze.from_numpy(
                time=np.reshape(np.arange(1000, 1100, dtype=int), (100, 1)),
                position=step_function(length=100, steps=[0], values=[(0, 0)]),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.events.Events(
                name='fixation',
                onsets=[1000],
                offsets=[1099],
                offsets_inclusive=True,
                sampling_rate=1000,
            ),
            id='idt_constant_position_single_fixation_with_timesteps_int_extra_dim',
        ),

        pytest.param(
            'idt',
            {
                'dispersion_threshold': 1,
                'minimum_duration': 2,
            },
            pm.gaze.from_numpy(
                trial=np.array(['A'] * 50 + ['B'] * 50),
                position=step_function(length=100, steps=[0], values=[(0, 0)]),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.Events(
                name='fixation', onsets=[0, 50], offsets=[49, 99], trials=['A', 'B'],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='idt_constant_position_single_fixation_per_trial',
        ),

        pytest.param(
            'idt',
            {
                'dispersion_threshold': 1,
                'minimum_duration': 2,
            },
            pm.gaze.from_pandas(
                samples=pl.DataFrame({
                    'trial': ['A'] * 50 + ['B'] * 50,
                    'screen': ['1'] * 25 + ['2'] * 25 + ['1'] * 25 + ['2'] * 25,
                    'position': [(0, 0)] * 100,
                }).to_pandas(),
                trial_columns=['trial', 'screen'],
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.Events(
                pl.DataFrame({
                    'trial': ['A', 'A', 'B', 'B'],
                    'screen': ['1', '2', '1', '2'],
                    'name': ['fixation', 'fixation', 'fixation', 'fixation'],
                    'onset': [0, 25, 50, 75],
                    'offset': [24, 49, 74, 99],
                }),
                trial_columns=['trial', 'screen'],
                offsets_inclusive=True,
                sampling_rate=1000,
            ),
            id='idt_constant_position_single_fixation_per_trial_multiple_trial_columns',
        ),

        pytest.param(
            'ivt',
            {
                'velocity_threshold': 1,
                'minimum_duration': 10,
            },
            pm.gaze.from_numpy(
                time=np.arange(0, 100, 1),
                velocity=np.ones((2, 100)) * 20,
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.events.Events(onsets=[], offsets=[]),
            id='ivt_constant_velocity_no_fixation',
        ),

        pytest.param(
            'ivt',
            {
                'velocity_threshold': 1,
                'minimum_duration': 1,
            },
            pm.gaze.from_numpy(
                velocity=np.zeros((2, 100)),
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.Events(
                name='fixation', onsets=[0], offsets=[99],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='ivt_constant_position_single_fixation',
        ),

        pytest.param(
            'ivt',
            {
                'velocity_threshold': 1,
                'minimum_duration': 1,
                'name': 'custom_fixation',
            },
            pm.gaze.from_numpy(
                velocity=np.zeros((2, 100)),
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.Events(
                name='custom_fixation', onsets=[0], offsets=[99],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='ivt_constant_position_single_fixation_custom_name',
        ),

        pytest.param(
            'ivt',
            {
                'velocity_threshold': 1,
                'minimum_duration': 1,
            },
            pm.gaze.from_numpy(
                velocity=step_function(
                    length=100, steps=[49, 51], values=[(90, 90), (0, 0)], start_value=(0, 0),
                ),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.events.Events(
                name='fixation', onsets=[0, 51], offsets=[48, 99],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='ivt_three_steps_two_fixations',
        ),

        pytest.param(
            'ivt',
            {
                'velocity_threshold': 1,
                'minimum_duration': 1,
            },
            pm.gaze.from_numpy(
                time=np.arange(0, 50, 0.5),
                velocity=step_function(
                    length=100, steps=[50], values=[(90, 90)], start_value=(0, 0),
                ),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 2000),
            ),
            pm.events.Events(
                name='fixation', onsets=[0], offsets=[24.5],
                offsets_inclusive=True, sampling_rate=2000,
            ),
            id='ivt_2khz_half_millisecond_timesteps_fixation_ends_between_milliseconds',
        ),

        pytest.param(
            'ivt',
            {
                'velocity_threshold': 1,
                'minimum_duration': 1,
            },
            pm.gaze.from_numpy(
                velocity=step_function(
                    length=100, steps=[10, 20, 90],
                    values=[(np.nan, np.nan), (0, 0), (np.nan, np.nan)],
                ),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.events.Events(
                name='fixation', onsets=[0, 20], offsets=[9, 89],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='ivt_two_fixations_interrupted_by_nan',
        ),

        pytest.param(
            'ivt',
            {
                'velocity_threshold': 1,
                'minimum_duration': 1,
                'include_nan': True,
            },
            pm.gaze.from_numpy(
                velocity=step_function(
                    length=100, steps=[10, 20, 90],
                    values=[(np.nan, np.nan), (0, 0), (np.nan, np.nan)],
                ),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.events.Events(
                name='fixation', onsets=[0], offsets=[89],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='ivt_one_fixation_including_nan',
        ),

        pytest.param(
            'ivt',
            {
                'velocity_threshold': 1,
                'minimum_duration': 2,
            },
            pm.gaze.from_numpy(
                time=np.arange(1000, 1100, dtype=int),
                velocity=step_function(length=100, steps=[0], values=[(0, 0)]),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.events.Events(
                name='fixation',
                onsets=[1000],
                offsets=[1099],
                offsets_inclusive=True,
                sampling_rate=1000,
            ),
            id='ivt_constant_position_single_fixation_with_timesteps_int',
        ),

        pytest.param(
            'ivt',
            {
                'velocity_threshold': 1,
                'minimum_duration': 2,
            },
            pm.gaze.from_numpy(
                time=np.arange(1000, 1100, 0.1, dtype=float),
                velocity=step_function(length=1000, steps=[0], values=[(0, 0)]),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.events.Events(
                name='fixation',
                onsets=[1000],
                offsets=[1099.9],
                offsets_inclusive=True,
                sampling_rate=1000,
            ),
            id='ivt_constant_position_single_fixation_with_timesteps_float',
        ),

        pytest.param(
            'ivt',
            {
                'velocity_threshold': 1,
                'minimum_duration': 2,
            },
            pm.gaze.from_numpy(
                time=np.reshape(np.arange(1000, 1100, dtype=int), (100, 1)),
                velocity=step_function(length=100, steps=[0], values=[(0, 0)]),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.events.Events(
                name='fixation',
                onsets=[1000],
                offsets=[1099],
                offsets_inclusive=True,
                sampling_rate=1000,
            ),
            id='ivt_constant_position_single_fixation_with_timesteps_int_extra_dim',
        ),

        pytest.param(
            'ivt',
            {
                'velocity_threshold': 1,
                'minimum_duration': 2,
                'eye': 'auto',
            },
            pm.gaze.from_numpy(
                velocity=step_function(length=100, steps=[0], values=[(0, 0)]),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.events.Events(
                name='fixation',
                onsets=[0],
                offsets=[99],
                offsets_inclusive=True,
                sampling_rate=1000,
            ),
            id='ivt_constant_position_binocular_fixation_two_components_eye_auto',
        ),

        pytest.param(
            'ivt',
            {
                'velocity_threshold': 1,
                'minimum_duration': 2,
                'eye': 'auto',
            },
            pm.gaze.from_numpy(
                velocity=step_function(length=100, steps=[0], values=[(0, 0, 0, 0)]),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.events.Events(
                name='fixation',
                onsets=[0],
                offsets=[99],
                offsets_inclusive=True,
                sampling_rate=1000,
            ),
            id='ivt_constant_position_binocular_fixation_four_components_eye_auto',
        ),

        pytest.param(
            'ivt',
            {
                'velocity_threshold': 1,
                'minimum_duration': 2,
                'eye': 'auto',
            },
            pm.gaze.from_numpy(
                velocity=step_function(length=100, steps=[0], values=[(0, 0, 0, 0, 0, 0)]),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.events.Events(
                name='fixation',
                onsets=[0],
                offsets=[99],
                offsets_inclusive=True,
                sampling_rate=1000,
            ),
            id='ivt_constant_position_binocular_fixation_six_components_eye_auto',
        ),

        pytest.param(
            'ivt',
            {
                'velocity_threshold': 1,
                'minimum_duration': 2,
                'eye': 'left',
            },
            pm.gaze.from_numpy(
                velocity=step_function(
                    length=100, steps=[0, 10], values=[(0, 0, 1, 1, 1, 1), (0, 0, 0, 0, 0, 0)],
                ),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.events.Events(
                name='fixation',
                onsets=[0],
                offsets=[99],
                offsets_inclusive=True,
                sampling_rate=1000,
            ),
            id='ivt_constant_position_monocular_fixation_six_components_eye_left',
        ),

        pytest.param(
            'ivt',
            {
                'velocity_threshold': 1,
                'minimum_duration': 2,
                'eye': 'right',
            },
            pm.gaze.from_numpy(
                velocity=step_function(
                    length=100, steps=[0, 10], values=[(1, 1, 0, 0, 1, 1), (0, 0, 0, 0, 0, 0)],
                ),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.events.Events(
                name='fixation',
                onsets=[0],
                offsets=[99],
                offsets_inclusive=True,
                sampling_rate=1000,
            ),
            id='ivt_constant_position_monocular_fixation_six_components_eye_right',
        ),

        pytest.param(
            'ivt',
            {
                'velocity_threshold': 1,
                'minimum_duration': 2,
                'eye': 'cyclops',
            },
            pm.gaze.from_numpy(
                velocity=step_function(
                    length=100, steps=[0, 10], values=[(1, 1, 1, 1, 0, 0), (0, 0, 0, 0, 0, 0)],
                ),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.events.Events(
                name='fixation',
                onsets=[0],
                offsets=[99],
                offsets_inclusive=True,
                sampling_rate=1000,
            ),
            id='ivt_constant_position_monocular_fixation_six_components_eye_cyclops',
        ),

        pytest.param(
            'ivt',
            {
                'velocity_threshold': 1,
                'minimum_duration': 1,
            },
            pm.gaze.from_numpy(
                trial=np.array(['A'] * 50 + ['B'] * 50),
                velocity=np.zeros((2, 100)),
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.Events(
                name='fixation', onsets=[0, 50], offsets=[49, 99], trials=['A', 'B'],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='ivt_constant_position_single_fixation_per_trial',
        ),

        pytest.param(
            'ihmm',
            {
                'hmm_parameters_dict': {
                    'mu': np.array([1.0, 20.0]),
                    'sigma': np.array([1.0, 1.0]),
                    'init': np.array([0.5, 0.5]),
                    'trans': np.array([[0.95, 0.05], [0.05, 0.95]]),
                },
                'minimum_duration': 1,
            },
            pm.gaze.from_numpy(
                time=np.arange(0, 100, 1),
                velocity=np.ones((2, 100)) * 20,
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.events.Events(onsets=[], offsets=[]),
            id='ihmm_constant_velocity_no_fixation',
        ),

        pytest.param(
            'ihmm',
            {
                'hmm_parameters_dict': {
                    'mu': np.array([1.0, 20.0]),
                    'sigma': np.array([1.0, 1.0]),
                    'init': np.array([0.5, 0.5]),
                    'trans': np.array([[0.95, 0.05], [0.05, 0.95]]),
                },
                'minimum_duration': 1,
            },
            pm.gaze.from_numpy(
                velocity=np.zeros((2, 100)),
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.Events(
                name='fixation', onsets=[0], offsets=[99],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='ihmm_constant_position_single_fixation',
        ),

        pytest.param(
            'ihmm',
            {
                'hmm_parameters_dict': {
                    'mu': np.array([1.0, 20.0]),
                    'sigma': np.array([1.0, 1.0]),
                    'init': np.array([0.5, 0.5]),
                    'trans': np.array([[0.95, 0.05], [0.05, 0.95]]),
                },
                'minimum_duration': 1,
                'name': 'custom_fixation',
            },
            pm.gaze.from_numpy(
                velocity=np.zeros((2, 100)),
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.Events(
                name='custom_fixation', onsets=[0], offsets=[99],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='ihmm_constant_position_single_fixation_custom_name',
        ),

        pytest.param(
            'ihmm',
            {
                'hmm_parameters_dict': {
                    'mu': np.array([1.0, 20.0]),
                    'sigma': np.array([1.0, 1.0]),
                    'init': np.array([0.5, 0.5]),
                    'trans': np.array([[0.95, 0.05], [0.05, 0.95]]),
                },
                'minimum_duration': 1,
            },
            pm.gaze.from_numpy(
                velocity=step_function(
                    length=100, steps=[49, 51], values=[(90, 90), (0, 0)], start_value=(0, 0),
                ),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.events.Events(
                name='fixation', onsets=[0, 51], offsets=[48, 99],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='ihmm_three_steps_two_fixations',
        ),

        pytest.param(
            'ihmm',
            {
                'hmm_parameters_dict': {
                    'mu': np.array([1.0, 20.0]),
                    'sigma': np.array([1.0, 1.0]),
                    'init': np.array([0.5, 0.5]),
                    'trans': np.array([[0.95, 0.05], [0.05, 0.95]]),
                },
                'minimum_duration': 1,
            },
            pm.gaze.from_numpy(
                velocity=step_function(
                    length=100, steps=[10, 20, 90],
                    values=[(np.nan, np.nan), (0, 0), (np.nan, np.nan)],
                ),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            # unlike idt/ivt, ihmm does not split on interior NaNs: the short gap
            # is bridged by the fixation state's high self-transition probability.
            pm.events.Events(
                name='fixation', onsets=[0], offsets=[89],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='ihmm_interior_nan_does_not_split_fixation',
        ),

        pytest.param(
            'ihmm',
            {
                'hmm_parameters_dict': {
                    'mu': np.array([1.0, 20.0]),
                    'sigma': np.array([1.0, 1.0]),
                    'init': np.array([0.5, 0.5]),
                    'trans': np.array([[0.95, 0.05], [0.05, 0.95]]),
                },
                'minimum_duration': 2,
            },
            pm.gaze.from_numpy(
                time=np.arange(1000, 1100, dtype=int),
                velocity=step_function(length=100, steps=[0], values=[(0, 0)]),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.events.Events(
                name='fixation',
                onsets=[1000],
                offsets=[1099],
                offsets_inclusive=True,
                sampling_rate=1000,
            ),
            id='ihmm_constant_position_single_fixation_with_timesteps_int',
        ),

        pytest.param(
            'ihmm',
            {
                'hmm_parameters_dict': {
                    'mu': np.array([1.0, 20.0]),
                    'sigma': np.array([1.0, 1.0]),
                    'init': np.array([0.5, 0.5]),
                    'trans': np.array([[0.95, 0.05], [0.05, 0.95]]),
                },
                'minimum_duration': 1,
            },
            pm.gaze.from_numpy(
                trial=np.array(['A'] * 50 + ['B'] * 50),
                velocity=np.zeros((2, 100)),
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.Events(
                name='fixation', onsets=[0, 50], offsets=[49, 99], trials=['A', 'B'],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='ihmm_constant_position_single_fixation_per_trial',
        ),

        pytest.param(
            'microsaccades',
            {
                'threshold': 1e-5,
            },
            pm.gaze.from_numpy(
                velocity=step_function(length=100, steps=[40, 50], values=[(9, 9), (0, 0)]),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.Events(
                name='saccade',
                onsets=[40],
                offsets=[49],
                offsets_inclusive=True,
                sampling_rate=1000,
            ),
            id='microsaccades_two_steps_one_saccade',
        ),

        pytest.param(
            'microsaccades',
            {
                'threshold': 1e-5,
                'name': 'custom_saccade',
            },
            pm.gaze.from_numpy(
                velocity=step_function(length=100, steps=[40, 50], values=[(9, 9), (0, 0)]),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.Events(
                name='custom_saccade',
                onsets=[40],
                offsets=[49],
                offsets_inclusive=True,
                sampling_rate=1000,
            ),
            id='microsaccades_two_steps_one_saccade_custom_name',
        ),

        pytest.param(
            'microsaccades',
            {
                'threshold': 1e-5,
            },
            pm.gaze.from_numpy(
                velocity=step_function(
                    length=100,
                    steps=[20, 30, 70, 80],
                    values=[(9, 9), (0, 0), (9, 9), (0, 0)],
                    start_value=(0, 0),
                ),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.Events(
                name='saccade',
                onsets=[20, 70],
                offsets=[29, 79],
                offsets_inclusive=True,
                sampling_rate=1000,
            ),
            id='microsaccades_four_steps_two_saccades',
        ),

        pytest.param(
            'microsaccades',
            {
                'threshold': 1,
                'include_nan': True,
            },
            pm.gaze.from_numpy(
                velocity=step_function(
                    length=100,
                    steps=[20, 25, 28, 30, 70, 80],
                    values=[(9, 9), (np.nan, np.nan), (9, 9), (0, 0), (9, 9), (0, 0)],
                    start_value=(0, 0),
                ),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.Events(
                name='saccade',
                onsets=[20, 70],
                offsets=[29, 79],
                offsets_inclusive=True,
                sampling_rate=1000,
            ),
            id='microsaccades_four_steps_two_saccades_nan_delete_ending_leading_nan',
        ),

        pytest.param(
            'microsaccades',
            {
                'threshold': 1,
                'minimum_duration': 1,
            },
            pm.gaze.from_numpy(
                velocity=step_function(
                    length=100,
                    steps=[20, 25, 28, 30, 70, 80],
                    values=[(9, 9), (np.nan, np.nan), (9, 9), (0, 0), (9, 9), (0, 0)],
                    start_value=(0, 0),
                ),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.Events(
                name='saccade',
                onsets=[20, 28, 70],
                offsets=[24, 29, 79],
                offsets_inclusive=True,
                sampling_rate=1000,
            ),
            id='microsaccades_three_saccades_nan_delete_ending_leading_nan',
        ),

        pytest.param(
            'microsaccades',
            {
                'threshold': 1e-5,
                'minimum_duration': 1,
            },
            pm.gaze.from_numpy(
                time=np.arange(1000, 1100, dtype=int),
                velocity=step_function(
                    length=100,
                    steps=[40, 50],
                    values=[(9, 9), (0, 0)],
                    start_value=(0, 0),
                ),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.Events(
                name='saccade',
                onsets=[1040],
                offsets=[1049],
                offsets_inclusive=True,
                sampling_rate=1000,
            ),
            id='microsaccades_two_steps_one_saccade_timesteps',
        ),



        pytest.param(
            'microsaccades',
            {
                'threshold': 1e-5,
            },
            pm.gaze.from_numpy(
                trial=np.array(['A'] * 50 + ['B'] * 50),
                velocity=step_function(length=100, steps=[40, 60], values=[(9, 9), (0, 0)]),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.Events(
                name='saccade', onsets=[40, 50], offsets=[49, 59], trials=['A', 'B'],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='microsaccades_two_steps_one_saccade_per_trial',
        ),

        # fill: the gaze's own events declare the inclusive convention and the filled rows
        # count the nominal interval. fill reads an existing offset as exclusive.
        pytest.param(
            'fill',
            {'sampling_rate': 1000},
            pm.gaze.from_numpy(
                time=np.arange(0, 100),
                position=np.zeros((2, 100)),
                events=pm.Events(
                    name='fixation', onsets=[0], offsets=[100],
                    offsets_inclusive=True, sampling_rate=1000,
                ),
            ),
            pm.Events(
                name='fixation', onsets=[0], offsets=[100],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='fill_fixation_from_start_to_end_no_fill',
        ),

        pytest.param(
            'fill',
            {'sampling_rate': 1000},
            pm.gaze.from_numpy(
                time=np.arange(0, 100),
                position=np.zeros((2, 100)),
                events=pm.Events(
                    name='fixation', onsets=[10], offsets=[100],
                    offsets_inclusive=True, sampling_rate=1000,
                ),
            ),
            pm.Events(
                name=['fixation', 'unclassified'],
                onsets=[10, 0],
                offsets=[100, 9],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='fill_fixation_10_ms_after_start_to_end_single_fill',
        ),

        pytest.param(
            'fill',
            {'sampling_rate': 1000},
            pm.gaze.from_numpy(
                time=np.arange(0, 100),
                position=np.zeros((2, 100)),
                events=pm.Events(
                    name='fixation', onsets=[0], offsets=[90],
                    offsets_inclusive=True, sampling_rate=1000,
                ),
            ),
            pm.Events(
                name=['fixation', 'unclassified'],
                onsets=[0, 90],
                offsets=[90, 99],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='fill_fixation_from_start_to_10_ms_before_end_single_fill',
        ),

        pytest.param(
            'fill',
            {'sampling_rate': 1000},
            pm.gaze.from_numpy(
                time=np.arange(0, 100),
                position=np.zeros((2, 100)),
                events=pm.Events(
                    name='fixation', onsets=[0, 50], offsets=[40, 100],
                    offsets_inclusive=True, sampling_rate=1000,
                ),
            ),
            pm.Events(
                name=['fixation', 'fixation', 'unclassified'],
                onsets=[0, 50, 40],
                offsets=[40, 100, 49],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='fill_fixation_10_ms_break_at_40ms_single_fill',
        ),

        pytest.param(
            'fill',
            {'sampling_rate': 1000},
            pm.gaze.from_numpy(
                time=np.arange(0, 100),
                position=np.zeros((2, 100)),
                events=pm.Events(
                    name=['fixation', 'saccade'], onsets=[0, 50], offsets=[40, 100],
                    offsets_inclusive=True, sampling_rate=1000,
                ),
            ),
            pm.Events(
                name=['fixation', 'saccade', 'unclassified'],
                onsets=[0, 50, 40],
                offsets=[40, 100, 49],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='fill_fixation_10_ms_break_then_saccade_until_end_single_fill',
        ),

        pytest.param(
            'fill',
            {'sampling_rate': 1000},
            pm.gaze.from_numpy(
                trial=np.array([1] * 50 + [2] * 50),
                time=np.arange(0, 100),
                position=np.zeros((2, 100)),
                events=pm.Events(
                    name='fixation', onsets=[0, 90], offsets=[10, 100], trials=[1, 2],
                    offsets_inclusive=True, sampling_rate=1000,
                ),
            ),
            pm.Events(
                name=['fixation', 'unclassified', 'unclassified', 'fixation'],
                onsets=[0, 10, 50, 90],
                offsets=[10, 49, 89, 100],
                trials=[1, 1, 2, 2],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='fill_10ms_fixation_at_start_and_end_one_fill_per_trial',
        ),

        pytest.param(
            'fill',
            {'sampling_rate': 1000},
            pm.gaze.from_numpy(
                trial=np.array([1] * 50 + [2] * 50),
                time=np.concatenate((np.arange(0, 50), np.arange(0, 50))),
                position=np.zeros((2, 100)),
                events=pm.Events(
                    name='fixation', onsets=[0, 40], offsets=[10, 50], trials=[1, 2],
                    offsets_inclusive=True, sampling_rate=1000,
                ),
            ),
            pm.Events(
                pl.DataFrame(
                    data={
                        'trial': [1, 1, 2, 2],
                        'name': ['fixation', 'unclassified', 'unclassified', 'fixation'],
                        'onset': [0, 10, 0, 40],
                        'duration': [11, 40, 40, 11],
                        'offset': [10, 49, 39, 50],
                    },
                ),
                trial_columns='trial',
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='fill_10ms_fixation_at_start_and_end_one_fill_per_trial_restarting_timesteps',
        ),


        pytest.param(
            'fill',
            {'sampling_rate': 1000},
            pm.gaze.from_numpy(
                time=np.arange(100, 200),
                position=np.zeros((2, 100)),
                events=pm.Events(
                    name=['fixation', 'saccade'], onsets=[0, 50], offsets=[40, 100],
                    offsets_inclusive=True, sampling_rate=1000,
                ),
            ),
            pm.Events(
                name=['fixation', 'saccade', 'unclassified'],
                onsets=[0, 50, 100],
                offsets=[40, 100, 199],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='fill_fixation_events_before_timesteps',
        ),

        pytest.param(
            'fill',
            {'sampling_rate': 1000},
            pm.gaze.from_numpy(
                time=np.arange(0, 200),
                position=np.zeros((2, 100)),
                events=pm.Events(
                    name=['fixation', 'saccade'], onsets=[210, 250], offsets=[240, 300],
                    offsets_inclusive=True, sampling_rate=1000,
                ),
            ),
            pm.Events(
                name=['fixation', 'saccade', 'unclassified'],
                onsets=[210, 250, 0],
                offsets=[240, 300, 199],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='fill_fixation_events_after_timesteps',
        ),

        pytest.param(
            'fill',
            {'sampling_rate': 1000},
            pm.gaze.from_numpy(
                time=np.arange(100, 200),
                position=np.zeros((2, 100)),
                events=pm.Events(
                    name=['fixation', 'fixation'], onsets=[0, 120], offsets=[110, 220],
                    offsets_inclusive=True, sampling_rate=1000,
                ),
            ),
            pm.Events(
                name=['fixation', 'fixation', 'unclassified'],
                onsets=[0, 120, 110],
                offsets=[110, 220, 119],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='fill_fixation_events_exceed_time_boundaries',
        ),

        # out_of_screen: auto-fill pixels and screen boundaries from experiment
        pytest.param(
            'out_of_screen',
            {},
            pm.gaze.from_numpy(
                pixel=np.array([[960, 540], [960, 540], [-1, 540]]),
                orient='row',
                experiment=pm.Experiment(1920, 1080, 38, 30, 60, 'center', 1000),
            ),
            pm.Events(
                name='out_of_screen', onsets=[2], offsets=[2],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='out_of_screen_auto_fill_screen_boundaries',
        ),

        pytest.param(
            'out_of_screen',
            {},
            pm.gaze.from_numpy(
                pixel=np.array([[960, 540], [960, 540], [960, 540]]),
                orient='row',
                experiment=pm.Experiment(1920, 1080, 38, 30, 60, 'center', 1000),
            ),
            pm.Events(onsets=[], offsets=[]),
            id='out_of_screen_all_within_screen_no_events',
        ),

        pytest.param(
            'out_of_screen',
            {},
            pm.gaze.from_numpy(
                time=np.array([1000, 1001, 1002], dtype=int),
                pixel=np.array([[-1, 540], [960, 540], [960, 1081]]),
                orient='row',
                experiment=pm.Experiment(1920, 1080, 38, 30, 60, 'center', 1000),
            ),
            pm.Events(
                name='out_of_screen', onsets=[1000, 1002], offsets=[1000, 1002],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='out_of_screen_with_timesteps',
        ),

        pytest.param(
            'out_of_screen',
            {
                'x_min': 100,
                'x_max': 1000,
                'y_min': 100,
                'y_max': 500,
            },
            pm.gaze.from_numpy(
                pixel=np.array([[50, 300], [500, 300], [500, 300]]),
                orient='row',
                experiment=pm.Experiment(1920, 1080, 38, 30, 60, 'center', 1000),
            ),
            pm.Events(
                name='out_of_screen', onsets=[0], offsets=[0],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='out_of_screen_explicit_boundaries_override_auto_fill',
        ),

        pytest.param(
            'blink',
            {
                'sampling_rate': 1000,
                'minimum_gap': 0,
                'minimum_duration': 1,
                'maximum_duration': None,
            },
            pm.gaze.Gaze(
                pl.DataFrame({
                    'time': np.arange(200, dtype=np.int64),
                    'x': np.zeros(200),
                    'y': np.zeros(200),
                    'pupil': np.concatenate([
                        np.full(10, 500.0),
                        np.full(80, np.nan),
                        np.full(110, 500.0),
                    ]),
                }),
                time_column='time',
                position_columns=['x', 'y'],
            ),
            pm.Events(
                name='blink', onsets=[10], offsets=[89],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='blink_scalar_pupil_auto_fill',
        ),

        pytest.param(
            'blink',
            {
                'sampling_rate': 1000,
                'minimum_gap': 0,
                'minimum_duration': 1,
                'maximum_duration': None,
            },
            pm.gaze.Gaze(
                pl.DataFrame({
                    'time': np.arange(200, dtype=np.int64),
                    'x': np.zeros(200),
                    'y': np.zeros(200),
                    'pupil': [
                        [left, right] for left, right in zip(
                            np.concatenate([
                                np.full(10, 500.0),
                                np.full(80, np.nan),
                                np.full(110, 500.0),
                            ]),
                            np.full(200, 500.0),
                        )
                    ],
                }),
                time_column='time',
                position_columns=['x', 'y'],
            ),
            pm.Events(
                name='blink', onsets=[10], offsets=[89],
                offsets_inclusive=True, sampling_rate=1000,
            ),
            id='blink_list_pupil_binocular_auto_fill',
        ),


    ],
)
@pytest.mark.filterwarnings('ignore:.*No events were detected.*:UserWarning')
def test_gaze_detect(method, kwargs, gaze, expected):
    gaze.detect(method, **kwargs)
    assert_frame_equal(gaze.events.frame, expected.frame, check_row_order=False)


@pytest.mark.parametrize(
    ('method', 'kwargs', 'gaze', 'expected'),
    [
        pytest.param(
            'idt',
            {
                'dispersion_threshold': 1,
                'minimum_duration': 10,
            },
            pm.gaze.from_numpy(
                time=np.arange(0, 100, 1),
                position=np.stack([np.arange(0, 200, 2), np.arange(0, 200, 2)], axis=0),
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 10),
            ),
            pm.events.Events(onsets=[], offsets=[]),
            id='idt_constant_velocity_no_fixation',
        ),

        pytest.param(
            'microsaccades',
            {
                'threshold': 10,
            },
            pm.gaze.from_numpy(
                time=np.reshape(np.arange(1000, 1100, dtype=int), (100, 1)),
                velocity=step_function(length=100, steps=[40, 50], values=[(9, 9), (0, 0)]),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.Events(onsets=[], offsets=[]),
            id='microsaccades_two_steps_one_saccade_high_threshold_no_events',
        ),

        pytest.param(
            'microsaccades',
            {
                'threshold': 'std',
            },
            pm.gaze.from_numpy(
                time=np.arange(1000, 1100, dtype=int),
                velocity=step_function(
                    length=100,
                    steps=[40, 50],
                    values=[(9, 9), (0, 0)],
                    start_value=(0, 0),
                ),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
            ),
            pm.Events(onsets=[], offsets=[]),
            id='microsaccades_two_steps_one_saccade_timesteps',
        ),
    ],
)
def test_gaze_detect_with_warning(method, kwargs, gaze, expected):
    with pytest.warns(UserWarning, match='No events were detected'):
        gaze.detect(method, **kwargs)
    assert_frame_equal(gaze.events.frame, expected.frame, check_row_order=False)


def test_gaze_detect_custom_method_no_arguments():
    def custom_method():
        return pm.Events()

    gaze = pm.gaze.from_numpy()

    expected = pm.Events()

    with pytest.warns(UserWarning, match='No events were detected'):
        gaze.detect(custom_method)
    assert_frame_equal(gaze.events.frame, expected.frame)


@pytest.mark.parametrize(
    ('method', 'kwargs', 'gaze', 'exception', 'exception_msg'),
    [
        pytest.param(
            'ivt',
            {
                'velocity_threshold': 1,
                'minimum_duration': 2,
                'eye': 'auto',
            },
            pm.gaze.Gaze(None, pm.Experiment(1024, 768, 38, 30, 60, 'center', 10)),
            pl.exceptions.ColumnNotFoundError,
            "Column 'velocity' not found. Available columns are: ['time']."
            ' No position or pixel column is available to compute velocity from.'
            ' Specify velocity_columns, position_columns, or pixel_columns'
            ' when creating the Gaze.',
            id='ivt_no_velocity_raises_column_not_found_error',
        ),

        pytest.param(
            'ivt',
            {
                'velocity_threshold': 1,
                'minimum_duration': 2,
                'eye': 'auto',
            },
            pm.gaze.from_numpy(
                pixel=step_function(length=100, steps=[0], values=[(0, 0)]),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 10),
            ),
            pl.exceptions.ColumnNotFoundError,
            "Column 'velocity' not found. Available columns are: ['time', 'pixel']."
            ' Use pix2deg() and then pos2vel() to compute velocity'
            ' from pixel coordinates.',
            id='ivt_no_velocity_with_pixel_raises_column_not_found_error',
        ),

        pytest.param(
            'ivt',
            {
                'velocity_threshold': 1,
                'minimum_duration': 2,
                'eye': 'auto',
            },
            pm.gaze.from_numpy(
                position=step_function(length=100, steps=[0], values=[(0, 0)]),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 10),
            ),
            pl.exceptions.ColumnNotFoundError,
            "Column 'velocity' not found. Available columns are: ['time', 'position']."
            ' Use pos2vel() to compute velocity from the position column.',
            id='ivt_no_velocity_with_position_raises_column_not_found_error',
        ),

        pytest.param(
            'ivt',
            {
                'velocity_threshold': 1,
                'minimum_duration': 2,
                'eye': 'left',
            },
            pm.gaze.from_numpy(
                velocity=step_function(length=100, steps=[0], values=[(0, 0)]),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 10),
            ),
            AttributeError,
            'left eye is only supported for data with at least 4 components',
            id='ivt_left_eye_two_components_raises_attribute_error',
        ),

        pytest.param(
            'ivt',
            {
                'velocity_threshold': 1,
                'minimum_duration': 2,
                'eye': 'right',
            },
            pm.gaze.from_numpy(
                velocity=step_function(length=100, steps=[0], values=[(0, 0)]),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 10),
            ),
            AttributeError,
            'right eye is only supported for data with at least 4 components',
            id='ivt_right_eye_two_components_raises_attribute_error',
        ),

        pytest.param(
            'ivt',
            {
                'velocity_threshold': 1,
                'minimum_duration': 2,
                'eye': 'cyclops',
            },
            pm.gaze.from_numpy(
                velocity=step_function(length=100, steps=[0], values=[(0, 0, 0, 0)]),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 10),
            ),
            AttributeError,
            'cyclops eye is only supported for data with at least 6 components',
            id='ivt_cyclops_eye_four_components_raises_attribute_error',
        ),

        pytest.param(
            'ivt',
            {
                'velocity_threshold': 1,
                'minimum_duration': 2,
                'eye': 'foobar',
            },
            pm.gaze.from_numpy(
                velocity=step_function(length=100, steps=[0], values=[(0, 0, 0, 0)]),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 10),
            ),
            ValueError,
            "unknown eye 'foobar'. Supported values are: ['auto', 'left', 'right', 'cyclops']",
            id='ivt_cyclops_eye_four_components_raises_attribute_error',
        ),

        pytest.param(
            'out_of_screen',
            {},
            pm.gaze.Gaze(None, pm.Experiment(1920, 1080, 38, 30, 60, 'center', 1000)),
            pl.exceptions.ColumnNotFoundError,
            "Column 'pixel' not found. Available columns are: ['time']",
            id='out_of_screen_no_pixel_raises_column_not_found_error',
        ),

        pytest.param(
            'blink',
            {},
            pm.gaze.Gaze(None, pm.Experiment(1920, 1080, 38, 30, 60, 'center', 1000)),
            pl.exceptions.ColumnNotFoundError,
            "Column 'pupil' not found. Available columns are: ['time']",
            id='blink_no_pupil_raises_column_not_found_error',
        ),

        pytest.param(
            'idt',
            {
                'dispersion_threshold': 1,
                'minimum_duration': 2,
            },
            pm.gaze.Gaze(None, pm.Experiment(1024, 768, 38, 30, 60, 'center', 10)),
            pl.exceptions.ColumnNotFoundError,
            "Column 'position' not found. Available columns are: ['time']."
            ' No pixel column is available to compute position from.'
            ' Specify position_columns or pixel_columns when creating the Gaze.',
            id='idt_no_position_raises_column_not_found_error',
        ),

        pytest.param(
            'idt',
            {
                'dispersion_threshold': 1,
                'minimum_duration': 2,
            },
            pm.gaze.from_numpy(
                pixel=step_function(length=100, steps=[0], values=[(0, 0)]),
                orient='row',
                experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 10),
            ),
            pl.exceptions.ColumnNotFoundError,
            "Column 'position' not found. Available columns are: ['time', 'pixel']."
            ' Use pix2deg() to compute position from pixel coordinates.',
            id='idt_no_position_with_pixel_raises_column_not_found_error',
        ),

    ],
)
def test_gaze_detect_raises_exception(method, kwargs, gaze, exception, exception_msg):
    with pytest.raises(exception) as exc_info:
        gaze.detect(method, **kwargs)

    msg, = exc_info.value.args
    assert msg == exception_msg


@pytest.mark.parametrize(
    ('column', 'available_columns', 'expected_hint'),
    [
        pytest.param(
            'position',
            ['time', 'pixel'],
            ' Use pix2deg() to compute position from pixel coordinates.',
            id='position_with_pixel',
        ),
        pytest.param(
            'position',
            ['time'],
            ' No pixel column is available to compute position from.'
            ' Specify position_columns or pixel_columns when creating the Gaze.',
            id='position_without_pixel',
        ),
        pytest.param(
            'velocity',
            ['time', 'position'],
            ' Use pos2vel() to compute velocity from the position column.',
            id='velocity_with_position',
        ),
        pytest.param(
            'velocity',
            ['time', 'pixel', 'position'],
            ' Use pos2vel() to compute velocity from the position column.',
            id='velocity_with_pixel_and_position',
        ),
        pytest.param(
            'velocity',
            ['time', 'pixel'],
            ' Use pix2deg() and then pos2vel() to compute velocity from pixel coordinates.',
            id='velocity_with_pixel',
        ),
        pytest.param(
            'velocity',
            ['time'],
            ' No position or pixel column is available to compute velocity from.'
            ' Specify velocity_columns, position_columns, or pixel_columns'
            ' when creating the Gaze.',
            id='velocity_without_position_or_pixel',
        ),
        pytest.param(
            'pixel',
            ['time'],
            '',
            id='other_column',
        ),
    ],
)
def test_missing_detection_column_hint(column, available_columns, expected_hint):
    assert (
        pm.gaze.Gaze._missing_detection_column_hint(column, available_columns)
        == expected_hint
    )


def test_gaze_detect_missing_trial_column_events_raises_exception():
    gaze = pm.gaze.from_numpy(
        trial=np.ones(100),
        velocity=step_function(length=100, steps=[0], values=[(0, 0, 0, 0)]),
        orient='row',
        experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 10),
    )
    assert gaze.trial_columns

    # manipulaute event dataframe to not have trial columns
    gaze.events.frame = gaze.events.frame.drop(gaze.trial_columns)
    assert gaze.trial_columns[0] not in gaze.events.frame.columns

    with pytest.raises(pl.exceptions.ColumnNotFoundError) as exc_info:
        gaze.detect('fill')

    msg, = exc_info.value.args
    assert msg == (
        "trial columns ['trial'] missing from events, "
        "available columns: ['onset', 'duration', 'name']"
    )


def detect_one_fixation_with_events(events, **_kwargs):
    del events
    return pm.Events(name='fixation', onsets=[0], offsets=[1])


def detect_one_fixation_without_events(**_kwargs):
    """Return one event."""
    return pm.Events(name='fixation', onsets=[0], offsets=[1])


@pytest.mark.parametrize(
    ('samples_dtype', 'events_dtype', 'method'),
    [
        pytest.param(
            pl.String, pl.Int64, detect_one_fixation_with_events, id='string_samples_int_events',
        ),
        pytest.param(
            pl.Int64, pl.String, detect_one_fixation_with_events, id='int_samples_string_events',
        ),
        pytest.param(
            pl.Float64, pl.Int64, detect_one_fixation_with_events, id='float_samples_int_events',
        ),
        pytest.param(
            pl.Int64, pl.Null, detect_one_fixation_with_events, id='int_samples_null_events',
        ),
        pytest.param(
            pl.String, pl.Int64, detect_one_fixation_without_events, id='detector_without_events',
        ),
    ],
)
def test_gaze_detect_incompatible_trial_column_dtypes_raises_exception(
        samples_dtype, events_dtype, method,
):
    samples = pl.DataFrame(
        {'trial': [1] * 50 + [2] * 50, 'position': [[0.0, 0.0]] * 100},
    ).with_columns(pl.col('trial').cast(samples_dtype))
    events = pl.DataFrame(
        {'trial': [1, 2], 'name': ['fixation'] * 2, 'onset': [0, 50], 'offset': [49, 99]},
    ).with_columns(pl.col('trial').cast(events_dtype, strict=False))
    gaze = pm.Gaze(samples, trial_columns=['trial'])
    gaze.events = pm.Events(events)

    with pytest.raises(pl.exceptions.SchemaError) as exc_info:
        gaze.detect(method)

    msg, = exc_info.value.args
    assert msg == (
        f"trial column 'trial' has dtype {samples_dtype} in samples but {events_dtype} "
        'in events, which are not compatible'
    )


@pytest.mark.parametrize(
    ('samples_trials', 'events_trials', 'events_dtype'),
    [
        pytest.param([1, 300], [1, 2], pl.UInt8, id='int64_samples_uint8_events_overflow'),
        pytest.param([-1, 1], [1, 2], pl.UInt32, id='int64_samples_uint32_events_negative'),
        pytest.param(
            ['a', 'c'], ['a', 'b'], pl.Enum(['a', 'b']), id='string_samples_enum_events_unknown',
        ),
    ],
)
def test_gaze_detect_trial_values_not_fitting_events_dtype_raises_exception(
        samples_trials, events_trials, events_dtype,
):
    samples = pl.DataFrame({
        'trial': [samples_trials[0]] * 50 + [samples_trials[1]] * 50,
        'position': [[0.0, 0.0]] * 100,
    })
    events = pl.DataFrame(
        {'trial': events_trials, 'name': ['fixation'] * 2, 'onset': [0, 50], 'offset': [49, 99]},
    ).with_columns(pl.col('trial').cast(events_dtype))
    gaze = pm.Gaze(samples, trial_columns=['trial'])
    gaze.events = pm.Events(events)

    with pytest.raises(pl.exceptions.SchemaError) as exc_info:
        gaze.detect(detect_one_fixation_with_events)

    msg, = exc_info.value.args
    assert msg == (
        f"trial column 'trial' has values in samples that do not fit its dtype {events_dtype} "
        'in events'
    )


@pytest.mark.parametrize(
    ('method', 'column'),
    [
        ('ivt', 'velocity'),
        ('idt', 'position'),
        ('out_of_screen', 'pixel'),
    ],
)
def test_gaze_detect_missing_missing_eye_components_raises_exception(method, column):
    gaze = pm.gaze.from_numpy(
        trial=np.ones(100),
        pixel=step_function(length=100, steps=[0], values=[(0, 0, 0, 0)]),
        position=step_function(length=100, steps=[0], values=[(0, 0, 0, 0)]),
        velocity=step_function(length=100, steps=[0], values=[(0, 0, 0, 0)]),
        orient='row',
        experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 10),
    )
    assert gaze.n_components is not None

    # Manipulate n_components attribute.
    gaze.n_components = None
    assert gaze.n_components is None

    with pytest.raises(ValueError) as exc_info:
        gaze.detect(method)

    msg, = exc_info.value.args
    assert msg == f'eye_components must not be None if passing {column} to event detection'


def dummy_detect_no_events(**_kwargs):
    """Return no events."""
    return pm.Events()


def test_detect_no_events_warning():
    """Test that a warning is emitted when no events are detected."""
    gaze = pm.gaze.from_numpy(
        time=np.arange(100),
        position=np.zeros((2, 100)),
        experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
    )

    with pytest.warns(UserWarning, match='dummy_detect_no_events: No events were detected.'):
        gaze.detect(dummy_detect_no_events)


def test_detect_no_events_warning_trial_columns():
    """Test that a warning is emitted when no events are detected with trial columns."""
    gaze = pm.gaze.from_numpy(
        time=np.arange(100),
        position=np.zeros((2, 100)),
        trial=np.array(['A'] * 50 + ['B'] * 50),
        experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
    )

    with pytest.warns(UserWarning, match='dummy_detect_no_events: No events were detected.'):
        gaze.detect(dummy_detect_no_events)


def test_detect_with_events_no_warning():
    """Test that no warning is emitted when events are detected."""
    gaze = pm.gaze.from_numpy(
        time=np.arange(100),
        position=np.zeros((2, 100)),
        experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
    )

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        gaze.detect(detect_one_fixation_without_events)

    # Check that no UserWarning about "No events" was issued
    assert not any(
        isinstance(w.message, UserWarning) and 'No events were detected' in str(w.message)
        for w in record
    )


def test_detect_with_events_trial_columns_warns_on_any_empty_trial():
    """Test that a warning is emitted when any trial has no events detected."""
    gaze = pm.gaze.from_numpy(
        time=np.arange(100),
        position=np.zeros((2, 100)),
        trial=np.array(['A'] * 50 + ['B'] * 50),
        experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
    )

    # Custom detect that only returns events for the first trial it is called for.
    call_count = [0]

    def detect_only_once(**_kwargs):
        call_count[0] += 1
        if call_count[0] == 1:
            return pm.Events(name='fixation', onsets=[0], offsets=[1])
        return pm.Events()

    # Now we expect a warning because the second trial has no events
    with pytest.warns(UserWarning, match='detect_only_once: No events were detected.'):
        gaze.detect(detect_only_once)


def test_detect_clear():
    """Test that clear=True clears existing events before detection."""
    gaze = pm.gaze.from_numpy(
        time=np.arange(100),
        position=np.zeros((2, 100)),
        experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
        events=pm.Events(name='fixation', onsets=[0], offsets=[10]),
    )
    # Ensure events are present before detection
    assert not gaze.events.frame.is_empty()

    # Use a dummy detect function that returns new events
    def dummy_detect(**_kwargs):
        return pm.Events(name='fixation', onsets=[20], offsets=[30])

    gaze.detect(dummy_detect, clear=True)

    # After detection, the events should be replaced with the new events
    expected_events = pm.Events(name='fixation', onsets=[20], offsets=[30])
    assert_frame_equal(gaze.events.frame, expected_events.frame, check_row_order=False)


def test_detect_after_clear_events_with_trial_columns():
    """Test that detection succeeds after clear_events() on a gaze with trial columns.

    Regression test: clearing events used to assign a bare Events() without trial
    columns, which made subsequent per-trial event detection fail.
    """
    gaze = pm.gaze.from_numpy(
        trial=np.array(['A'] * 50 + ['B'] * 50),
        position=step_function(length=100, steps=[0], values=[(0, 0)]),
        orient='row',
        experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
    )
    gaze.detect('idt', dispersion_threshold=1, minimum_duration=2)
    gaze.clear_events()
    gaze.detect('idt', dispersion_threshold=1, minimum_duration=2)

    expected_events = pm.Events(
        name='fixation', onsets=[0, 50], offsets=[49, 99], trials=['A', 'B'],
        offsets_inclusive=True, sampling_rate=1000,
    )
    assert_frame_equal(gaze.events.frame, expected_events.frame, check_row_order=False)


def test_detect_fill_with_empty_events_and_trial_columns():
    """Fill on empty events yields one unclassified event per trial."""
    gaze = pm.gaze.from_numpy(
        time=np.arange(100),
        position=np.zeros((2, 100)),
        trial=np.array(['A'] * 50 + ['B'] * 50),
        experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
    )

    # `fill` fills each trial with an unclassified event when no events are given, which
    # exercises the shared empty events frame path.
    gaze.detect('fill')

    assert gaze.events.frame['trial'].to_list() == ['A', 'B']
    assert gaze.events.frame['name'].to_list() == ['unclassified', 'unclassified']


def test_detect_selects_group_events_for_multiple_trial_columns():
    """Detectors that accept events receive only the events of the current trial."""
    gaze = pm.gaze.from_pandas(
        samples=pl.DataFrame({
            'trial': ['A'] * 50 + ['B'] * 50,
            'screen': ['1'] * 25 + ['2'] * 25 + ['1'] * 25 + ['2'] * 25,
            'position': [(0, 0)] * 100,
        }).to_pandas(),
        trial_columns=['trial', 'screen'],
        experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
    )
    gaze.events = pm.Events(
        pl.DataFrame({
            'trial': ['A', 'A', 'B', 'B'],
            'screen': ['1', '2', '1', '2'],
            'name': ['fixation', 'fixation', 'fixation', 'fixation'],
            'onset': [0, 25, 50, 75],
            'offset': [24, 49, 74, 99],
        }),
    )

    group_sizes: list[int] = []

    def detect_counting_events(events, **_kwargs):
        group_sizes.append(events.frame.height)
        return pm.Events(name='fixation', onsets=[0], offsets=[1])

    gaze.detect(detect_counting_events)

    assert group_sizes == [1, 1, 1, 1]


@pytest.mark.parametrize(
    ('samples', 'events', 'expected_group_sizes'),
    [
        pytest.param(
            pl.DataFrame({
                'trial': [1] * 50 + [None] * 50,
                'position': [[0.0, 0.0]] * 100,
            }),
            pl.DataFrame({
                'trial': [1, 1, None],
                'name': ['fixation', 'saccade', 'fixation'],
                'onset': [0, 25, 50],
                'offset': [24, 49, 99],
            }),
            [2, 1],
            id='null_trial_value',
        ),
        pytest.param(
            pl.DataFrame(
                {
                    'trial': [1] * 50 + [2] * 50,
                    'position': [[0.0, 0.0]] * 100,
                }, schema_overrides={'trial': pl.Int32},
            ),
            pl.DataFrame(
                {
                    'trial': [1, 1, 2],
                    'name': ['fixation', 'saccade', 'fixation'],
                    'onset': [0, 25, 50],
                    'offset': [24, 49, 99],
                }, schema_overrides={'trial': pl.Int64},
            ),
            [2, 1],
            id='differing_trial_dtypes',
        ),
        pytest.param(
            pl.DataFrame(
                {
                    'trial': ['a'] * 50 + ['b'] * 50,
                    'position': [[0.0, 0.0]] * 100,
                }, schema_overrides={'trial': pl.Categorical},
            ),
            pl.DataFrame({
                'trial': ['a', 'a', 'b'],
                'name': ['fixation', 'saccade', 'fixation'],
                'onset': [0, 25, 50],
                'offset': [24, 49, 99],
            }),
            [2, 1],
            id='categorical_samples_string_events',
        ),
        pytest.param(
            pl.DataFrame(
                {
                    'trial': [1] * 50 + [2] * 50,
                    'position': [[0.0, 0.0]] * 100,
                }, schema_overrides={'trial': pl.Int32},
            ),
            pl.DataFrame(
                {
                    'trial': [1, 1, 2],
                    'name': ['fixation', 'saccade', 'fixation'],
                    'onset': [0, 25, 50],
                    'offset': [24, 49, 99],
                }, schema_overrides={'trial': pl.Int32},
            ),
            [2, 1],
            id='int32_samples_int32_events',
        ),
        pytest.param(
            pl.DataFrame({
                'trial': [1] * 50 + [2] * 50,
                'position': [[0.0, 0.0]] * 100,
            }),
            pl.DataFrame(
                {
                    'trial': [1, 1, 2],
                    'name': ['fixation', 'saccade', 'fixation'],
                    'onset': [0, 25, 50],
                    'offset': [24, 49, 99],
                }, schema_overrides={'trial': pl.Int32},
            ),
            [2, 1],
            id='int64_samples_int32_events',
        ),
        pytest.param(
            pl.DataFrame({
                'trial': [1] * 50 + [2] * 50,
                'position': [[0.0, 0.0]] * 100,
            }),
            pl.DataFrame(
                {
                    'trial': [1, 1, 2],
                    'name': ['fixation', 'saccade', 'fixation'],
                    'onset': [0, 25, 50],
                    'offset': [24, 49, 99],
                }, schema_overrides={'trial': pl.UInt32},
            ),
            [2, 1],
            id='int64_samples_uint32_events',
        ),
        pytest.param(
            pl.DataFrame({
                'trial': ['a'] * 50 + ['b'] * 50,
                'position': [[0.0, 0.0]] * 100,
            }),
            pl.DataFrame(
                {
                    'trial': ['a', 'a', 'b'],
                    'name': ['fixation', 'saccade', 'fixation'],
                    'onset': [0, 25, 50],
                    'offset': [24, 49, 99],
                }, schema_overrides={'trial': pl.Categorical},
            ),
            [2, 1],
            id='string_samples_categorical_events',
        ),
        pytest.param(
            pl.DataFrame({
                'trial': [1] * 50 + [2] * 50,
                'position': [[0.0, 0.0]] * 100,
            }),
            pl.DataFrame({
                'trial': [1, 1],
                'name': ['fixation', 'saccade'],
                'onset': [0, 25],
                'offset': [24, 49],
            }),
            [2, 0],
            id='trial_without_events',
        ),
    ],
)
def test_detect_selects_group_events_per_trial(samples, events, expected_group_sizes):
    gaze = pm.Gaze(samples, trial_columns=['trial'])
    gaze.events = pm.Events(events)

    group_sizes: list[int] = []

    def detect_counting_events(events, **_kwargs):
        group_sizes.append(events.frame.height)
        return pm.Events(name='fixation', onsets=[0], offsets=[1])

    gaze.detect(detect_counting_events)

    assert group_sizes == expected_group_sizes


def test_gaze_detect_with_numeric_time_column_passes_timesteps_unconverted():
    # A numeric time column (possible via direct samples mutation) must be passed
    # to the detection method as is, without any Duration conversion.
    gaze = pm.gaze.from_numpy(
        time=np.arange(0, 100, 1),
        position=step_function(length=100, steps=[0], values=[(0, 0)]),
        orient='row',
        experiment=pm.Experiment(1024, 768, 38, 30, 60, 'center', 1000),
    )
    expected = gaze.clone()
    expected.detect('idt', dispersion_threshold=1, minimum_duration=10)

    gaze.samples = gaze.samples.with_columns(pl.col('time').dt.total_milliseconds())
    gaze.detect('idt', dispersion_threshold=1, minimum_duration=10)

    assert_frame_equal(gaze.events.frame, expected.events.frame)


@pytest.fixture(name='gaze_with_sources')
def fixture_gaze_with_sources():
    return pm.Gaze(
        samples=pl.DataFrame({'time': [0, 1, 2], 'x': [0.1, 0.2, 0.3], 'y': [0.1, 0.2, 0.3]}),
        time_column='time',
        pixel_columns=['x', 'y'],
        metadata={'Sources': ['raw/sub_1.csv']},
    )


@pytest.fixture(name='detect_fixation')
def fixture_detect_fixation():
    return lambda: pm.Events(name='fixation', onsets=[0], offsets=[1])


def test_gaze_detect_keeps_sources_on_events(gaze_with_sources, detect_fixation):
    gaze_with_sources.detect(detect_fixation)
    assert gaze_with_sources.events.metadata['Sources'] == ['raw/sub_1.csv']


def test_gaze_detect_clear_repropagates_sources(gaze_with_sources, detect_fixation):
    gaze_with_sources.detect(detect_fixation, clear=True)
    assert gaze_with_sources.events.metadata['Sources'] == ['raw/sub_1.csv']


def test_gaze_detect_after_events_reset_repropagates_sources(gaze_with_sources, detect_fixation):
    # Simulates Dataset.clear_events(), which replaces the events container.
    gaze_with_sources.events = pm.Events()
    gaze_with_sources.detect(detect_fixation)
    assert gaze_with_sources.events.metadata['Sources'] == ['raw/sub_1.csv']


def test_gaze_detect_unknown_method_leaves_events_metadata_unchanged(gaze_with_sources):
    gaze_with_sources.events = pm.Events()
    with pytest.raises(KeyError):
        gaze_with_sources.detect('unknown_method')
    assert gaze_with_sources.events.metadata == {}


def _velocity_gaze(trial=None, **kwargs):
    """Build a gaze with a resting velocity signal, so 'ivt' finds one fixation per trial."""
    samples = pl.DataFrame({'time': range(100), 'velocity': [[0.0, 0.0]] * 100})
    if trial is None:
        return pm.Gaze(samples, time_column='time', **kwargs)
    samples = samples.with_columns(pl.Series('trial', trial))
    return pm.Gaze(samples, time_column='time', trial_columns='trial', **kwargs)


def _detected_entries(sampling_rate):
    return {'offset': {'inclusive': True}, 'sampling_rate': sampling_rate}


@pytest.mark.parametrize(
    'experiment',
    [
        pytest.param(None, id='no_experiment'),
        pytest.param(pm.Experiment(), id='experiment_without_sampling_rate'),
    ],
)
def test_gaze_detect_without_sampling_rate_raises_naming_experiment(experiment):
    gaze = _velocity_gaze(experiment=experiment)

    with pytest.raises(ValueError, match=r'Experiment\(sampling_rate=\.\.\.\)'):
        gaze.detect('ivt', minimum_duration=1)


def test_gaze_detect_without_sampling_rate_keeps_the_existing_events_on_clear():
    gaze = _velocity_gaze(
        events=pm.Events(name='fixation', onsets=[0], offsets=[10], offsets_inclusive=False),
    )

    with pytest.raises(ValueError, match=r'Experiment\(sampling_rate=\.\.\.\)'):
        gaze.detect('ivt', minimum_duration=1, clear=True)

    assert_frame_equal(
        gaze.events.frame,
        pm.Events(name='fixation', onsets=[0], offsets=[10], offsets_inclusive=False).frame,
    )


def test_gaze_detect_explicit_sampling_rate_wins_over_experiment():
    gaze = _velocity_gaze(experiment=pm.Experiment(sampling_rate=1000))

    gaze.detect('ivt', minimum_duration=1, sampling_rate=500)

    assert gaze.events.metadata == _detected_entries(500)
    assert gaze.events.frame['duration'].to_list() == [timedelta(milliseconds=101)]


def test_gaze_detect_sampling_rate_none_falls_back_to_experiment():
    gaze = _velocity_gaze(experiment=pm.Experiment(sampling_rate=1000))

    gaze.detect('ivt', minimum_duration=1, sampling_rate=None)

    assert gaze.events.metadata == _detected_entries(1000)
    assert gaze.events.frame['duration'].to_list() == [timedelta(milliseconds=100)]


@pytest.mark.parametrize(
    'trial',
    [
        pytest.param(None, id='trial_less'),
        pytest.param(['A'] * 50 + ['B'] * 50, id='grouped'),
    ],
)
def test_gaze_detect_carries_entries_and_keeps_them_at_the_same_rate(trial):
    gaze = _velocity_gaze(trial=trial, experiment=pm.Experiment(sampling_rate=1000))

    gaze.detect('ivt', minimum_duration=1)
    assert gaze.events.metadata == _detected_entries(1000)

    gaze.detect('ivt', minimum_duration=1, name='fixation_again')
    assert gaze.events.metadata == _detected_entries(1000)
    assert gaze.events.frame['name'].n_unique() == 2


@pytest.mark.parametrize(
    'trial',
    [
        pytest.param(None, id='trial_less'),
        pytest.param(['A'] * 50 + ['B'] * 50, id='grouped'),
    ],
)
def test_gaze_detect_differing_sampling_rate_raises_naming_clear(trial):
    gaze = _velocity_gaze(trial=trial, experiment=pm.Experiment(sampling_rate=1000))
    gaze.detect('ivt', minimum_duration=1)
    height = gaze.events.frame.height

    with pytest.raises(ValueError, match=r'detect\(clear=True\)'):
        gaze.detect('ivt', minimum_duration=1, sampling_rate=500)

    assert gaze.events.frame.height == height
    assert gaze.events.metadata == _detected_entries(1000)


@pytest.mark.parametrize(
    ('trial', 'trials'),
    [
        pytest.param(None, None, id='trial_less'),
        pytest.param(['A'] * 50 + ['B'] * 50, ['A'], id='grouped'),
    ],
)
def test_gaze_detect_differing_sampling_rate_raise_leaves_the_metadata_unchanged(trial, trials):
    # The existing events carry a rate but no offset column, so the detected offset
    # convention would be copied before the rate raises if the entries were not checked first.
    gaze = _velocity_gaze(
        trial=trial,
        experiment=pm.Experiment(sampling_rate=500),
        events=pm.Events(onsets=[0], durations=[100], trials=trials, sampling_rate=1000),
    )

    with pytest.raises(ValueError, match=r'detect\(clear=True\)'):
        gaze.detect('ivt', minimum_duration=1)

    assert gaze.events.metadata == {'sampling_rate': 1000}


def test_gaze_detect_existing_exclusive_events_raise_naming_clear():
    gaze = _velocity_gaze(
        experiment=pm.Experiment(sampling_rate=1000),
        events=pm.Events(name='fixation', onsets=[0], offsets=[10], offsets_inclusive=False),
    )

    with pytest.raises(ValueError, match=r'detect\(clear=True\)'):
        gaze.detect('ivt', minimum_duration=1)


@pytest.mark.parametrize(
    ('trial', 'trials'),
    [
        pytest.param(None, None, id='trial_less'),
        pytest.param(['A'] * 50 + ['B'] * 50, ['A'], id='grouped'),
    ],
)
def test_gaze_detect_existing_undeclared_offsets_raise_naming_clear(trial, trials):
    gaze = _velocity_gaze(
        trial=trial,
        experiment=pm.Experiment(sampling_rate=1000),
        events=pm.Events(name='fixation', onsets=[0], offsets=[10], trials=trials),
    )

    with pytest.raises(ValueError, match=r"undeclared 'offset' column.*detect\(clear=True\)"):
        gaze.detect('ivt', minimum_duration=1)

    assert gaze.events.metadata == {}
    assert gaze.events.frame.height == 1

    gaze.detect('ivt', minimum_duration=1, clear=True)

    assert gaze.events.metadata == _detected_entries(1000)


def test_gaze_detect_clear_replaces_the_sampling_rate_entry():
    gaze = _velocity_gaze(experiment=pm.Experiment(sampling_rate=1000))
    gaze.detect('ivt', minimum_duration=1)

    gaze.detect('ivt', minimum_duration=1, sampling_rate=500, clear=True)

    assert gaze.events.metadata == _detected_entries(500)
    assert gaze.events.frame.height == 1


def test_gaze_detect_at_600_hz_passes_the_consistency_check_and_rebuilds_clean():
    # Twelve samples on a true 600 Hz grid: the microsecond residual of a row is 1666 or 1667.
    gaze = pm.gaze.from_numpy(
        time=np.arange(12) * 1000 / 600,
        velocity=np.zeros((2, 12)),
        experiment=pm.Experiment(sampling_rate=600),
    )

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        gaze.detect('ivt', minimum_duration=1)
        rebuilt = pm.Events(gaze.events.frame, metadata=gaze.events.metadata)

    assert gaze.events.metadata == _detected_entries(600)
    assert rebuilt.frame['duration'].to_list() == [timedelta(milliseconds=20)]


def test_gaze_detect_keeps_sources_beside_the_entries():
    gaze = pm.Gaze(
        samples=pl.DataFrame({'time': [0, 1, 2], 'vx': [0.0, 0.0, 0.0], 'vy': [0.0, 0.0, 0.0]}),
        time_column='time',
        velocity_columns=['vx', 'vy'],
        metadata={'Sources': ['raw/sub_1.csv']},
    )

    gaze.detect('ivt', minimum_duration=1, sampling_rate=1000)

    assert gaze.events.metadata == {
        'Sources': ['raw/sub_1.csv'], **_detected_entries(1000),
    }


def test_gaze_detect_leaves_detected_keys_that_are_no_entry_out():
    def custom_method():
        return pm.Events(
            name='fixation', onsets=[0], durations=[1],
            metadata={'Sources': ['raw/other.csv']},
        )

    gaze = pm.gaze.from_numpy()
    gaze.detect(custom_method)

    assert 'Sources' not in gaze.events.metadata
