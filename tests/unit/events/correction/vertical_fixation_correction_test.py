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
"""Tests for vertical (column-stacked) fixation drift correction."""
# pylint: disable=redefined-outer-name
from __future__ import annotations

import polars as pl
import pytest

import pymovements as pm
from pymovements.events.correction.fixation_correction import correct_fixation_locations
from pymovements.events.correction.fixation_correction import correct_fixations


@pytest.fixture
def vertical_events_and_aois():
    """Return fixations drifting from three vertical columns centered at x = 100, 200, 300."""
    events_df = pl.DataFrame({
        'name': ['fixation'] * 6,
        'onset': [0, 100, 200, 300, 400, 500],
        'location': [
            [105.0, 100.0], [102.0, 200.0], [198.0, 100.0],
            [201.0, 200.0], [305.0, 100.0], [301.0, 200.0],
        ],
    })

    aois_df = pl.DataFrame({
        'word': ['a', 'b', 'c', 'd', 'e', 'f'],
        'start_x': [80.0, 80.0, 180.0, 180.0, 280.0, 280.0],
        'start_y': [80.0, 180.0, 80.0, 180.0, 80.0, 180.0],
        'width': [40.0, 40.0, 40.0, 40.0, 40.0, 40.0],
        'height': [40.0, 40.0, 40.0, 40.0, 40.0, 40.0],
    })

    return events_df, aois_df


def corrected_xs(locs):
    """Extract the corrected x-coordinates from a series of [x, y] locations."""
    return [location[0] for location in locs.to_list()]


def make_vertical_stimulus(aois_df, lining='left-to-right'):
    """Wrap AOIs into a vertical TextStimulus."""
    return pm.stimulus.TextStimulus(
        aois=aois_df,
        aoi_column='word',
        start_x_column='start_x',
        start_y_column='start_y',
        width_column='width',
        height_column='height',
        writing_system=pm.stimulus.WritingSystem(
            'top-to-bottom', axis='vertical', lining=lining,
        ),
    )


def test_correct_fixation_locations_attach_vertical(vertical_events_and_aois):
    events_df, aois_df = vertical_events_and_aois
    locs = correct_fixation_locations(
        events_df,
        aois_df,
        algorithm='attach',
        directionality='top-to-bottom',
        lining='left-to-right',
    )
    assert corrected_xs(locs) == [100.0, 100.0, 200.0, 200.0, 300.0, 300.0]


@pytest.mark.parametrize(
    'algorithm',
    [
        'attach', 'chain', 'cluster', 'compare', 'merge',
        'regress', 'segment', 'slice', 'split', 'stretch', 'warp',
    ],
)
def test_correct_fixation_locations_vertical_algorithms(
    vertical_events_and_aois,
    algorithm,
):
    events_df, aois_df = vertical_events_and_aois
    locs = correct_fixation_locations(
        events_df,
        aois_df,
        algorithm=algorithm,
        directionality='top-to-bottom',
        lining='left-to-right',
    )
    assert set(corrected_xs(locs)).issubset({100.0, 200.0, 300.0})


def test_correct_fixations_vertical_runs_per_trial(vertical_events_and_aois):
    events_df, aois_df = vertical_events_and_aois
    result = correct_fixations(
        events_df,
        aois_df,
        algorithm='attach',
        directionality='top-to-bottom',
        lining='left-to-right',
    )
    assert corrected_xs(result['location']) == [
        100.0, 100.0, 200.0, 200.0, 300.0, 300.0,
    ]
    # The reading-axis (y) coordinate stays unchanged.
    assert [location[1] for location in result['location'].to_list()] == [
        100.0, 200.0, 100.0, 200.0, 100.0, 200.0,
    ]


def test_events_correct_fixations_infers_lining_from_writing_system(
    vertical_events_and_aois,
):
    events_df, aois_df = vertical_events_and_aois
    events = pm.Events(events_df)
    stimulus = make_vertical_stimulus(aois_df)

    events.correct_fixations(stimulus, algorithm='attach')

    assert corrected_xs(events.frame['location']) == [
        100.0, 100.0, 200.0, 200.0, 300.0, 300.0,
    ]


def test_right_to_left_lining_orders_columns(vertical_events_and_aois):
    events_df, aois_df = vertical_events_and_aois
    locs = correct_fixation_locations(
        events_df,
        aois_df,
        algorithm='cluster',
        directionality='top-to-bottom',
        lining='right-to-left',
    )
    assert len(locs) == 6


def test_unknown_lining_raises(vertical_events_and_aois):
    events_df, aois_df = vertical_events_and_aois
    with pytest.raises(ValueError, match="Unknown lining 'bottom-to-top'"):
        correct_fixation_locations(
            events_df,
            aois_df,
            directionality='top-to-bottom',
            lining='bottom-to-top',
        )
