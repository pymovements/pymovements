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
"""Tests for fixation drift correction helper routines."""
# pylint: disable=redefined-outer-name
from __future__ import annotations

import polars as pl
import pytest

import pymovements as pm
from pymovements.events.correction.fixation_correction import correct_fixation_locations
from pymovements.events.correction.fixation_correction import correct_fixations


@pytest.fixture
def sample_events_and_aois():
    """Return sample events DataFrame and AOIs DataFrame for testing."""
    events_df = pl.DataFrame({
        'trial': ['TRIAL1'] * 6,
        'name': ['fixation'] * 6,
        'onset': [0, 100, 200, 300, 400, 500],
        'location': [
            [100.0, 105.0], [200.0, 102.0], [300.0, 198.0],
            [400.0, 201.0], [100.0, 305.0], [200.0, 301.0],
        ],
    })

    aois_df = pl.DataFrame({
        'trial': ['TRIAL1'] * 6,
        'word': ['Word1', 'Word2', 'Word3', 'Word4', 'Word5', 'Word6'],
        'start_x': [50.0, 250.0, 50.0, 250.0, 50.0, 250.0],
        'start_y': [80.0, 80.0, 180.0, 180.0, 280.0, 280.0],
        'end_x': [200.0, 400.0, 200.0, 400.0, 200.0, 400.0],
        'end_y': [120.0, 120.0, 220.0, 220.0, 320.0, 320.0],
        'width': [150.0, 150.0, 150.0, 150.0, 150.0, 150.0],
        'height': [40.0, 40.0, 40.0, 40.0, 40.0, 40.0],
    })

    return events_df, aois_df


def corrected_ys(locs):
    """Extract the corrected y-coordinates from a series of [x, y] locations."""
    return [location[1] for location in locs.to_list()]


def make_word_locations(pairs):
    """Build a series of [x, y] word locations from coordinate pairs."""
    return pl.Series('word_location', [list(pair) for pair in pairs], dtype=pl.List(pl.Float64))


def make_text_stimulus(aois_df, **kwargs):
    """Wrap an AOIs DataFrame into a TextStimulus with canonical column names."""
    stimulus_kwargs = {
        'aoi_column': 'word',
        'start_x_column': 'start_x',
        'start_y_column': 'start_y',
        'end_x_column': 'end_x',
        'end_y_column': 'end_y',
        'height_column': 'height',
        **kwargs,
    }
    return pm.stimulus.TextStimulus(aois=aois_df, **stimulus_kwargs)


def test_correct_fixation_locations_attach_uses_aoi_line_centers(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    # attach snaps each fixation to the nearest AOI line center (100, 200 and 300).
    locs = correct_fixation_locations(events_df, aois_df, algorithm='attach')
    assert corrected_ys(locs) == [100.0, 100.0, 200.0, 200.0, 300.0, 300.0]


def test_correct_fixation_locations_default_woc(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    locs = correct_fixation_locations(events_df, aois_df)
    assert locs.len() == 6
    assert corrected_ys(locs) == [100.0, 100.0, 200.0, 200.0, 300.0, 300.0]


@pytest.mark.parametrize(
    'algorithm',
    [
        'attach', 'chain', 'cluster', 'compare', 'merge',
        'regress', 'segment', 'slice', 'split', 'stretch', 'warp',
    ],
)
def test_correct_fixation_locations_specific_algos(sample_events_and_aois, algorithm):
    events_df, aois_df = sample_events_and_aois
    locs = correct_fixation_locations(events_df, aois_df, algorithm=algorithm)
    assert locs.len() == 6


def test_correct_fixation_locations_woc_custom_list(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    locs = correct_fixation_locations(
        events_df, aois_df, algorithm=['attach', 'chain', 'cluster'],
    )
    assert locs.len() == 6


def test_correct_fixation_locations_single_element_list(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    locs = correct_fixation_locations(
        events_df, aois_df, algorithm=['attach'],
    )
    assert locs.len() == 6


def test_correct_fixation_locations_empty_list_raises(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    with pytest.raises(ValueError, match='At least one algorithm must be provided'):
        correct_fixation_locations(events_df, aois_df, algorithm=[])


def test_correct_fixation_locations_woc_string(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    locs = correct_fixation_locations(
        events_df, aois_df, algorithm='wisdom_of_the_crowd',
    )
    assert locs.len() == 6


def test_correct_fixation_locations_woc_routes_algorithm_specific_kwargs(
    sample_events_and_aois,
):
    """Algorithm-specific kwargs must not break ensemble algorithms that do not accept them."""
    events_df, aois_df = sample_events_and_aois
    # x_thresh is only accepted by chain, compare and slice.
    locs = correct_fixation_locations(
        events_df, aois_df, algorithm_kwargs={'x_thresh': 250.0},
    )
    assert corrected_ys(locs) == [100.0, 100.0, 200.0, 200.0, 300.0, 300.0]


def test_correct_fixation_locations_woc_right_to_left():
    """Right-to-Left reading support must work with the default ensemble."""
    events_df = pl.DataFrame({
        'name': ['fixation'] * 4,
        'location': [
            [800.0, 105.0], [100.0, 102.0], [800.0, 198.0], [100.0, 201.0],
        ],
    })
    aois_df = pl.DataFrame({
        'start_x': [700.0, 50.0, 700.0, 50.0],
        'end_x': [900.0, 150.0, 900.0, 150.0],
        'start_y': [80.0, 80.0, 180.0, 180.0],
        'end_y': [120.0, 120.0, 220.0, 220.0],
        'height': [40.0] * 4,
    })
    with pytest.warns(
        UserWarning, match="'compare' does not support right-to-left reading",
    ):
        locs = correct_fixation_locations(events_df, aois_df, directionality='right-to-left')
    assert corrected_ys(locs) == [100.0, 100.0, 200.0, 200.0]


def test_correct_fixation_locations_single_compare_right_to_left_raises(
    sample_events_and_aois,
):
    events_df, aois_df = sample_events_and_aois
    with pytest.raises(
        ValueError, match="'compare' does not support right-to-left reading",
    ):
        correct_fixation_locations(
            events_df, aois_df, algorithm='compare', directionality='right-to-left',
        )


def test_correct_fixation_locations_top_to_bottom_directionality_raises(
    sample_events_and_aois,
):
    events_df, aois_df = sample_events_and_aois
    with pytest.raises(
        ValueError, match="directionality 'top-to-bottom' is not supported",
    ):
        correct_fixation_locations(events_df, aois_df, directionality='top-to-bottom')


def test_correct_fixation_locations_unknown_directionality_raises(
    sample_events_and_aois,
):
    events_df, aois_df = sample_events_and_aois
    with pytest.raises(
        ValueError, match="Unknown directionality 'diagonal'",
    ):
        correct_fixation_locations(events_df, aois_df, directionality='diagonal')


def test_correct_fixation_locations_woc_unknown_kwarg_raises(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    with pytest.raises(ValueError, match=r"\['bogus_thresh'\] are not accepted"):
        correct_fixation_locations(
            events_df, aois_df, algorithm_kwargs={'bogus_thresh': 1.0},
        )


def test_correct_fixation_locations_reserved_algorithm_kwargs_raise(
    sample_events_and_aois,
):
    events_df, aois_df = sample_events_and_aois
    with pytest.raises(ValueError, match="'directionality' must be passed as an explicit"):
        correct_fixation_locations(
            events_df, aois_df, algorithm_kwargs={'directionality': 'right-to-left'},
        )


def test_correct_fixation_locations_unknown_algorithm_raises(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    with pytest.raises(ValueError, match="Unknown drift algorithm 'atach'"):
        correct_fixation_locations(events_df, aois_df, algorithm='atach')

    with pytest.raises(ValueError, match=r"Unknown drift algorithms \['atach'\]"):
        correct_fixation_locations(
            events_df, aois_df, algorithm=['attach', 'atach'],
        )


def test_correct_fixation_locations_invalid_type_raises(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    with pytest.raises(TypeError, match='algorithm must be a string or a list of strings'):
        correct_fixation_locations(
            events_df, aois_df, algorithm=123,  # type: ignore[arg-type]
        )


def test_correct_fixation_locations_missing_word_x_coords_warns(
    sample_events_and_aois,
):
    events_df, aois_df = sample_events_and_aois
    aois_no_x = aois_df.drop(['start_x', 'end_x'])
    with pytest.warns(
        UserWarning, match=r"Word X coordinates \('start_x', 'end_x'\) are missing",
    ):
        locs = correct_fixation_locations(events_df, aois_no_x)
        assert locs.len() == 6

    with pytest.warns(
        UserWarning, match=r"Word X coordinates \('start_x', 'end_x'\) are missing",
    ):
        locs2 = correct_fixation_locations(
            events_df, aois_no_x, algorithm=['attach', 'compare'],
        )
        assert locs2.len() == 6


def test_correct_fixation_locations_all_candidates_excluded_raises(
    sample_events_and_aois,
):
    events_df, aois_df = sample_events_and_aois
    aois_no_x = aois_df.drop(['start_x', 'end_x'])
    with pytest.warns(
        UserWarning, match=r"Word X coordinates \('start_x', 'end_x'\) are missing",
    ):
        with pytest.raises(ValueError, match='No candidate algorithms remain for the ensemble'):
            correct_fixation_locations(
                events_df, aois_no_x, algorithm=['compare', 'warp'],
            )


def test_correct_fixation_locations_single_compare_missing_x_coords_raises(
    sample_events_and_aois,
):
    events_df, aois_df = sample_events_and_aois
    aois_no_x = aois_df.drop(['start_x', 'end_x'])
    with pytest.raises(ValueError, match="Algorithm 'compare' requires word X coordinates"):
        correct_fixation_locations(events_df, aois_no_x, algorithm='compare')


def test_correct_fixation_locations_explicit_word_xy(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    word_locations = make_word_locations([[100.0, 100.0], [200.0, 200.0]])
    locs = correct_fixation_locations(
        events_df, aois_df, algorithm='compare', word_locations=word_locations,
        algorithm_kwargs={'n_nearest_lines': 2},
    )
    assert locs.len() == 6


def test_correct_fixation_locations_default_woc_two_line_text():
    """Default ensemble must handle texts with fewer lines than compare's n_nearest_lines."""
    events_df = pl.DataFrame({
        'name': ['fixation'] * 4,
        'location': [
            [100.0, 105.0], [800.0, 102.0], [100.0, 198.0], [800.0, 201.0],
        ],
    })
    aois_df = pl.DataFrame({
        'start_x': [50.0, 700.0, 50.0, 700.0],
        'end_x': [150.0, 900.0, 150.0, 900.0],
        'start_y': [80.0, 80.0, 180.0, 180.0],
        'end_y': [120.0, 120.0, 220.0, 220.0],
        'height': [40.0] * 4,
    })
    locs = correct_fixation_locations(events_df, aois_df)
    assert corrected_ys(locs) == [100.0, 100.0, 200.0, 200.0]


def test_correct_fixation_locations_woc_votes_on_line_indices(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    # Explicit word locations with y-values offset from the AOI line centers: index-based
    # voting must still map all ensemble votes onto the AOI line centers.
    word_locations = make_word_locations([
        [125.0, 95.0], [325.0, 95.0],
        [125.0, 195.0], [325.0, 195.0],
        [125.0, 295.0], [325.0, 295.0],
    ])
    locs = correct_fixation_locations(events_df, aois_df, word_locations=word_locations)
    assert corrected_ys(locs) == [100.0, 100.0, 200.0, 200.0, 300.0, 300.0]


def test_correct_fixation_locations_woc_word_xy_without_aoi_coordinates():
    events_df = pl.DataFrame({
        'name': ['fixation'] * 6,
        'location': [
            [100.0, 105.0], [200.0, 102.0], [300.0, 198.0],
            [400.0, 201.0], [100.0, 305.0], [200.0, 301.0],
        ],
    })
    aois_df = pl.DataFrame({'word': ['Word1', 'Word2', 'Word3']})
    word_locations = make_word_locations([
        [125.0, 100.0], [325.0, 100.0],
        [125.0, 200.0], [325.0, 200.0],
        [125.0, 300.0], [325.0, 300.0],
    ])
    locs = correct_fixation_locations(
        events_df, aois_df, algorithm=['compare', 'warp'], word_locations=word_locations,
    )
    assert set(corrected_ys(locs)).issubset({100.0, 200.0, 300.0})


def test_correct_fixation_locations_invalid_location_raises():
    events_df = pl.DataFrame({'name': ['fixation'], 'trial': ['TRIAL1']})
    aois_df = pl.DataFrame({'start_y': [80.0], 'height': [40.0]})
    with pytest.raises(ValueError, match='No valid location coordinates found'):
        correct_fixation_locations(events_df, aois_df)


def test_correct_fixations_default_woc(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    res_df = correct_fixations(events_df, aois_df, trial_columns='trial')
    assert res_df.height == 6
    corrected_rows = res_df.filter(pl.col('correction_algorithm') == 'wisdom_of_the_crowd')
    assert corrected_rows.height == 6
    assert corrected_rows['name'].to_list() == ['fixation'] * 6
    corrected_y = [location[1] for location in corrected_rows['location'].to_list()]
    assert corrected_y == [100.0, 100.0, 200.0, 200.0, 300.0, 300.0]
    # Original locations are preserved.
    assert corrected_rows['location_original'].to_list() == events_df['location'].to_list()


def test_correct_fixations_algorithm_list(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    res_df = correct_fixations(
        events_df, aois_df, algorithm=['attach', 'chain'],
    )
    assert res_df.filter(pl.col('correction_algorithm') == 'wisdom_of_the_crowd').height == 6

    res_single = correct_fixations(
        events_df, aois_df, algorithm=['attach'],
    )
    assert res_single.filter(pl.col('correction_algorithm') == 'attach').height == 6


@pytest.mark.parametrize(
    'algorithm',
    ['woc', 'wisdom_of_the_crowd', ['woc'], ['wisdom_of_the_crowd']],
)
def test_correct_fixations_woc_spellings_record_normalized_algorithm(
        sample_events_and_aois, algorithm,
):
    events_df, aois_df = sample_events_and_aois
    res_df = correct_fixations(events_df, aois_df, algorithm=algorithm)
    assert res_df['correction_algorithm'].to_list() == ['wisdom_of_the_crowd'] * 6


@pytest.mark.parametrize(
    'algorithm',
    ['woc', 'wisdom_of_the_crowd', ['woc'], ['wisdom_of_the_crowd']],
)
def test_correct_fixations_woc_spellings_skip_short_trial(sample_events_and_aois, algorithm):
    _, aois_df = sample_events_and_aois
    events_df = pl.DataFrame({
        'name': ['fixation'] * 2,
        'location': [[100.0, 105.0], [200.0, 102.0]],
    })

    # Every spelling requests the full ensemble including cluster, which needs one
    # fixation per text line, so two fixations on three lines are skipped.
    with pytest.warns(
        UserWarning,
        match='2 fixations are too few for the requested algorithms on 3 text lines',
    ):
        res_df = correct_fixations(events_df, aois_df, algorithm=algorithm)
    assert res_df.equals(events_df)


def test_correct_fixations_multiple_trials_corrected_independently(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    events_two_trials = pl.concat([
        events_df,
        events_df.with_columns(pl.lit('TRIAL2').alias('trial')),
    ])
    aois_two_trials = pl.concat([
        aois_df,
        aois_df.with_columns(pl.lit('TRIAL2').alias('trial')),
    ])

    single_trial_result = correct_fixations(events_df, aois_df, algorithm='segment')
    expected_locations = single_trial_result['location'].to_list()

    res_df = correct_fixations(
        events_two_trials, aois_two_trials, algorithm='segment', trial_columns='trial',
    )
    assert res_df.height == 12
    assert res_df.filter(pl.col('correction_algorithm') == 'segment').height == 12

    # Identical trials must receive identical corrections, each matching the single-trial result.
    for trial in ('TRIAL1', 'TRIAL2'):
        trial_locations = res_df.filter(pl.col('trial') == trial)['location'].to_list()
        assert trial_locations == expected_locations


def test_correct_fixations_skips_short_trial_with_warning(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    short_trial = pl.DataFrame({
        'trial': ['TRIAL2'] * 2,
        'name': ['fixation'] * 2,
        'onset': [0, 100],
        'location': [[100.0, 105.0], [200.0, 102.0]],
    })
    events_two_trials = pl.concat([events_df, short_trial])
    aois_two_trials = pl.concat([
        aois_df,
        aois_df.with_columns(pl.lit('TRIAL2').alias('trial')),
    ])

    # The default ensemble needs at least three fixations on this three-line text, so
    # TRIAL2 is skipped while TRIAL1 is corrected.
    with pytest.warns(
        UserWarning,
        match=(
            r"Skipping fixation correction for trial \{'trial': 'TRIAL2'\}: "
            r'2 fixations are too few for the requested algorithms on 3 text lines'
        ),
    ):
        res_df = correct_fixations(events_two_trials, aois_two_trials, trial_columns='trial')

    corrected_rows = res_df.filter(pl.col('trial') == 'TRIAL1')
    assert corrected_rows['correction_algorithm'].to_list() == ['wisdom_of_the_crowd'] * 6
    skipped_rows = res_df.filter(pl.col('trial') == 'TRIAL2')
    assert skipped_rows['correction_algorithm'].to_list() == [None, None]
    assert skipped_rows['location'].to_list() == [[100.0, 105.0], [200.0, 102.0]]
    assert skipped_rows['location_original'].to_list() == [None, None]


def test_correct_fixations_all_trials_skipped_returns_unchanged(sample_events_and_aois):
    _, aois_df = sample_events_and_aois
    events_df = pl.DataFrame({
        'name': ['fixation'] * 2,
        'location': [[100.0, 105.0], [200.0, 102.0]],
    })

    # cluster needs one fixation per text line. Two fixations on three lines are skipped.
    with pytest.warns(UserWarning) as warning_records:
        res_df = correct_fixations(events_df, aois_df, algorithm='cluster')

    assert len(warning_records) == 1
    assert 'Skipping fixation correction: 2 fixations are too few' in str(
        warning_records[0].message,
    )
    assert res_df.equals(events_df)


@pytest.mark.parametrize(
    ('algorithm', 'expected_msg'),
    [
        ('atach', "Unknown drift algorithm 'atach'"),
        (['cluster', 'atach'], r"Unknown drift algorithms \['atach'\]"),
    ],
)
def test_correct_fixations_unknown_algorithm_raises_before_skipping_trials(
        sample_events_and_aois, algorithm, expected_msg,
):
    _, aois_df = sample_events_and_aois
    events_df = pl.DataFrame({
        'name': ['fixation'] * 2,
        'location': [[100.0, 105.0], [200.0, 102.0]],
    })

    # The unknown name raises even though the only trial would be skipped as too short.
    with pytest.raises(ValueError, match=expected_msg):
        correct_fixations(events_df, aois_df, algorithm=algorithm)


def test_correct_fixations_skips_split_below_three_fixations():
    events_df = pl.DataFrame({
        'name': ['fixation'] * 2,
        'location': [[100.0, 105.0], [200.0, 102.0]],
    })
    aois_df = pl.DataFrame({
        'start_y': [80.0, 180.0],
        'height': [40.0, 40.0],
    })

    # split clusters the saccades between fixations and needs at least three fixations,
    # even though the fixation count matches the line count here.
    with pytest.warns(
        UserWarning,
        match='2 fixations are too few for the requested algorithms on 2 text lines',
    ):
        res_df = correct_fixations(events_df, aois_df, algorithm='split')
    assert res_df.equals(events_df)


def test_correct_fixations_skips_short_trial_counting_word_location_lines():
    events_df = pl.DataFrame({
        'name': ['fixation'] * 2,
        'location': [[100.0, 105.0], [200.0, 102.0]],
    })
    aois_df = pl.DataFrame({'word': ['Word1', 'Word2', 'Word3']})
    word_locations = make_word_locations([
        [125.0, 100.0], [125.0, 200.0], [125.0, 300.0],
    ])

    # Without AOI line information the line count comes from the word locations.
    with pytest.warns(
        UserWarning,
        match='2 fixations are too few for the requested algorithms on 3 text lines',
    ):
        res_df = correct_fixations(
            events_df, aois_df, algorithm=['cluster', 'warp'], word_locations=word_locations,
        )
    assert res_df.equals(events_df)


def test_correct_fixations_without_line_info_and_word_locations_raises():
    events_df = pl.DataFrame({
        'name': ['fixation'] * 3,
        'location': [[100.0, 105.0], [200.0, 102.0], [300.0, 198.0]],
    })
    aois_df = pl.DataFrame({'word': ['Word1', 'Word2']})
    with pytest.raises(ValueError, match="requires a 'start_y' or 'top_left_y' column"):
        correct_fixations(events_df, aois_df, algorithm='attach')


def test_correct_fixations_attach_single_fixation_not_skipped():
    events_df = pl.DataFrame({
        'name': ['fixation'],
        'location': [[100.0, 105.0]],
    })
    aois_df = pl.DataFrame({
        'start_y': [80.0, 180.0, 280.0],
        'height': [40.0, 40.0, 40.0],
    })

    # attach handles any fixation count, so a single fixation on three lines is corrected.
    res_df = correct_fixations(events_df, aois_df, algorithm='attach')
    assert res_df['correction_algorithm'].to_list() == ['attach']
    assert res_df['location'].to_list() == [[100.0, 100.0]]


def test_correct_fixations_rerun_raises(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    once = correct_fixations(events_df, aois_df, algorithm='attach')
    with pytest.raises(ValueError, match="'fixation' events have already been corrected"):
        correct_fixations(once, aois_df, algorithm='chain')


def test_correct_fixations_preserves_preexisting_correction_columns(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    # Fixations with null correction columns are correctable. A manually corrected
    # non-fixation row keeps its existing values.
    events_precorrected = pl.concat([
        events_df.with_columns(
            pl.lit(None, dtype=pl.List(pl.Float64)).alias('location_original'),
            pl.lit(None, dtype=pl.Utf8).alias('correction_algorithm'),
        ),
        pl.DataFrame({
            'trial': ['TRIAL1'],
            'name': ['saccade'],
            'onset': [50],
            'location': [[150.0, 150.0]],
            'location_original': [[151.0, 151.0]],
            'correction_algorithm': ['manual'],
        }),
    ])

    res_df = correct_fixations(events_precorrected, aois_df, algorithm='attach')

    corrected_rows = res_df.filter(pl.col('name') == 'fixation')
    assert corrected_rows['correction_algorithm'].to_list() == ['attach'] * 6
    assert corrected_rows['location_original'].to_list() == events_df['location'].to_list()

    saccade_row = res_df.filter(pl.col('name') == 'saccade')
    assert saccade_row['correction_algorithm'].to_list() == ['manual']
    assert saccade_row['location_original'].to_list() == [[151.0, 151.0]]
    assert saccade_row['location'].to_list() == [[150.0, 150.0]]


def test_correct_fixations_custom_fixation_name(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    events_named = events_df.with_columns(pl.lit('fixation_left').alias('name'))
    res_df = correct_fixations(
        events_named, aois_df, algorithm='attach', fixation_name='fixation_left',
    )
    corrected_rows = res_df.filter(pl.col('correction_algorithm') == 'attach')
    assert corrected_rows.height == 6
    assert corrected_rows['name'].to_list() == ['fixation_left'] * 6


def test_correct_fixations_custom_location_column(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    events_renamed = events_df.rename({'location': 'fixation_location'})
    res_df = correct_fixations(
        events_renamed, aois_df, algorithm='attach', location_column='fixation_location',
    )
    corrected_y = [location[1] for location in res_df['fixation_location'].to_list()]
    assert corrected_y == [100.0, 100.0, 200.0, 200.0, 300.0, 300.0]
    assert res_df['fixation_location_original'].to_list() == events_df['location'].to_list()
    assert res_df['correction_algorithm'].to_list() == ['attach'] * 6


def test_correct_fixation_locations_custom_location_column_components(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    events_components = events_df.select(
        'trial', 'name', 'onset',
        pl.col('location').list.get(0).alias('fix_x'),
        pl.col('location').list.get(1).alias('fix_y'),
    )
    locs = correct_fixation_locations(
        events_components, aois_df, algorithm='attach', location_column='fix',
    )
    assert locs.name == 'fix'
    assert corrected_ys(locs) == [100.0, 100.0, 200.0, 200.0, 300.0, 300.0]


def test_events_correct_fixations(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    events = pm.Events(events_df, trial_columns='trial')
    result = events.correct_fixations(make_text_stimulus(aois_df), algorithm='attach')
    assert result is None
    corrected_rows = events.frame.filter(pl.col('correction_algorithm') == 'attach')
    assert corrected_rows.height == 6


def test_events_correct_fixations_not_inplace(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    events = pm.Events(events_df, trial_columns='trial')
    result = events.correct_fixations(
        make_text_stimulus(aois_df), algorithm='attach', inplace=False,
    )
    assert 'correction_algorithm' not in events.frame.columns  # original object unchanged
    assert result is not None
    assert result.trial_columns == ['trial']
    assert result.frame.filter(pl.col('correction_algorithm') == 'attach').height == 6


def test_events_correct_fixations_dataframe_raises(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    events = pm.Events(events_df, trial_columns='trial')
    with pytest.raises(TypeError, match='aois must be a TextStimulus'):
        events.correct_fixations(aois_df, algorithm='attach')


@pytest.mark.parametrize(
    ('column_kwarg', 'column_kind'),
    [
        ('trial_column', 'trial'),
        ('page_column', 'page'),
    ],
)
def test_events_correct_fixations_unpartitioned_multi_text_stimulus_raises(
    sample_events_and_aois, column_kwarg, column_kind,
):
    events_df, aois_df = sample_events_and_aois
    aois_two_texts = pl.concat([
        aois_df.with_columns(pl.lit('TEXT1').alias('text_id')),
        aois_df.with_columns(pl.lit('TEXT2').alias('text_id')),
    ])
    stimulus = make_text_stimulus(aois_two_texts, **{column_kwarg: 'text_id'})
    events = pm.Events(events_df)
    with pytest.raises(
        ValueError,
        match=f"stimulus {column_kind} column 'text_id' holds 2 unique values",
    ):
        events.correct_fixations(stimulus, algorithm='attach')


def test_events_correct_fixations_multi_trial_stimulus_partitioned(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    aois_two_trials = pl.concat([
        aois_df,
        aois_df.with_columns(pl.lit('TRIAL2').alias('trial')),
    ])
    stimulus = make_text_stimulus(aois_two_trials, trial_column='trial')
    events = pm.Events(events_df, trial_columns='trial')
    events.correct_fixations(stimulus, algorithm='attach')
    assert events.frame.filter(pl.col('correction_algorithm') == 'attach').height == 6


def test_events_correct_fixations_constant_trial_column_stimulus_allowed(
    sample_events_and_aois,
):
    events_df, aois_df = sample_events_and_aois
    # A single-text stimulus with a constant trial column stays legal without any
    # trial partitioning on the events.
    stimulus = make_text_stimulus(aois_df, trial_column='trial')
    events = pm.Events(events_df.drop('trial'))
    events.correct_fixations(stimulus, algorithm='attach')
    assert events.frame.filter(pl.col('correction_algorithm') == 'attach').height == 6


def test_events_correct_fixations_with_text_stimulus_custom_column_names(
    sample_events_and_aois,
):
    events_df, aois_df = sample_events_and_aois
    # Custom column names and a width column instead of end coordinates.
    aois_custom = aois_df.rename({
        'start_x': 'top_left_x', 'start_y': 'top_left_y',
    }).drop(['end_x', 'end_y'])
    stimulus = pm.stimulus.TextStimulus(
        aois=aois_custom,
        aoi_column='word',
        start_x_column='top_left_x',
        start_y_column='top_left_y',
        width_column='width',
        height_column='height',
    )
    events = pm.Events(events_df, trial_columns='trial')
    events.correct_fixations(stimulus, algorithm='warp')
    corrected_rows = events.frame.filter(pl.col('correction_algorithm') == 'warp')
    assert corrected_rows.height == 6

    # The custom column names must yield the same result as the canonical ones.
    events_canonical = pm.Events(events_df, trial_columns='trial')
    events_canonical.correct_fixations(make_text_stimulus(aois_df), algorithm='warp')
    assert (
        corrected_rows['location'].to_list()
        == events_canonical.frame['location'].to_list()
    )


def test_events_correct_fixations_infers_rtl_from_writing_system():
    events_df = pl.DataFrame({
        'name': ['fixation'] * 4,
        'location': [
            [800.0, 105.0], [100.0, 102.0], [800.0, 198.0], [100.0, 201.0],
        ],
    })
    aois_df = pl.DataFrame({
        'word': ['W1', 'W2', 'W3', 'W4'],
        'start_x': [700.0, 50.0, 700.0, 50.0],
        'end_x': [900.0, 150.0, 900.0, 150.0],
        'start_y': [80.0, 80.0, 180.0, 180.0],
        'end_y': [120.0, 120.0, 220.0, 220.0],
        'height': [40.0] * 4,
    })
    stimulus = pm.stimulus.TextStimulus(
        aois=aois_df,
        aoi_column='word',
        start_x_column='start_x',
        start_y_column='start_y',
        end_x_column='end_x',
        end_y_column='end_y',
        writing_system='right-to-left',
    )

    events = pm.Events(events_df)
    events.correct_fixations(stimulus, algorithm='segment')
    corrected_y = [
        location[1]
        for location in events.frame.filter(
            pl.col('correction_algorithm') == 'segment',
        )['location'].to_list()
    ]
    assert corrected_y == [100.0, 100.0, 200.0, 200.0]

    # An explicit directionality value overrides the writing system.
    events_ltr = pm.Events(events_df)
    events_ltr.correct_fixations(stimulus, algorithm='segment', directionality='left-to-right')
    corrected_y_ltr = [
        location[1]
        for location in events_ltr.frame.filter(
            pl.col('correction_algorithm') == 'segment',
        )['location'].to_list()
    ]
    assert corrected_y_ltr != corrected_y


def test_correct_fixation_locations_derives_height_and_end_x(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    aois_derivable = aois_df.drop(['height', 'end_x'])
    locs_derived = correct_fixation_locations(events_df, aois_derivable, algorithm='warp')
    locs_full = correct_fixation_locations(events_df, aois_df, algorithm='warp')
    assert locs_derived.to_list() == locs_full.to_list()


def test_correct_fixations_no_aois_for_trial_raises(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    events_dangling = events_df.with_columns(pl.lit('TRIAL2').alias('trial'))
    with pytest.raises(ValueError, match=r"no AOIs found for trial \{'trial': 'TRIAL2'\}"):
        correct_fixations(events_dangling, aois_df, trial_columns='trial')


def test_correct_fixation_locations_missing_line_y_columns_raises():
    events_df = pl.DataFrame({'name': ['fixation'], 'location': [[100.0, 105.0]]})
    aois_df = pl.DataFrame({'word': ['Word1'], 'height': [40.0]})
    with pytest.raises(
        ValueError, match="requires a 'start_y' or 'top_left_y' column",
    ):
        correct_fixation_locations(events_df, aois_df, algorithm='attach')


def test_correct_fixation_locations_missing_height_single_algorithm_raises():
    events_df = pl.DataFrame({'name': ['fixation'], 'location': [[100.0, 105.0]]})
    aois_df = pl.DataFrame({'word': ['Word1'], 'start_y': [80.0]})
    with pytest.raises(ValueError, match="requires a 'height' column"):
        correct_fixation_locations(events_df, aois_df, algorithm='attach')


def test_correct_fixation_locations_missing_height_default_woc_raises():
    events_df = pl.DataFrame({'name': ['fixation'], 'location': [[100.0, 105.0]]})
    aois_df = pl.DataFrame({'word': ['Word1'], 'start_y': [80.0]})
    with pytest.warns(
        UserWarning, match=r"Word X coordinates \('start_x', 'end_x'\) are missing",
    ):
        with pytest.raises(ValueError, match="requires a 'height' column"):
            correct_fixation_locations(events_df, aois_df)


def test_correct_fixations_missing_trial_columns_raises():
    events_df = pl.DataFrame({
        'name': ['fixation'],
        'location': [[100.0, 105.0]],
    })
    aois_df = pl.DataFrame({'start_y': [80.0], 'height': [40.0]})
    with pytest.raises(ValueError, match=r"trial columns \['trial'\] are missing"):
        correct_fixations(events_df, aois_df, trial_columns='trial')


def test_correct_fixations_empty_fixations(sample_events_and_aois):
    _, aois_df = sample_events_and_aois
    empty_events_df = pl.DataFrame({'name': ['saccade'], 'trial': ['TRIAL1']})
    with pytest.warns(UserWarning, match="No events matched fixation_name 'fixation'"):
        res_df = correct_fixations(empty_events_df, aois_df)
    assert res_df.height == 1


def test_correct_fixations_no_matching_fixation_name_warns(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    events_ivt = events_df.with_columns(pl.lit('fixation_ivt').alias('name'))
    with pytest.warns(
        UserWarning,
        match=(
            r"No events matched fixation_name 'fixation', so no fixations were corrected\. "
            r"Event names present in the events dataframe: \['fixation_ivt'\]\."
        ),
    ):
        res_df = correct_fixations(events_ivt, aois_df, trial_columns='trial')
    assert res_df.equals(events_ivt)


def test_correct_fixations_empty_events_does_not_warn(sample_events_and_aois):
    # filterwarnings = error turns any unexpected warning into a test failure.
    _, aois_df = sample_events_and_aois
    empty_events_df = pl.DataFrame(schema={'name': pl.Utf8, 'trial': pl.Utf8})
    res_df = correct_fixations(empty_events_df, aois_df)
    assert res_df.height == 0


def test_correct_fixation_locations_attach_top_left_y_line_centers():
    events_df = pl.DataFrame({
        'name': ['fixation', 'fixation'],
        'location': [[100.0, 95.0], [100.0, 205.0]],
    })
    aois_df = pl.DataFrame({
        'top_left_y': [80.0, 180.0],
        'height': [40.0, 40.0],
    })
    # Line centers derived from top_left_y and height are 100 and 200, so the fixation
    # at y=95 snaps upward to 100 rather than to the AOI top at 80.
    locs = correct_fixation_locations(events_df, aois_df, algorithm='attach')
    assert corrected_ys(locs) == [100.0, 200.0]


def test_correct_fixation_locations_attach_varying_aoi_heights():
    events_df = pl.DataFrame({
        'name': ['fixation', 'fixation'],
        'location': [[100.0, 104.0], [100.0, 201.0]],
    })
    aois_df = pl.DataFrame({
        'start_y': [80.0, 80.0, 180.0],
        'height': [40.0, 60.0, 40.0],
    })
    # The first line's center is the mean of its AOI centers (100 and 110), so the
    # fixation at y=104 snaps to 105, not to 100.
    locs = correct_fixation_locations(events_df, aois_df, algorithm='attach')
    assert corrected_ys(locs) == [105.0, 200.0]


def test_correct_fixation_locations_attach_line_idx_grouping():
    events_df = pl.DataFrame({
        'name': ['fixation', 'fixation'],
        'location': [[100.0, 103.0], [100.0, 201.0]],
    })
    aois_df = pl.DataFrame({
        'line_idx': [0, 0, 1],
        'top_left_y': [80.0, 80.0, 180.0],
        'height': [40.0, 50.0, 40.0],
    })
    # AOIs grouped per line_idx yield line centers mean(100, 105) = 102.5 and 200.
    locs = correct_fixation_locations(events_df, aois_df, algorithm='attach')
    assert corrected_ys(locs) == [102.5, 200.0]


def test_correct_fixation_locations_warp_character_level_aois():
    # Two lines with two words of three characters each, 20 px per character. Word
    # centers are at x=130 ('The') and x=230 ('cat') on each line.
    events_df = pl.DataFrame({
        'name': ['fixation'] * 4,
        'location': [[130.0, 105.0], [230.0, 103.0], [130.0, 197.0], [230.0, 201.0]],
    })
    characters = ['T', 'h', 'e', 'c', 'a', 't'] * 2
    words = ['The'] * 3 + ['cat'] * 3 + ['The'] * 3 + ['cat'] * 3
    start_x = [100.0, 120.0, 140.0, 200.0, 220.0, 240.0] * 2
    aois_char_level = pl.DataFrame({
        'char': characters,
        'word': words,
        'start_x': start_x,
        'end_x': [x + 20.0 for x in start_x],
        'start_y': [80.0] * 6 + [180.0] * 6,
        'height': [40.0] * 12,
    })
    locs_char = correct_fixation_locations(
        events_df, aois_char_level, algorithm='warp', character_level=True,
        word_column='word',
    )
    assert corrected_ys(locs_char) == [100.0, 100.0, 200.0, 200.0]

    # Character-level AOIs aggregated per word must behave like a word-level frame.
    aois_word_level = pl.DataFrame({
        'word': ['The', 'cat'] * 2,
        'start_x': [100.0, 200.0] * 2,
        'end_x': [160.0, 260.0] * 2,
        'start_y': [80.0] * 2 + [180.0] * 2,
        'height': [40.0] * 4,
    })
    locs_word = correct_fixation_locations(events_df, aois_word_level, algorithm='warp')
    assert locs_char.to_list() == locs_word.to_list()


@pytest.fixture
def letter_level_events_and_aois():
    """Return events and character-level AOIs with one row per character.

    Two lines each hold a single three-character word, with all six fixations hovering
    near line 1: treating each character as its own word drags half of the fixations
    onto line 2, while word aggregation only forces the final fixation there.
    """
    events_df = pl.DataFrame({
        'name': ['fixation'] * 6,
        'location': [
            [110.0, 105.0], [130.0, 104.0], [150.0, 106.0],
            [110.0, 108.0], [130.0, 109.0], [150.0, 111.0],
        ],
    })
    start_x = [100.0, 120.0, 140.0] * 2
    aois_df = pl.DataFrame({
        'letter': ['T', 'h', 'e', 'c', 'a', 't'],
        'word': ['The'] * 3 + ['cat'] * 3,
        'start_x': start_x,
        'end_x': [x + 20.0 for x in start_x],
        'start_y': [80.0] * 3 + [180.0] * 3,
        'height': [40.0] * 6,
    })
    return events_df, aois_df


@pytest.mark.parametrize(
    ('character_level', 'expected_ys'),
    [
        # With the default, each AOI row counts as its own word.
        pytest.param(
            False, [100.0, 100.0, 100.0, 200.0, 200.0, 200.0], id='per_row',
        ),
        # The flag aggregates the character rows to one location per word.
        pytest.param(
            True, [100.0, 100.0, 100.0, 100.0, 100.0, 200.0], id='word_aggregation',
        ),
    ],
)
def test_correct_fixation_locations_warp_character_level_flag(
    letter_level_events_and_aois, character_level, expected_ys,
):
    events_df, aois_df = letter_level_events_and_aois
    locs = correct_fixation_locations(
        events_df, aois_df, algorithm='warp', character_level=character_level,
        word_column='word',
    )
    assert corrected_ys(locs) == expected_ys


@pytest.mark.parametrize(
    ('correct', 'algorithm', 'word_column', 'match'),
    [
        pytest.param(
            correct_fixation_locations, 'warp', None,
            'character_level is True, but no word_column was provided',
            id='word_column_none_warp',
        ),
        pytest.param(
            correct_fixation_locations, 'attach', None,
            'character_level is True, but no word_column was provided',
            id='word_column_none_attach',
        ),
        pytest.param(
            correct_fixations, 'attach', None,
            'character_level is True, but no word_column was provided',
            id='word_column_none_correct_fixations',
        ),
        pytest.param(
            correct_fixation_locations, 'warp', 'unit_of_analysis',
            "no 'unit_of_analysis' column to aggregate the character-level AOIs by",
            id='word_column_absent_from_aois',
        ),
    ],
)
def test_correct_fixation_locations_character_level_word_column_raises(
    letter_level_events_and_aois, correct, algorithm, word_column, match,
):
    events_df, aois_df = letter_level_events_and_aois
    with pytest.raises(ValueError, match=match):
        correct(
            events_df, aois_df, algorithm=algorithm, character_level=True,
            word_column=word_column,
        )


def test_correct_fixation_locations_character_level_custom_word_column(
    letter_level_events_and_aois,
):
    events_df, aois_df = letter_level_events_and_aois
    locs = correct_fixation_locations(
        events_df,
        aois_df.rename({'word': 'unit_of_analysis'}),
        algorithm='warp',
        character_level=True,
        word_column='unit_of_analysis',
    )
    assert corrected_ys(locs) == [100.0, 100.0, 100.0, 100.0, 100.0, 200.0]


def test_correct_fixation_locations_ensemble_custom_word_column(
    letter_level_events_and_aois,
):
    events_df, aois_df = letter_level_events_and_aois
    locs = correct_fixation_locations(
        events_df,
        aois_df.rename({'word': 'unit_of_analysis'}),
        algorithm=['attach', 'warp'],
        character_level=True,
        word_column='unit_of_analysis',
    )
    assert corrected_ys(locs) == [100.0] * 6


def test_events_correct_fixations_warp_character_level(letter_level_events_and_aois):
    events_df, aois_df = letter_level_events_and_aois
    stimulus = pm.stimulus.TextStimulus(
        aois=aois_df,
        aoi_column='letter',
        word_column='word',
        start_x_column='start_x',
        start_y_column='start_y',
        end_x_column='end_x',
        height_column='height',
    )
    events = pm.Events(events_df)
    events.correct_fixations(stimulus, algorithm='warp', character_level=True)
    corrected = [location[1] for location in events.frame['location'].to_list()]
    assert corrected == [100.0, 100.0, 100.0, 100.0, 100.0, 200.0]


def test_events_correct_fixations_character_level_without_word_column_raises(
    letter_level_events_and_aois,
):
    events_df, aois_df = letter_level_events_and_aois
    stimulus = pm.stimulus.TextStimulus(
        aois=aois_df,
        aoi_column='letter',
        start_x_column='start_x',
        start_y_column='start_y',
        end_x_column='end_x',
        height_column='height',
    )
    events = pm.Events(events_df)
    with pytest.raises(
        ValueError,
        match='the TextStimulus has no word_column configured',
    ):
        events.correct_fixations(stimulus, algorithm='warp', character_level=True)


def test_events_correct_fixations_warp_character_level_custom_word_column(
    letter_level_events_and_aois,
):
    events_df, aois_df = letter_level_events_and_aois
    stimulus = pm.stimulus.TextStimulus(
        aois=aois_df.rename({'word': 'unit_of_analysis'}),
        aoi_column='letter',
        word_column='unit_of_analysis',
        start_x_column='start_x',
        start_y_column='start_y',
        end_x_column='end_x',
        height_column='height',
    )
    events = pm.Events(events_df)
    events.correct_fixations(stimulus, algorithm='warp', character_level=True)
    corrected = [location[1] for location in events.frame['location'].to_list()]
    assert corrected == [100.0, 100.0, 100.0, 100.0, 100.0, 200.0]


def test_correct_fixation_locations_warp_returns_line_centers():
    events_df = pl.DataFrame({
        'name': ['fixation', 'fixation'],
        'location': [[100.0, 105.0], [200.0, 198.0]],
    })
    # end_y offsets make the word bounding box centers (100.5 and 200.5) deviate from
    # the line centers (100 and 200) derived from start_y and height.
    aois_df = pl.DataFrame({
        'start_x': [50.0, 250.0, 50.0, 250.0],
        'end_x': [200.0, 400.0, 200.0, 400.0],
        'start_y': [80.0, 80.0, 180.0, 180.0],
        'end_y': [121.0, 121.0, 221.0, 221.0],
        'height': [40.0, 40.0, 40.0, 40.0],
    })
    locs = correct_fixation_locations(events_df, aois_df, algorithm='warp')
    assert corrected_ys(locs) == [100.0, 200.0]


def test_correct_fixation_locations_compare_varying_word_centers():
    events_df = pl.DataFrame({
        'name': ['fixation'] * 4,
        'location': [
            [100.0, 105.0], [300.0, 102.0], [100.0, 198.0], [300.0, 201.0],
        ],
    })
    # Varying AOI heights within a line must not create spurious extra lines for
    # compare: grouped per line_idx, the line centers are exactly 100 and 200.
    aois_df = pl.DataFrame({
        'line_idx': [0, 0, 1, 1],
        'start_x': [50.0, 250.0, 50.0, 250.0],
        'end_x': [200.0, 400.0, 200.0, 400.0],
        'start_y': [80.0, 75.0, 180.0, 175.0],
        'end_y': [120.0, 125.0, 220.0, 225.0],
        'height': [40.0, 50.0, 40.0, 50.0],
    })
    locs = correct_fixation_locations(
        events_df, aois_df, algorithm='compare',
        algorithm_kwargs={'n_nearest_lines': 2, 'x_thresh': 150.0},
    )
    assert corrected_ys(locs) == [100.0, 100.0, 200.0, 200.0]


def test_correct_fixation_locations_split_columns():
    events_df = pl.DataFrame({
        'name': ['fixation', 'fixation'],
        'location_x': [100.0, 200.0],
        'location_y': [105.0, 198.0],
    })
    aois_df = pl.DataFrame({
        'start_y': [80.0, 180.0],
        'height': [40.0, 40.0],
    })
    locs = correct_fixation_locations(events_df, aois_df, algorithm='attach')
    assert locs.len() == 2
    assert corrected_ys(locs) == [100.0, 200.0]


def test_correct_fixations_split_columns(sample_events_and_aois):
    _, aois_df = sample_events_and_aois
    events_df = pl.DataFrame({
        'name': ['fixation', 'saccade', 'fixation'],
        'location_x': [100.0, 150.0, 200.0],
        'location_y': [105.0, 150.0, 198.0],
    })

    res_df = correct_fixations(events_df, aois_df.head(4), algorithm='attach')

    assert res_df.height == 3
    assert res_df['location_x'].to_list() == [100.0, 150.0, 200.0]
    assert res_df['location_y'].to_list() == [100.0, 150.0, 200.0]
    assert res_df['location_x_original'].to_list() == [100.0, None, 200.0]
    assert res_df['location_y_original'].to_list() == [105.0, None, 198.0]
    assert res_df['correction_algorithm'].to_list() == ['attach', None, 'attach']


def test_correct_fixations_preserves_non_fixation_rows(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    events_with_saccade = pl.concat([
        events_df,
        pl.DataFrame({
            'trial': ['TRIAL1'],
            'name': ['saccade'],
            'onset': [50],
            'location': [[150.0, 150.0]],
        }),
    ])

    res_df = correct_fixations(events_with_saccade, aois_df, algorithm='attach')

    saccade_row = res_df.filter(pl.col('name') == 'saccade')
    assert saccade_row['location'].to_list() == [[150.0, 150.0]]
    assert saccade_row['location_original'].to_list() == [None]
    assert saccade_row['correction_algorithm'].to_list() == [None]
    # Row order is unchanged.
    assert res_df['name'].to_list() == events_with_saccade['name'].to_list()


def _dot_event_frame():
    """Return a single final fixation dot event frame row."""
    return pl.DataFrame({
        'trial': ['TRIAL1'],
        'name': ['fixation'],
        'onset': [600],
        'location': [[125.0, 340.0]],
    })


def _dot_exclude_mask():
    """Select the final fixation dot by its y-coordinate."""
    return (
        (pl.col('name') == 'fixation')
        & (pl.col('location').list.get(1) > 330.0)
    )


@pytest.mark.parametrize(
    'algorithm',
    [
        'attach', 'chain', 'cluster', 'compare', 'merge',
        'regress', 'segment', 'slice', 'split', 'stretch', 'warp',
    ],
)
def test_correct_fixations_excluded_do_not_affect_remaining(sample_events_and_aois, algorithm):
    events_df, aois_df = sample_events_and_aois
    events_with_dot = pl.concat([events_df, _dot_event_frame()])

    expected = correct_fixations(events_df, aois_df, algorithm=algorithm)
    res_df = correct_fixations(
        events_with_dot, aois_df, algorithm=algorithm, exclude=_dot_exclude_mask(),
    )

    # The remaining fixations are corrected as if the dot were not in the frame.
    assert res_df['location'].to_list()[:6] == expected['location'].to_list()
    # The excluded dot keeps its location and bookkeeping columns stay null.
    dot_row = res_df.row(-1, named=True)
    assert dot_row['location'] == [125.0, 340.0]
    assert dot_row['location_original'] is None
    assert dot_row['correction_algorithm'] is None


def test_correct_fixations_excluded_rows_stay_in_original_order(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    events_with_dot = pl.concat([events_df, _dot_event_frame()])

    res_df = correct_fixations(
        events_with_dot, aois_df, algorithm='attach', exclude=_dot_exclude_mask(),
    )

    assert res_df.height == 7
    assert res_df['onset'].to_list() == [0, 100, 200, 300, 400, 500, 600]
    assert res_df['correction_algorithm'].to_list() == ['attach'] * 6 + [None]


def test_correct_fixations_boolean_series_mask(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    exclude = pl.Series([False, False, False, False, False, True])

    res_df = correct_fixations(events_df, aois_df, algorithm='attach', exclude=exclude)

    assert res_df['location'].to_list()[5] == [200.0, 301.0]
    assert res_df['correction_algorithm'].to_list() == ['attach'] * 5 + [None]


def test_correct_fixations_all_fixations_excluded_in_trial_leaves_trial_unchanged(
        sample_events_and_aois, recwarn,
):
    events_df, aois_df = sample_events_and_aois
    events_two_trials = pl.concat([
        events_df,
        events_df.with_columns(pl.lit('TRIAL2').alias('trial')),
    ])
    aois_two_trials = pl.concat([
        aois_df,
        aois_df.with_columns(pl.lit('TRIAL2').alias('trial')),
    ])

    res_df = correct_fixations(
        events_two_trials, aois_two_trials, algorithm='attach',
        trial_columns='trial', exclude=pl.col('trial') == 'TRIAL2',
    )

    # No warning about an empty trial.
    assert not [warning for warning in recwarn.list if issubclass(warning.category, UserWarning)]

    trial1_rows = res_df.filter(pl.col('trial') == 'TRIAL1')
    assert trial1_rows['correction_algorithm'].to_list() == ['attach'] * 6
    trial2_rows = res_df.filter(pl.col('trial') == 'TRIAL2')
    assert trial2_rows['location'].to_list() == events_df['location'].to_list()
    assert trial2_rows['location_original'].to_list() == [None] * 6
    assert trial2_rows['correction_algorithm'].to_list() == [None] * 6


def test_correct_fixations_exclude_split_columns(sample_events_and_aois):
    _, aois_df = sample_events_and_aois
    events_df = pl.DataFrame({
        'name': ['fixation', 'saccade', 'fixation', 'fixation'],
        'location_x': [100.0, 150.0, 200.0, 1214.0],
        'location_y': [105.0, 150.0, 198.0, 1028.0],
    })
    exclude = (pl.col('name') == 'fixation') & (pl.col('location_x') == 1214.0)

    res_df = correct_fixations(events_df, aois_df.head(4), algorithm='attach', exclude=exclude)

    assert res_df['location_x'].to_list() == [100.0, 150.0, 200.0, 1214.0]
    assert res_df['location_y'].to_list() == [100.0, 150.0, 200.0, 1028.0]
    assert res_df['location_x_original'].to_list() == [100.0, None, 200.0, None]
    assert res_df['location_y_original'].to_list() == [105.0, None, 198.0, None]
    assert res_df['correction_algorithm'].to_list() == ['attach', None, 'attach', None]


def test_events_correct_fixations_exclude_inplace(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    stimulus = make_text_stimulus(aois_df)
    events = pm.Events(events_df, trial_columns='trial')

    result = events.correct_fixations(
        stimulus, algorithm='attach',
        exclude=pl.col('location') == pl.lit([200.0, 301.0]), inplace=True,
    )

    assert result is None
    assert events.frame.row(-1, named=True)['location'] == [200.0, 301.0]
    assert 'location_original' in events.frame.columns
    assert events.frame['correction_algorithm'].to_list() == ['attach'] * 5 + [None]


def test_events_correct_fixations_exclude_not_inplace(sample_events_and_aois):
    events_df, aois_df = sample_events_and_aois
    stimulus = make_text_stimulus(aois_df)
    events = pm.Events(events_df, trial_columns='trial')

    result = events.correct_fixations(
        stimulus, algorithm='attach',
        exclude=pl.col('location') == pl.lit([200.0, 301.0]), inplace=False,
    )

    assert 'correction_algorithm' not in events.frame.columns
    assert result is not None
    assert result.frame.row(-1, named=True)['location'] == [200.0, 301.0]
    assert result.frame['correction_algorithm'].to_list() == ['attach'] * 5 + [None]


@pytest.mark.parametrize(
    ('exclude', 'match'),
    [
        (pl.Series([True]), 'exclude series has length 1, but events dataframe has 6 rows'),
        (pl.Series([1, 2, 3, 4, 5, 6]), 'exclude must be a boolean series'),
        (pl.lit(1), 'exclude must be a boolean series'),
        ([True] * 6, 'exclude must be a polars Series, a polars Expr or None'),
    ],
)
def test_correct_fixations_invalid_exclude_raises(sample_events_and_aois, exclude, match):
    events_df, aois_df = sample_events_and_aois
    with pytest.raises((TypeError, ValueError), match=match):
        correct_fixations(events_df, aois_df, algorithm='attach', exclude=exclude)
