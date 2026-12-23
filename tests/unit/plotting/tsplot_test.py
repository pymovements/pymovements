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
"""Test tsplot."""
from unittest.mock import Mock

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest
from matplotlib.colors import to_rgba

from pymovements import Events
from pymovements import Experiment
from pymovements.gaze import from_numpy
from pymovements.gaze import Gaze
from pymovements.plotting import tsplot


def make_gaze(times, pixel, time_dtype, sampling_rate=None):
    # Gaze normalizes a numeric time column to Duration at construction, so a
    # numeric time column can only be set by replacing the samples afterwards.
    experiment = None if sampling_rate is None else Experiment(sampling_rate=sampling_rate)
    gaze = Gaze(
        samples=pl.DataFrame({'time': times, 'pixel': pixel}),
        experiment=experiment,
    )
    if time_dtype == 'numeric':
        gaze.samples = gaze.samples.with_columns(pl.Series('time', times, dtype=pl.Float64))
    return gaze


def get_line_data(ax):
    line = ax.get_lines()[0]
    xdata = np.asarray(line.get_xdata(), dtype='float64')
    ydata = np.asarray(line.get_ydata(), dtype='float64')
    return xdata, ydata


@pytest.fixture(
    name='gaze',
    params=[
        '200',
        '0',
        '1',
    ],
    scope='function',
)
def gaze_fixture(request):
    # pylint: disable=duplicate-code
    if request.param == '200':
        x = np.arange(-100, 100)
        y = np.arange(-100, 100)
    elif request.param == '1':
        x = np.array([1])
        y = np.array([2])
    elif request.param == '0':
        x = np.empty((1,))
        y = np.empty((1,))
    else:
        raise ValueError(f'{request.param} not supported as gaze fixture param')

    arr = np.column_stack((x, y)).transpose()

    events = Events(
        pl.DataFrame(
            {
                'name': ['fixation', 'saccade'],
                'onset': [100, 200],
                'duration': [50, 50],
            },
        ),
    )

    experiment = Experiment(
        screen_width_px=1280,
        screen_height_px=1024,
        screen_width_cm=38,
        screen_height_cm=30,
        distance_cm=68,
        origin='upper left',
        sampling_rate=1000.0,
    )

    gaze = from_numpy(
        samples=arr,
        schema=['x_pix', 'y_pix'],
        experiment=experiment,
        pixel_columns=['x_pix', 'y_pix'],
        events=events,
    )

    gaze.pix2deg()
    gaze.pos2vel()

    return gaze


@pytest.mark.parametrize(
    'kwargs',
    [
        pytest.param({}, id='no_kwargs'),
        pytest.param({'share_y': False}, id='share_y_false'),
        pytest.param({'share_y': True}, id='share_y_true'),
        pytest.param(
            {'share_y': True, 'zero_centered_yaxis': True},
            id='share_y_true_zero_centered',
        ),
        pytest.param({'zero_centered_yaxis': True}, id='zero_centered_yaxis_true'),
        pytest.param({'zero_centered_yaxis': False}, id='zero_centered_yaxis_false'),
        pytest.param(
            {
                'zero_centered_yaxis': False,
                'share_y': False,
            }, id='zero_centered_yaxis_false_share_y_false',
        ),
        pytest.param({'show_yticks': False}, id='show_yticks_false'),
        pytest.param({'channels': ['x_pix']}, id='single_channel'),
        pytest.param({'channels': 'x_pix'}, id='single_channel_string'),
        pytest.param({'channels': ['x_pix', 'y_pix']}, id='two_channels'),
        pytest.param(
            {
                'channels': ['x_pix', 'y_pix'], 'n_rows': 1, 'n_cols': 2,
            },
            id='two_channels_explicit_rows_cols',
        ),
        pytest.param(
            {'channels': ['x_pix', 'y_pix'], 'rotate_ylabels': False},
            id='channels_no_rotate',
        ),
    ],
)
def test_tsplot_returns_fig_and_axes(gaze, kwargs):
    gaze.unnest('pixel', output_columns=['x_pix', 'y_pix'])
    fig, ax = tsplot(gaze=gaze, **kwargs)

    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, plt.Axes)


def test_tsplot_noshow(gaze, monkeypatch):
    mock = Mock()
    monkeypatch.setattr(plt, 'show', mock)
    gaze.unnest('pixel', ['x_pix', 'y_pix'])
    tsplot(gaze=gaze)

    mock.assert_not_called()


def test_tsplot_save(gaze, tmp_path):
    filepath = tmp_path / 'test.svg'
    assert not filepath.is_file()

    gaze.unnest('pixel', ['x_pix', 'y_pix'])
    tsplot(gaze=gaze, savepath=str(filepath))

    assert filepath.is_file()


def test_tsplot_sets_title(gaze):
    _, ax = tsplot(gaze, title='My Title')
    assert ax.get_title() == 'My Title'


@pytest.mark.parametrize(
    'bad_x, bad_y', [
        (np.inf, 0.0),
        (np.nan, 0.0),
        (np.inf, np.nan),
        (np.nan, np.inf),
    ],
)
def test_tsplot_handles_nan_inf_variations(gaze, bad_x, bad_y):
    # create a polars series with the length of samples["position"]
    replacement_position = pl.Series(
        'position',
        [
            [bad_x, bad_y],
        ] + gaze.samples['position'].to_list()[1:],
    )
    # get index of 'position' column
    pos_index = gaze.samples.get_column_index('position')
    # replace the 'position' column in gaze.samples with the new series
    gaze.samples = gaze.samples.with_columns(
        replacement_position,
        at_index=pos_index,
    )

    fig, ax = tsplot(gaze=gaze)

    assert fig is not None
    assert ax is not None


def test_tsplot_default_channels_unnest_list_columns(gaze):
    fig, _ = tsplot(gaze=gaze)

    # 'time' is the x-axis, not a channel, so it is not auto-selected
    assert [ax.get_ylabel() for ax in fig.axes] == [
        'pixel_x', 'pixel_y',
        'position_x', 'position_y',
        'velocity_x', 'velocity_y',
    ]


def test_tsplot_single_list_column_string_channel(gaze):
    fig, _ = tsplot(gaze=gaze, channels='pixel')

    assert [ax.get_ylabel() for ax in fig.axes] == ['pixel_x', 'pixel_y']


@pytest.mark.parametrize(
    'kwargs',
    [
        pytest.param({}, id='default_kwargs'),
        pytest.param({'share_y': False, 'zero_centered_yaxis': False}, id='explicit_kwargs'),
    ],
)
def test_tsplot_ylims_per_channel_when_y_not_shared(kwargs):
    gaze = from_numpy(
        samples=np.array([[0.0, 10.0], [-4.0, 2.0]]),
        schema=['x_pix', 'y_pix'],
        pixel_columns=['x_pix', 'y_pix'],
    )
    gaze.unnest('pixel', output_columns=['x_pix', 'y_pix'])

    fig, _ = tsplot(gaze=gaze, channels=['x_pix', 'y_pix'], **kwargs)

    assert fig.axes[0].get_ylim() == pytest.approx((-1.0, 11.0))
    assert fig.axes[1].get_ylim() == pytest.approx((-4.6, 2.6))


def test_tsplot_external_ax_ignored_when_multi_channel(gaze):
    # prepare fresh gaze with two channels unnested
    gaze.unnest('pixel', output_columns=['x_pix', 'y_pix'])

    fig, ax = plt.subplots()
    with pytest.warns(UserWarning):
        # Using external ax but with two channels -> expect warning and a new figure
        ret_fig, ret_ax = tsplot(
            gaze,
            channels=['x_pix', 'y_pix'],
            ax=ax,
        )
    assert ret_ax is not ax
    assert ret_fig is not fig


def test_tsplot_events(gaze):
    gaze.unnest('pixel', output_columns=['x_pix', 'y_pix'])
    fig, ax = tsplot(gaze=gaze, show_events=True)

    assert len(ax.patches) == 2
    assert ax.patches[0].get_facecolor() == to_rgba('tab:blue', alpha=0.5)
    assert ax.patches[1].get_facecolor() == to_rgba('tab:orange', alpha=0.5)

    legend = fig.legend()
    assert [text.get_text() for text in legend.get_texts()] == ['fixation', 'saccade']


@pytest.mark.parametrize(
    ('show_events', 'labels', 'colors'),
    [
        pytest.param(False, [], [], id='disabled'),
        pytest.param([], [], [], id='empty-selection'),
        pytest.param('saccade', ['saccade'], ['tab:orange'], id='single-name'),
        pytest.param(['fixation'], ['fixation'], ['tab:blue'], id='name-list'),
        pytest.param(
            ['saccade', 'fixation', 'saccade'], ['fixation', 'saccade'],
            ['tab:blue', 'tab:orange'], id='repeated-name',
        ),
    ],
)
def test_tsplot_events_selection(gaze, show_events, labels, colors):
    gaze.unnest('pixel', output_columns=['x_pix', 'y_pix'])

    fig, _ = tsplot(gaze=gaze, show_events=show_events)

    for ax in fig.axes:
        assert [patch.get_facecolor() for patch in ax.patches] == [
            to_rgba(color, alpha=0.5) for color in colors
        ]
    assert [label for ax in fig.axes for label in ax.get_legend_handles_labels()[1]] == labels


@pytest.mark.parametrize(
    ('show_events', 'labels', 'warning'),
    [
        pytest.param('blink', [], "no events match 'blink'", id='missing-only'),
        pytest.param(
            ['saccade', 'blink', 'pursuit'], ['saccade'],
            "no events match 'blink', 'pursuit'", id='partial-match',
        ),
    ],
)
def test_tsplot_events_selection_warns_on_unknown_names(gaze, show_events, labels, warning):
    gaze.unnest('pixel', output_columns=['x_pix', 'y_pix'])

    with pytest.warns(UserWarning, match=warning) as captured:
        fig, ax = tsplot(gaze=gaze, show_events=show_events)

    assert captured[0].filename == __file__
    assert len(ax.patches) == len(labels)
    assert [label for axis in fig.axes for label in axis.get_legend_handles_labels()[1]] == labels


def test_tsplot_events_empty_events_frame():
    gaze = Gaze(
        samples=pl.DataFrame({'x': [0.0, 1.0, 2.0], 'y': [3.0, 4.0, 5.0]}),
        events=Events(),
        pixel_columns=['x', 'y'],
    )
    gaze.unnest('pixel', output_columns=['x', 'y'])

    fig, ax = tsplot(gaze=gaze, show_events=True)

    assert isinstance(fig, plt.Figure)
    assert len(ax.patches) == 0


def get_span_bounds(ax):
    assert len(ax.patches) == 1
    patch = ax.patches[0]
    xs = patch.get_path().transformed(patch.get_patch_transform()).vertices[:, 0]
    return xs.min(), xs.max()


def test_tsplot_events_shade_ends_half_an_interval_early_with_events_rate():
    # The inclusive offset 2 at 1000 Hz gives a duration of 3, the shading ends at 2.5.
    gaze = Gaze(
        samples=pl.DataFrame({'x': [0.0, 1.0, 2.0, 3.0], 'y': [3.0, 4.0, 5.0, 6.0]}),
        events=Events(
            name='fixation', onsets=[0], offsets=[2], offsets_inclusive=True, sampling_rate=1000,
        ),
        pixel_columns=['x', 'y'],
    )
    gaze.unnest('pixel', output_columns=['x', 'y'])

    _, ax = tsplot(gaze=gaze, show_events=True)

    assert get_span_bounds(ax) == (0, 2.5)


def test_tsplot_events_shade_ends_half_an_interval_early_with_experiment_rate():
    gaze = Gaze(
        samples=pl.DataFrame({'x': [0.0, 1.0, 2.0], 'y': [3.0, 4.0, 5.0]}),
        events=Events(name='fixation', onsets=[0], durations=[2]),
        experiment=Experiment(sampling_rate=500),
        pixel_columns=['x', 'y'],
    )
    gaze.unnest('pixel', output_columns=['x', 'y'])

    _, ax = tsplot(gaze=gaze, show_events=True)

    assert get_span_bounds(ax) == (0, 1)


def test_tsplot_events_shade_prefers_events_rate_over_experiment_rate():
    gaze = Gaze(
        samples=pl.DataFrame({'x': [0.0, 1.0, 2.0], 'y': [3.0, 4.0, 5.0]}),
        events=Events(name='fixation', onsets=[0], durations=[2], sampling_rate=1000),
        experiment=Experiment(sampling_rate=500),
        pixel_columns=['x', 'y'],
    )
    gaze.unnest('pixel', output_columns=['x', 'y'])

    _, ax = tsplot(gaze=gaze, show_events=True)

    assert get_span_bounds(ax) == (0, 1.5)


def test_tsplot_events_shade_zero_duration_has_no_extent():
    gaze = Gaze(
        samples=pl.DataFrame({'x': [0.0, 1.0, 2.0], 'y': [3.0, 4.0, 5.0]}),
        events=Events(name='fixation', onsets=[1], durations=[0], sampling_rate=1000),
        pixel_columns=['x', 'y'],
    )
    gaze.unnest('pixel', output_columns=['x', 'y'])

    _, ax = tsplot(gaze=gaze, show_events=True)

    assert get_span_bounds(ax) == (1, 1)


def test_tsplot_events_skip_null_duration():
    gaze = Gaze(
        samples=pl.DataFrame({'x': [0.0, 1.0, 2.0], 'y': [3.0, 4.0, 5.0]}),
        events=Events(
            pl.DataFrame(
                {'name': ['fixation', 'fixation'], 'onset': [0, 1], 'duration': [None, 1]},
                schema={'name': pl.String, 'onset': pl.Int64, 'duration': pl.Int64},
            ),
        ),
        pixel_columns=['x', 'y'],
    )
    gaze.unnest('pixel', output_columns=['x', 'y'])

    _, ax = tsplot(gaze=gaze, show_events=True)

    assert len(ax.patches) == 1


def test_tsplot_events_duration_only_frame():
    gaze = Gaze(
        samples=pl.DataFrame({'x': [0.0, 1.0, 2.0], 'y': [3.0, 4.0, 5.0]}),
        events=Events(name='fixation', onsets=[0], durations=[2]),
        pixel_columns=['x', 'y'],
    )
    gaze.unnest('pixel', output_columns=['x', 'y'])

    _, ax = tsplot(gaze=gaze, show_events=True)

    # Without a sampling rate the span shows the full duration.
    assert get_span_bounds(ax) == (0, 2)


@pytest.mark.parametrize(
    ('show_events', 'expected_n_patches'),
    [
        pytest.param(False, 0, id='show_events_false'),
        pytest.param(True, 1, id='show_events_true'),
    ],
)
def test_tsplot_without_time_column_uses_sample_index(show_events, expected_n_patches):
    events = Events(
        pl.DataFrame({'name': ['fixation'], 'onset': [0], 'duration': [2]}),
    )
    gaze = Gaze(
        samples=pl.DataFrame({'x': [0.0, 1.0, 2.0], 'y': [3.0, 4.0, 5.0]}),
        events=events,
        pixel_columns=['x', 'y'],
    )
    gaze.unnest('pixel', output_columns=['x', 'y'])
    assert 'time' not in gaze.samples.columns

    _, ax = tsplot(gaze=gaze, show_events=show_events)

    assert list(ax.get_lines()[0].get_xdata()) == [0, 1, 2]
    assert len(ax.patches) == expected_n_patches


def test_tsplot_numeric_time_column_plotted_as_is(gaze):
    # A numeric time column (possible via direct samples mutation) must be used
    # as the x-axis as is, without any Duration conversion.
    gaze.unnest('pixel', output_columns=['x_pix', 'y_pix'])
    gaze.samples = gaze.samples.with_columns(pl.col('time').dt.total_milliseconds())

    _, ax = tsplot(gaze=gaze, channels=['x_pix'])

    assert list(ax.get_lines()[0].get_xdata()) == gaze.samples['time'].to_list()


def test_tsplot_explicit_duration_channel_converted_to_ms():
    # 'time' is excluded only from the auto-selected channel list; requesting
    # it explicitly must still convert it from Duration like any other
    # Duration-typed channel would be.
    gaze = make_gaze(
        [0.0, 1.5, 2.25], [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], 'duration',
    )
    assert isinstance(gaze.samples.schema['time'], pl.Duration)

    _, ax = tsplot(gaze=gaze, channels=['time'])

    assert list(ax.get_lines()[0].get_ydata()) == [0.0, 1.5, 2.25]


def test_tsplot_events_cycles_colors_beyond_ten_event_names():
    event_names = [f'event_{i:02d}' for i in range(11)]
    events = Events(
        pl.DataFrame(
            {
                'name': event_names,
                'onset': [i * 10 for i in range(11)],
                'duration': [5] * 11,
            },
        ),
    )
    gaze = Gaze(
        samples=pl.DataFrame(
            {'x': [float(i) for i in range(110)], 'y': [float(i) for i in range(110)]},
        ),
        events=events,
        pixel_columns=['x', 'y'],
    )
    gaze.unnest('pixel', output_columns=['x', 'y'])

    _, ax = tsplot(gaze=gaze, show_events=True)

    assert len(ax.patches) == 11
    assert ax.patches[0].get_facecolor() == to_rgba('tab:blue', alpha=0.5)
    # the eleventh event name cycles back to the first palette color
    assert ax.patches[10].get_facecolor() == ax.patches[0].get_facecolor()


def test_tsplot_events_duplicate_event_names_deduplicated_in_legend():
    events = Events(
        pl.DataFrame(
            {
                'name': ['fixation', 'fixation', 'saccade'],
                'onset': [0, 20, 40],
                'duration': [10, 10, 10],
            },
        ),
    )
    gaze = Gaze(
        samples=pl.DataFrame(
            {'x': [float(i) for i in range(60)], 'y': [float(i) for i in range(60)]},
        ),
        events=events,
        pixel_columns=['x', 'y'],
    )
    gaze.unnest('pixel', output_columns=['x', 'y'])

    fig, ax = tsplot(gaze=gaze, show_events=True)

    # one span per event row, but only one legend entry per unique event name
    assert len(ax.patches) == 3
    legend = fig.legend()
    assert [text.get_text() for text in legend.get_texts()] == ['fixation', 'saccade']


def test_tsplot_does_not_plot_time_column_as_channel():
    gaze = Gaze(
        samples=pl.DataFrame(
            {
                'time': [float(i) for i in range(10)],
                'pixel': [[float(i), 2.0 * i] for i in range(10)],
            },
        ),
    )

    fig, _ = tsplot(gaze=gaze)

    assert [ax.get_ylabel() for ax in fig.axes] == ['pixel_x', 'pixel_y']


@pytest.mark.parametrize(
    ('columns', 'channels'),
    [
        pytest.param(['time'], None, id='time_only_numeric_column'),
        pytest.param(['time', 'pixel'], [], id='empty_channels_list'),
    ],
)
def test_tsplot_no_channels_raises(columns, channels):
    gaze = make_gaze([0.0, 1.0], [[0.0, 0.0], [1.0, 1.0]], 'duration')
    gaze.samples = gaze.samples.select(columns)

    with pytest.raises(ValueError, match='tsplot: no channels to plot.'):
        tsplot(gaze=gaze, channels=channels)


@pytest.mark.parametrize('time_dtype', ['numeric', 'duration'])
def test_tsplot_breaks_line_at_gap_from_absent_rows(time_dtype):
    # samples 30..59 are missing as absent rows (tracker gap / drop_nulls())
    times = [float(i) for i in range(100) if not 30 <= i < 60]
    gaze = make_gaze(times, [[t, 2.0 * t] for t in times], time_dtype)

    fig, _ = tsplot(gaze=gaze, channels='pixel')

    # exactly one NaN break at 30.0, right after the last sample before the
    # gap, so matplotlib does not draw a segment across it
    expected_x = [float(i) for i in range(31)] + [float(i) for i in range(60, 100)]
    expected_pixel_x = (
        [float(i) for i in range(30)] + [np.nan] + [float(i) for i in range(60, 100)]
    )
    expected_pixel_y = (
        [2.0 * i for i in range(30)] + [np.nan] + [2.0 * i for i in range(60, 100)]
    )
    xdata, ydata = get_line_data(fig.axes[0])
    np.testing.assert_array_equal(xdata, expected_x)
    np.testing.assert_array_equal(ydata, expected_pixel_x)
    xdata, ydata = get_line_data(fig.axes[1])
    np.testing.assert_array_equal(xdata, expected_x)
    np.testing.assert_array_equal(ydata, expected_pixel_y)


@pytest.mark.parametrize('time_dtype', ['numeric', 'duration'])
def test_tsplot_breaks_line_at_two_gaps(time_dtype):
    times = [0.0, 1.0, 2.0, 6.0, 7.0, 8.0, 15.0, 16.0]
    pixel = [[float(i), 100.0 + i] for i in range(8)]
    gaze = make_gaze(times, pixel, time_dtype)

    fig, _ = tsplot(gaze=gaze, channels='pixel')

    expected_x = [0.0, 1.0, 2.0, 3.0, 6.0, 7.0, 8.0, 9.0, 15.0, 16.0]
    xdata, ydata = get_line_data(fig.axes[0])
    np.testing.assert_array_equal(xdata, expected_x)
    np.testing.assert_array_equal(
        ydata, [0.0, 1.0, 2.0, np.nan, 3.0, 4.0, 5.0, np.nan, 6.0, 7.0],
    )
    xdata, ydata = get_line_data(fig.axes[1])
    np.testing.assert_array_equal(xdata, expected_x)
    np.testing.assert_array_equal(
        ydata, [100.0, 101.0, 102.0, np.nan, 103.0, 104.0, 105.0, np.nan, 106.0, 107.0],
    )


@pytest.mark.parametrize('time_dtype', ['numeric', 'duration'])
@pytest.mark.parametrize(
    ('sampling_rate', 'expected_x', 'expected_y'),
    [
        pytest.param(
            None,
            [0.0, 10.0, 20.0, 40.0, 60.0],
            [0.0, 1.0, 2.0, 3.0, 4.0],
            id='median_step_15ms',
        ),
        pytest.param(
            100.0,
            [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            [0.0, 1.0, 2.0, np.nan, 3.0, np.nan, 4.0],
            id='sampling_rate_100hz',
        ),
    ],
)
def test_tsplot_gap_step_follows_sampling_rate(
        time_dtype, sampling_rate, expected_x, expected_y,
):
    # The median step is 15 ms, but at 100 Hz the nominal step is 10 ms, so the
    # 20 ms steps are gaps only if the sampling rate is known.
    times = [0.0, 10.0, 20.0, 40.0, 60.0]
    pixel = [[float(i), float(i)] for i in range(5)]
    gaze = make_gaze(times, pixel, time_dtype, sampling_rate=sampling_rate)

    _, ax = tsplot(gaze=gaze, channels='pixel')

    xdata, ydata = get_line_data(ax)
    np.testing.assert_array_equal(xdata, expected_x)
    np.testing.assert_array_equal(ydata, expected_y)


@pytest.mark.parametrize('time_dtype', ['numeric', 'duration'])
def test_tsplot_breaks_two_sample_line_with_sampling_rate(time_dtype):
    gaze = make_gaze([0.0, 10.0], [[0.0, 0.0], [1.0, 1.0]], time_dtype, sampling_rate=1000.0)

    _, ax = tsplot(gaze=gaze, channels='pixel')

    xdata, ydata = get_line_data(ax)
    np.testing.assert_array_equal(xdata, [0.0, 1.0, 10.0])
    np.testing.assert_array_equal(ydata, [0.0, np.nan, 1.0])


@pytest.mark.parametrize('time_dtype', ['numeric', 'duration'])
def test_tsplot_gap_factor_none_does_not_break_line(time_dtype):
    times = [0.0, 1.0, 2.0, 10.0, 11.0]
    pixel = [[float(i), float(i)] for i in range(5)]
    gaze = make_gaze(times, pixel, time_dtype, sampling_rate=1000.0)

    _, ax = tsplot(gaze=gaze, channels='pixel', gap_factor=None)

    xdata, ydata = get_line_data(ax)
    np.testing.assert_array_equal(xdata, [0.0, 1.0, 2.0, 10.0, 11.0])
    np.testing.assert_array_equal(ydata, [0.0, 1.0, 2.0, 3.0, 4.0])


@pytest.mark.parametrize('time_dtype', ['numeric', 'duration'])
@pytest.mark.parametrize(
    ('gap_factor', 'expected_x', 'expected_y'),
    [
        pytest.param(
            1.0,
            [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 9.0],
            [0.0, 1.0, 2.0, np.nan, 3.0, 4.0, np.nan, 5.0, 6.0],
            id='1.0',
        ),
        pytest.param(
            2.5,
            [0.0, 1.0, 2.0, 4.0, 5.0, 6.0, 8.0, 9.0],
            [0.0, 1.0, 2.0, 3.0, 4.0, np.nan, 5.0, 6.0],
            id='2.5',
        ),
        pytest.param(
            3.0,
            [0.0, 1.0, 2.0, 4.0, 5.0, 8.0, 9.0],
            [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            id='3.0',
        ),
    ],
)
def test_tsplot_gap_factor_sets_gap_threshold(time_dtype, gap_factor, expected_x, expected_y):
    # steps are 1, 1, 2, 1, 3, 1 ms at a nominal step of 1 ms
    times = [0.0, 1.0, 2.0, 4.0, 5.0, 8.0, 9.0]
    pixel = [[float(i), float(i)] for i in range(7)]
    gaze = make_gaze(times, pixel, time_dtype, sampling_rate=1000.0)

    _, ax = tsplot(gaze=gaze, channels='pixel', gap_factor=gap_factor)

    xdata, ydata = get_line_data(ax)
    np.testing.assert_array_equal(xdata, expected_x)
    np.testing.assert_array_equal(ydata, expected_y)


@pytest.mark.parametrize('gap_factor', [0.5, 0.0, -1.0])
def test_tsplot_gap_factor_below_one_raises(gap_factor):
    gaze = make_gaze([0.0, 1.0], [[0.0, 0.0], [1.0, 1.0]], 'duration')

    with pytest.raises(
        ValueError,
        match=f'gap_factor must be at least 1 or None, got {gap_factor}',
    ):
        tsplot(gaze=gaze, gap_factor=gap_factor)


@pytest.mark.parametrize('time_dtype', ['numeric', 'duration'])
def test_tsplot_keeps_gap_from_null_rows_visible(time_dtype):
    # samples 30..59 present as rows but null -> already NaN, must stay NaN
    pixel = [
        [float(i), 2.0 * i] if not 30 <= i < 60 else None
        for i in range(100)
    ]
    gaze = make_gaze([float(i) for i in range(100)], pixel, time_dtype)

    _, ax = tsplot(gaze=gaze, channels='pixel')

    xdata, ydata = get_line_data(ax)
    assert xdata.shape == (100,)
    np.testing.assert_array_equal(xdata, [float(i) for i in range(100)])
    np.testing.assert_array_equal(np.flatnonzero(np.isnan(ydata)), list(range(30, 60)))


@pytest.mark.parametrize('time_dtype', ['numeric', 'duration'])
def test_tsplot_no_gap_leaves_samples_untouched(time_dtype):
    gaze = make_gaze(
        [float(i) for i in range(50)],
        [[float(i), 2.0 * i] for i in range(50)],
        time_dtype,
    )

    _, ax = tsplot(gaze=gaze, channels='pixel')

    xdata, ydata = get_line_data(ax)
    np.testing.assert_array_equal(xdata, [float(i) for i in range(50)])
    np.testing.assert_array_equal(ydata, [float(i) for i in range(50)])


@pytest.mark.parametrize('time_dtype', ['numeric', 'duration'])
def test_tsplot_constant_time_has_no_positive_step_to_size_a_gap_from(time_dtype):
    # Every step is <= 0, so there is no positive step to compute a gap
    # threshold from; samples must be returned unchanged rather than raising.
    gaze = make_gaze(
        [0.0, 0.0, 0.0], [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], time_dtype,
    )

    _, ax = tsplot(gaze=gaze, channels='pixel')

    xdata, ydata = get_line_data(ax)
    np.testing.assert_array_equal(xdata, [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(ydata, [0.0, 1.0, 2.0])
