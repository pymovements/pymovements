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
"""Test pymovements.plotting.make_screen_axes."""
from __future__ import annotations

import re

import matplotlib.pyplot as plt
import pytest

from pymovements.plotting import make_screen_axes


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


def test_make_screen_axes_returns_figure_and_axes():
    fig, ax = make_screen_axes(1280, 1024)

    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, plt.Axes)
    assert ax.get_figure() is fig


def test_make_screen_axes_upper_left_limits_and_aspect():
    _, ax = make_screen_axes(1280, 1024)

    assert ax.get_xlim() == (0, 1280)
    assert ax.get_ylim() == (1024, 0)
    assert ax.get_aspect() == 1


def test_make_screen_axes_center_limits_and_aspect():
    _, ax = make_screen_axes(1280, 1024, origin='center')

    assert ax.get_xlim() == (-640, 640)
    assert ax.get_ylim() == (512, -512)
    assert ax.get_aspect() == 1


@pytest.mark.parametrize('origin', ['upper left', 'center'])
def test_make_screen_axes_y_increases_downward(origin):
    """Both supported origins keep screen y increasing downward."""
    _, ax = make_screen_axes(1280, 1024, origin=origin)

    bottom, top = ax.get_ylim()
    assert bottom > top


@pytest.mark.parametrize(
    ('width_px', 'height_px', 'expected_message'),
    [
        pytest.param(
            None, None,
            'screen width and height must be set, got width_px=None and height_px=None.',
            id='both_none',
        ),
        pytest.param(
            None, 1024,
            'screen width and height must be set, got width_px=None and height_px=1024.',
            id='width_none',
        ),
        pytest.param(
            1280, None,
            'screen width and height must be set, got width_px=1280 and height_px=None.',
            id='height_none',
        ),
        pytest.param(
            0, 1024,
            'screen width and height must be positive, got width_px=0 and height_px=1024.',
            id='width_zero',
        ),
        pytest.param(
            1280, 0,
            'screen width and height must be positive, got width_px=1280 and height_px=0.',
            id='height_zero',
        ),
        pytest.param(
            -1280, 1024,
            'screen width and height must be positive, got width_px=-1280 and height_px=1024.',
            id='width_negative',
        ),
        pytest.param(
            1280, -1024,
            'screen width and height must be positive, got width_px=1280 and height_px=-1024.',
            id='height_negative',
        ),
    ],
)
def test_make_screen_axes_invalid_resolution_raises(width_px, height_px, expected_message):
    with pytest.raises(ValueError, match=re.escape(expected_message)):
        make_screen_axes(width_px, height_px)


@pytest.mark.parametrize(
    'origin',
    [
        pytest.param(None, id='none'),
        pytest.param('lower left', id='lower_left'),
        pytest.param('upper right', id='upper_right'),
        pytest.param('', id='empty'),
    ],
)
def test_make_screen_axes_unsupported_origin_raises(origin):
    with pytest.raises(ValueError, match='screen origin must be one of'):
        make_screen_axes(1280, 1024, origin=origin)


def test_make_screen_axes_reuses_passed_axes():
    fig, ax = plt.subplots()

    returned_fig, returned_ax = make_screen_axes(1280, 1024, ax=ax)

    assert returned_ax is ax
    assert returned_fig is fig


def test_make_screen_axes_draws_no_content():
    """The axes frame is the only boundary; make_screen_axes() draws nothing itself."""
    _, ax = make_screen_axes(1280, 1024)

    assert len(ax.lines) == 0
    assert len(ax.patches) == 0
    assert len(ax.images) == 0
    assert len(ax.collections) == 0
