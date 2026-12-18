# Copyright (c) 2026 The pymovements Project Authors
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
"""Test synthetic gaze signals with constant-velocity transitions."""
import numpy as np
import pytest

import pymovements as pm


def test_trapezoid_asymmetric_gradients():
    signal = pm.synthetic.trapezoid(length=12, steps=[2, 8], values=[6., 0.], gradients=[2., 3.])

    np.testing.assert_allclose(signal, [0., 0., 2., 4., 6., 6., 6., 6., 3., 0., 0., 0.])
    np.testing.assert_allclose(np.diff(signal), [0., 2., 2., 2., 0., 0., 0., -3., -3., 0., 0.])


@pytest.mark.parametrize('start_value', [0., (0., 0.)])
def test_trapezoid_multichannel_without_plateau(start_value):
    signal = pm.synthetic.trapezoid(
        length=4,
        steps=[0, 2],
        values=[(2., 4.), (0., 2.)],
        gradients=[np.sqrt(5.), np.sqrt(2.)],
        start_value=start_value,
    )

    np.testing.assert_allclose(signal, [(1., 2.), (2., 4.), (1., 3.), (0., 2.)])
    velocities = np.diff(signal, axis=0, prepend=[[0., 0.]])
    expected_speeds = [np.sqrt(5.), np.sqrt(5.), np.sqrt(2.), np.sqrt(2.)]
    np.testing.assert_allclose(np.linalg.norm(velocities, axis=1), expected_speeds)


def test_trapezoid_clamps_last_increment_to_target():
    signal = pm.synthetic.trapezoid(length=5, steps=[0], values=[4.], gradients=[1.5])

    np.testing.assert_allclose(signal, [1.5, 3., 4., 4., 4.])


def test_trapezoid_decimal_gradient_exact_fit():
    signal = pm.synthetic.trapezoid(
        length=3,
        steps=[0],
        values=[0.4],
        gradients=[0.1],
        start_value=0.1,
    )

    np.testing.assert_allclose(signal, [0.2, 0.3, 0.4])
    assert signal[-1] == 0.4


def test_trapezoid_decimal_gradient_just_too_short():
    with pytest.raises(ValueError, match='within its step'):
        pm.synthetic.trapezoid(
            length=3, steps=[0], values=[0.4], gradients=[0.1 - 1e-12], start_value=0.1,
        )


def test_trapezoid_small_gradient():
    signal = pm.synthetic.trapezoid(length=4, steps=[0], values=[3e-200], gradients=[1e-200])

    np.testing.assert_allclose(signal / 1e-200, [1., 2., 3., 3.])


def test_trapezoid_reaches_already_equal_or_close_targets_in_one_sample():
    signal = pm.synthetic.trapezoid(
        length=4,
        steps=[1, 2],
        values=[(1., 2.), (2., 2.)],
        gradients=[0.5, 5.],
        start_value=(1., 2.),
    )

    np.testing.assert_allclose(signal, [(1., 2.), (1., 2.), (2., 2.), (2., 2.)])


@pytest.mark.parametrize(
    ('steps', 'values', 'gradients', 'match'),
    [
        pytest.param([], [], [], 'at least one step', id='empty'),
        pytest.param([2], [2.], [], 'one gradient per step', id='count'),
        pytest.param([-1], [2.], [1.], 'strictly increasing', id='negative-step'),
        pytest.param([5], [2.], [1.], 'strictly increasing', id='step-after-signal'),
        pytest.param([2, 2], [2., 3.], [1., 1.], 'strictly increasing', id='duplicate-step'),
        pytest.param([3, 2], [2., 3.], [1., 1.], 'strictly increasing', id='unsorted-steps'),
        pytest.param([2], [2.], [0.], 'positive and finite', id='zero-gradient'),
        pytest.param([2], [2.], [-1.], 'positive and finite', id='negative-gradient'),
        pytest.param([2], [2.], [np.inf], 'positive and finite', id='infinite-gradient'),
        pytest.param([2], [2.], [np.nan], 'positive and finite', id='nan-gradient'),
        pytest.param([2], [np.nan], [1.], 'values must be finite', id='nan-target'),
        pytest.param([1, 2], [2., 3.], [1., 1.], 'within its step', id='overlapping-transitions'),
        pytest.param([4], [2.], [1.], 'within its step', id='transition-after-signal'),
    ],
)
def test_trapezoid_rejects_invalid_steps(steps, values, gradients, match):
    with pytest.raises(ValueError, match=match):
        pm.synthetic.trapezoid(length=5, steps=steps, values=values, gradients=gradients)
