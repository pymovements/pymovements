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
"""Generate synthetic gaze signals with piecewise linear transitions."""
from __future__ import annotations

from math import ceil
from math import hypot
from math import ulp

import numpy as np

from pymovements.synthetic.step_function import step_function


def trapezoid(
        length: int,
        steps: list[int],
        values: list[float | tuple[float, ...]],
        gradients: list[float],
        start_value: float | tuple[float, ...] = 0,
) -> np.ndarray:
    """Create a synthetic gaze signal with a constant gradient toward each target.

    The signal holds its initial value until the first step. At each step index it
    starts moving toward the target and then holds the target until the next step.
    The last increment may be shorter so the signal stops at the target.

    Parameters
    ----------
    length: int
        Number of samples in the output signal.
    steps: list[int]
        Strictly increasing sample indices where the transitions start.
    values: list[float | tuple[float, ...]]
        Target position of each step. Use scalars for one channel and same-length
        tuples for multiple channels.
    gradients: list[float]
        Positive change in position per sample for each step. The target determines
        the direction. For multiple channels this is the Euclidean speed along the
        straight line to the target.
    start_value: float | tuple[float, ...]
        Position before the first step. A scalar sets the same value in every
        channel. (default: 0)

    Returns
    -------
    np.ndarray
        Positions at successive samples.

    Raises
    ------
    ValueError
        If the steps, targets, or gradients are invalid, or a transition cannot
        reach the target before the next step or the end of the signal.

    Examples
    --------
    >>> trapezoid(length=10, steps=[2, 6], values=[6., 0.], gradients=[2., 3.])
    array([0., 0., 2., 4., 6., 6., 3., 0., 0., 0.])
    """
    if not steps:
        raise ValueError('at least one step is required')
    if len(gradients) != len(steps):
        raise ValueError('provide one gradient per step')
    ends = [*steps[1:], length]
    if any(not 0 <= step < end for step, end in zip(steps, ends, strict=True)):
        raise ValueError('steps must be strictly increasing and within the signal')

    signal = step_function(length, steps, values, start_value)
    for step, end, gradient in zip(steps, ends, gradients, strict=True):
        if not np.isfinite(gradient) or gradient <= 0:
            raise ValueError('gradients must be positive and finite')

        previous = signal[step - 1] if step else np.broadcast_to(start_value, signal[:1].shape)[0]
        displacement = signal[step] - previous
        distance = hypot(*np.atleast_1d(displacement))
        if not np.isfinite(distance):
            raise ValueError('position values must be finite')

        samples_to_target = distance / float(gradient)
        available_samples = end - step
        if samples_to_target > available_samples:
            # Position subtraction and division can move an exact fit above the sample boundary.
            if samples_to_target - available_samples > 2 * ulp(available_samples):
                raise ValueError(
                    f'transition at index {step} cannot reach its target within its step',
                )
            samples_to_target = float(available_samples)
        if samples_to_target <= 1:
            continue

        # The step signal already has the target at the sample where the transition ends.
        ramp_length = ceil(samples_to_target) - 1
        progress = np.arange(1, ramp_length + 1) / samples_to_target
        signal[step:step + ramp_length] = previous + np.multiply.outer(progress, displacement)

    return signal
