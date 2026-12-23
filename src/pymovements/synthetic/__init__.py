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
"""Provides functionality for generating synthetic eye gaze data."""
from pymovements.synthetic.bridge_gaps import bridge_gaps
from pymovements.synthetic.capabilities import SampleGeneratorCapabilities
from pymovements.synthetic.capabilities import SignalRepresentation
from pymovements.synthetic.generate import generate_events
from pymovements.synthetic.generate import generate_samples
from pymovements.synthetic.generator import EventGenerator
from pymovements.synthetic.generator import SampleGenerator
from pymovements.synthetic.generators import GANSampleGenerator
from pymovements.synthetic.generators import GeometricalSampleGenerator
from pymovements.synthetic.generators import StatisticalSampleGenerator
from pymovements.synthetic.registry import EventGeneratorRegistry
from pymovements.synthetic.registry import register_generator
from pymovements.synthetic.registry import SampleGeneratorRegistry
from pymovements.synthetic.step_function import step_function
from pymovements.synthetic.trapezoid import trapezoid
from pymovements.synthetic.validation import InputContractError
from pymovements.synthetic.validation import OutputContractError
from pymovements.synthetic.value_range import Range


__all__ = [
    'EventGenerator',
    'SampleGenerator',
    'SampleGeneratorCapabilities',
    'SignalRepresentation',
    'InputContractError',
    'OutputContractError',
    'EventGeneratorRegistry',
    'SampleGeneratorRegistry',
    'Range',
    'GANSampleGenerator',
    'GeometricalSampleGenerator',
    'StatisticalSampleGenerator',
    'register_generator',
    'generate_events',
    'generate_samples',
    'bridge_gaps',
    'step_function',
    'trapezoid',
]
