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
"""Test the checks of a call against the capabilities a sample generator declares."""
import polars as pl
import pytest

from pymovements import Events
from pymovements.synthetic import GANSampleGenerator
from pymovements.synthetic import GeometricalSampleGenerator
from pymovements.synthetic import InputContractError
from pymovements.synthetic import StatisticalSampleGenerator

pytestmark = pytest.mark.filterwarnings(
    'ignore:Synthetic gaze generation is experimental:pymovements.ExperimentalWarning',
)


def test_input_contract_error_is_a_value_error():
    assert issubclass(InputContractError, ValueError)


@pytest.mark.parametrize(
    ('frame', 'trial_columns', 'msg_substrings'),
    [
        pytest.param(
            {'name': ['fixation', 'blink'], 'onset': [0, 100], 'duration': [100, 50]},
            None,
            ("['blink']", 'cannot be rendered', "['fixation', 'saccade']"),
            id='undeclared_event_type',
        ),
        pytest.param(
            {'name': ['fixation', 'fixation'], 'onset': [0, 100], 'duration': [100, None]},
            None,
            ('fixation', '100.0 ms', 'no known duration', 'set its duration or drop it'),
            id='null_duration',
        ),
        pytest.param(
            {'name': ['fixation', 'saccade'], 'onset': [0, 100], 'duration': [100, -10]},
            None,
            ('saccade', '100.0 ms', 'negative duration of -10.0 ms'),
            id='negative_duration',
        ),
        pytest.param(
            {
                'name': ['fixation', 'fixation', 'saccade'],
                'onset': [0, 0, 0],
                'duration': [100, 0, 0],
                'trial': [1, 2, 2],
            },
            ['trial'],
            ("{'trial': 2}", 'duration of zero', 'drop the trial'),
            id='trial_of_only_zero_durations',
        ),
        pytest.param(
            {'name': ['fixation', 'saccade'], 'onset': [0, 0], 'duration': [0, 0]},
            None,
            ('all events have a duration of zero',),
            id='only_zero_durations',
        ),
        pytest.param(
            {'name': ['fixation'], 'onset': [0], 'duration': [100], 'pixel': [1]},
            ['pixel'],
            ("['pixel']", 'Gaze columns', 'rename them'),
            id='trial_column_named_like_a_gaze_column',
        ),
        pytest.param(
            {'name': ['fixation', 'saccade'], 'onset': [0, None], 'duration': [100, 30]},
            None,
            ('saccade', 'no known onset', 'set its onset or drop it'),
            id='null_onset',
        ),
        pytest.param(
            {'name': ['fixation', 'saccade'], 'onset': [0, 50], 'duration': [100, 50]},
            None,
            ('overlap', 'saccade', '50.0 ms', '100.0 ms'),
            id='overlapping_events',
        ),
        pytest.param(
            {'name': ['fixation', 'fixation'], 'onset': [0, 150], 'duration': [100, 100]},
            None,
            ('gap', '100.0 ms', '150.0 ms', 'bridge_gaps'),
            id='gap_without_declared_gaps',
        ),
    ],
)
def test_declared_generator_rejects_events_before_generating(
        declared_sample_generator, frame, trial_columns, msg_substrings,
):
    class NeverGenerates(declared_sample_generator):
        def _generate(self, *, rng, events):  # pylint: disable=arguments-differ
            raise AssertionError('the events reached _generate')

    events = Events(pl.DataFrame(frame), trial_columns=trial_columns)

    with pytest.raises(InputContractError) as excinfo:
        NeverGenerates(sampling_rate=1000.0).generate(events=events, seed=42)

    msg, = excinfo.value.args
    assert msg.startswith("generator 'test_declared': ")
    for msg_substring in msg_substrings:
        assert msg_substring in msg


def test_declared_generator_rejects_empty_events(declared_sample_generator):
    events = Events(name=[], onsets=[], offsets=[], time_unit='ms')

    with pytest.raises(InputContractError) as excinfo:
        declared_sample_generator(sampling_rate=1000.0).generate(events=events, seed=42)

    msg, = excinfo.value.args
    assert msg.startswith("generator 'test_declared': ")
    assert 'events are empty' in msg


def test_declared_generator_rejects_events_of_another_type(declared_sample_generator):
    events = pl.DataFrame({'name': ['fixation'], 'onset': [0], 'duration': [100]})

    with pytest.raises(TypeError) as excinfo:
        declared_sample_generator(sampling_rate=1000.0).generate(events=events, seed=42)

    msg, = excinfo.value.args
    assert msg.startswith("generator 'test_declared': ")
    for msg_substring in ('Events', 'DataFrame'):
        assert msg_substring in msg


def test_declared_generator_reads_overlaps_without_events_of_zero_duration(
        declared_sample_generator,
):
    """An event of zero duration inside another selects no samples, so it overlaps nothing."""
    events = Events(
        pl.DataFrame({
            'name': ['fixation', 'saccade', 'fixation'],
            'onset': [0, 50, 100],
            'duration': [100, 0, 100],
        }),
    )

    gaze = declared_sample_generator(sampling_rate=1000.0).generate(events=events, seed=42)

    assert gaze.samples.height == 30
    assert gaze.events.frame.equals(events.frame)


def test_undeclared_generator_receives_the_events_unchecked(noise_sample_generator):
    events = Events(
        pl.DataFrame({'name': ['blink', 'fixation'], 'onset': [0, 50], 'duration': [100, 100]}),
    )

    gaze = noise_sample_generator(sampling_rate=1000.0).generate(events=events, seed=42)

    assert gaze.samples.height == 20


@pytest.mark.parametrize(
    'generator_class',
    [
        pytest.param(StatisticalSampleGenerator, id='statistical'),
        pytest.param(GeometricalSampleGenerator, id='geometrical'),
        pytest.param(GANSampleGenerator, id='gan'),
    ],
)
def test_generator_rejects_events_with_an_input_contract_error(generator_class):
    events = Events(
        pl.DataFrame({
            'name': ['fixation', 'fixation'],
            'onset': [0, 50],
            'duration': [100, 100],
            'location': [[0.0, 0.0], [1.0, 1.0]],
        }),
    )

    with pytest.raises(InputContractError) as excinfo:
        generator_class(sampling_rate=1000.0).generate(events=events, seed=42)

    msg, = excinfo.value.args
    assert msg.startswith(f"generator '{generator_class.name}': ")
    assert 'overlap' in msg


def test_undeclared_sampling_rate_raises_input_contract_error():
    with pytest.raises(InputContractError) as excinfo:
        GANSampleGenerator(sampling_rate=500.0)

    msg, = excinfo.value.args
    assert msg.startswith("generator 'gan': ")
    for msg_substring in ('sampling_rate', '[1000.0]', '500.0'):
        assert msg_substring in msg
