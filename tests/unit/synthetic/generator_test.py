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
"""Test the event and sample generator base classes."""
import dataclasses
import inspect
import json
import math
from types import new_class
from typing import Annotated
from typing import ClassVar

import numpy as np
import pytest
import yaml
from polars.testing import assert_frame_equal

import pymovements as pm
from pymovements import __version__
from pymovements import Events
from pymovements import Experiment
from pymovements import ExperimentalWarning
from pymovements import Gaze
from pymovements.synthetic import EventGenerator
from pymovements.synthetic import OutputContractError
from pymovements.synthetic import register_generator
from pymovements.synthetic import SampleGenerator
from pymovements.synthetic import SampleGeneratorCapabilities
from pymovements.synthetic import SignalRepresentation

pytestmark = pytest.mark.filterwarnings(
    'ignore:Synthetic gaze generation is experimental:pymovements.ExperimentalWarning',
)


@pytest.mark.parametrize(
    'base_class',
    [
        pytest.param(EventGenerator, id='event_generator'),
        pytest.param(SampleGenerator, id='sample_generator'),
    ],
)
def test_base_class_is_abstract(base_class):
    with pytest.raises(TypeError) as excinfo:
        base_class()

    msg, = excinfo.value.args
    for msg_substring in ('abstract', base_class.__name__, '_generate'):
        assert msg_substring in msg


def test_sample_generator_returns_gaze(noise_sample_generator):
    gaze = noise_sample_generator(sampling_rate=1000.0).generate(seed=42)

    assert isinstance(gaze, Gaze)
    assert gaze.samples.height == 10
    assert 'position' in gaze.samples.columns


def test_event_generator_returns_events(uniform_event_generator):
    events = uniform_event_generator().generate(duration=1.0, seed=42)

    assert isinstance(events, Events)
    assert (events.frame['onset'] + events.frame['duration']).dt.total_milliseconds().max() == 1000


#: Each level's toy generator fixture, the hyperparameters and the run parameters it needs.
LEVELS = [
    pytest.param('noise_sample_generator', {'sampling_rate': 1000.0}, {}, id='samples'),
    pytest.param('uniform_event_generator', {}, {'duration': 2.0}, id='events'),
]


@pytest.mark.parametrize(
    ('generator', 'init', 'run', 'frame'),
    [
        pytest.param(
            'noise_sample_generator', {'sampling_rate': 1000.0}, {}, 'samples', id='samples',
        ),
        pytest.param('uniform_event_generator', {}, {'duration': 2.0}, 'frame', id='events'),
    ],
)
@pytest.mark.parametrize(
    ('first_seed', 'second_seed', 'expected_equal'),
    [
        pytest.param(42, 42, True, id='same_seed_generates_identically'),
        pytest.param(42, 7, False, id='different_seed_generates_differently'),
    ],
)
def test_generator_is_seeded(
        request, generator, init, run, frame, first_seed, second_seed, expected_equal,
):
    generator = request.getfixturevalue(generator)(**init)

    first = getattr(generator.generate(seed=first_seed, **run), frame)
    second = getattr(generator.generate(seed=second_seed, **run), frame)

    assert first.equals(second) == expected_equal


def test_drawn_seed_reproduces_the_run(noise_sample_generator):
    generator = noise_sample_generator(sampling_rate=1000.0)

    unseeded = generator.generate()
    replayed = generator.generate(seed=unseeded.metadata['synthetic']['seed'])

    assert_frame_equal(unseeded.samples, replayed.samples)


def test_sample_generator_attaches_a_copy_of_the_events(noise_sample_generator, fixations):
    gaze = noise_sample_generator(sampling_rate=1000.0).generate(events=fixations, seed=42)

    assert_frame_equal(gaze.events.frame, fixations.frame)
    assert gaze.events is not fixations


def test_sample_generator_conditions_on_the_attached_copy(noise_sample_generator, fixations):
    """A generator that changes its input changes neither the caller's events nor the match."""
    class MutatingGenerator(noise_sample_generator):
        def _generate(self, *, rng, events=None):
            events.frame = events.frame.head(1)
            return super()._generate(rng=rng, events=events)

    gaze = MutatingGenerator(sampling_rate=1000.0).generate(events=fixations, seed=42)

    assert fixations.frame.height == 2
    assert gaze.events.frame.height == 1
    assert gaze.samples.height == 10


@pytest.mark.parametrize(
    ('sampling_rate', 'seed'),
    [
        pytest.param(np.int64(500), 42, id='numpy_integer_sampling_rate'),
        pytest.param(np.float64(500.0), 42, id='numpy_float_sampling_rate'),
        pytest.param(500.0, np.int64(42), id='numpy_integer_seed'),
        pytest.param(500.0, np.uint32(42), id='numpy_unsigned_seed'),
    ],
)
def test_sample_generator_accepts_numpy_numbers(noise_sample_generator, sampling_rate, seed):
    """The checks accept numpy numbers and record them as plain Python numbers."""
    gaze = noise_sample_generator(sampling_rate=sampling_rate).generate(seed=seed)

    record = gaze.metadata['synthetic']
    assert gaze.experiment.sampling_rate == 500.0
    assert not isinstance(record['hyperparameters']['sampling_rate'], np.generic)
    assert not isinstance(record['seed'], np.generic)
    assert record['seed'] == 42


def test_sample_generator_attaches_an_experiment_with_the_sampling_rate(noise_sample_generator):
    gaze = noise_sample_generator(sampling_rate=500.0).generate(seed=42)

    assert gaze.experiment.sampling_rate == 500.0


@pytest.mark.parametrize(
    'experiment',
    [
        pytest.param(Experiment(screen_width_px=1280, screen_height_px=1024), id='without_rate'),
        pytest.param(
            Experiment(screen_width_px=1280, screen_height_px=1024, sampling_rate=500.0),
            id='with_same_rate',
        ),
    ],
)
def test_sample_generator_keeps_the_experiment_of_its_own_samples(
        noise_sample_generator, experiment,
):
    """A generator that knows its screen attaches it; the base fills in the sampling rate."""
    class ScreenGenerator(noise_sample_generator):
        def _generate(self, *, rng, events=None):
            gaze = super()._generate(rng=rng, events=events)
            gaze.experiment = experiment
            return gaze

    gaze = ScreenGenerator(sampling_rate=500.0).generate(seed=42)

    assert gaze.experiment is experiment
    assert gaze.experiment.screen.width_px == 1280
    assert gaze.experiment.sampling_rate == 500.0


def test_sample_generator_rejects_samples_with_another_sampling_rate(noise_sample_generator):
    class OtherRateGenerator(noise_sample_generator):
        def _generate(self, *, rng, events=None):
            gaze = super()._generate(rng=rng, events=events)
            gaze.experiment = Experiment(sampling_rate=250.0)
            return gaze

    with pytest.raises(OutputContractError) as excinfo:
        OtherRateGenerator(sampling_rate=500.0).generate(seed=42)

    msg, = excinfo.value.args
    for msg_substring in ('OtherRateGenerator', '250.0', '500.0'):
        assert msg_substring in msg


def test_sample_generator_keeps_metadata_of_its_own(noise_sample_generator):
    class MetadataGenerator(noise_sample_generator):
        def _generate(self, *, rng, events=None):
            gaze = super()._generate(rng=rng, events=events)
            gaze.metadata = {'note': 'kept'}
            return gaze

    gaze = MetadataGenerator(sampling_rate=1000.0).generate(seed=42)

    assert gaze.metadata['note'] == 'kept'
    assert 'synthetic' in gaze.metadata


@pytest.fixture(name='fixed_rate_generator')
def fixture_fixed_rate_generator(noise_sample_generator):
    """Return a toy generator bound to 250 Hz, the shape the SampleGenerator docstring gives."""
    class FixedRateGenerator(noise_sample_generator):
        capabilities = SampleGeneratorCapabilities(
            representation=SignalRepresentation.POSITION,
            event_types=frozenset({'fixation'}),
            sampling_rates=frozenset({250.0}),
        )

        sampling_rate: float = 250.0

    return FixedRateGenerator


def test_sample_generator_bound_to_one_sampling_rate_redefines_the_field(
        fixed_rate_generator, fixations,
):
    gaze = fixed_rate_generator().generate(events=fixations, seed=42)

    assert gaze.experiment.sampling_rate == 250.0
    assert gaze.metadata['synthetic']['hyperparameters'] == {'sampling_rate': 250.0, 'scale': 1.0}


def test_sample_generator_bound_to_one_sampling_rate_rejects_another(fixed_rate_generator):
    with pytest.raises(ValueError) as excinfo:
        fixed_rate_generator(sampling_rate=500.0)

    msg, = excinfo.value.args
    assert msg.startswith("generator 'test_noise': ")
    for msg_substring in ('sampling_rate', '[250.0]', '500.0'):
        assert msg_substring in msg


@pytest.mark.parametrize(
    ('sampling_rates', 'sampling_rate'),
    [
        pytest.param(None, 333.0, id='any_rate'),
        pytest.param(frozenset({250.0, 500.0}), 500.0, id='one_of_two_rates'),
        pytest.param(frozenset({1000.0}), np.int64(1000), id='numpy_rate'),
    ],
)
def test_sample_generator_accepts_a_declared_sampling_rate(
        noise_sample_generator, fixations, sampling_rates, sampling_rate,
):
    class DeclaredRateGenerator(noise_sample_generator):
        capabilities = SampleGeneratorCapabilities(
            representation=SignalRepresentation.POSITION,
            event_types=frozenset({'fixation'}),
            sampling_rates=sampling_rates,
        )

    gaze = DeclaredRateGenerator(sampling_rate=sampling_rate).generate(events=fixations, seed=42)

    assert gaze.experiment.sampling_rate == float(sampling_rate)


@pytest.mark.parametrize(
    ('sampling_rates', 'sampling_rate', 'msg_substrings'),
    [
        pytest.param(
            frozenset({250.0, 500.0}), 1000.0,
            ('sampling_rate', '[250.0, 500.0]', '1000.0'),
            id='rate_outside_two_rates',
        ),
        pytest.param(
            frozenset({1000.0}), 999.9,
            ('sampling_rate', '[1000.0]', '999.9'),
            id='rate_near_the_declared_one',
        ),
    ],
)
def test_sample_generator_rejects_an_undeclared_sampling_rate(
        noise_sample_generator, sampling_rates, sampling_rate, msg_substrings,
):
    class DeclaredRateGenerator(noise_sample_generator):
        capabilities = SampleGeneratorCapabilities(
            representation=SignalRepresentation.POSITION,
            event_types=frozenset({'fixation'}),
            sampling_rates=sampling_rates,
        )

    with pytest.raises(ValueError) as excinfo:
        DeclaredRateGenerator(sampling_rate=sampling_rate)

    msg, = excinfo.value.args
    assert msg.startswith("generator 'test_noise': ")
    for msg_substring in msg_substrings:
        assert msg_substring in msg


def test_sample_generator_declares_no_capabilities():
    assert SampleGenerator.capabilities is None


def test_sample_generator_bound_to_one_sampling_rate_keeps_the_field_keyword_only(
        fixed_rate_generator,
):
    parameter = inspect.signature(fixed_rate_generator).parameters['sampling_rate']

    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY


def test_sample_generator_requires_a_sampling_rate(noise_sample_generator):
    with pytest.raises(TypeError, match='sampling_rate'):
        noise_sample_generator()


@pytest.mark.parametrize(
    ('sampling_rate', 'exception', 'msg_substrings'),
    [
        pytest.param(
            0.0, ValueError, ('sampling_rate', 'greater than zero'),
            id='zero_sampling_rate_raises_value_error',
        ),
        pytest.param(
            math.nan, ValueError, ('sampling_rate', 'finite', 'nan'),
            id='nan_sampling_rate_raises_value_error',
        ),
        pytest.param(
            math.inf, ValueError, ('sampling_rate', 'finite', 'inf'),
            id='infinite_sampling_rate_raises_value_error',
        ),
        pytest.param(
            '1000', TypeError, ('sampling_rate', 'number', 'str'),
            id='string_sampling_rate_raises_type_error',
        ),
        pytest.param(
            True, TypeError, ('sampling_rate', 'number', 'bool'),
            id='bool_sampling_rate_raises_type_error',
        ),
    ],
)
def test_sample_generator_rejects_sampling_rate(
        noise_sample_generator, sampling_rate, exception, msg_substrings,
):
    with pytest.raises(exception) as excinfo:
        noise_sample_generator(sampling_rate=sampling_rate)

    msg, = excinfo.value.args
    for msg_substring in msg_substrings:
        assert msg_substring in msg


@pytest.mark.parametrize(('generator', 'init', 'run'), LEVELS)
@pytest.mark.parametrize(
    ('seed', 'exception', 'msg_substrings'),
    [
        pytest.param(-1, ValueError, ('seed', 'negative'), id='negative_seed_raises_value_error'),
        pytest.param(
            4.2, TypeError, ('seed', 'integer', 'float'), id='float_seed_raises_type_error',
        ),
    ],
)
def test_generator_raises_error_on_seed(
        request, generator, init, run, seed, exception, msg_substrings,
):
    generator = request.getfixturevalue(generator)(**init)

    with pytest.raises(exception) as excinfo:
        generator.generate(seed=seed, **run)

    msg, = excinfo.value.args
    for msg_substring in msg_substrings:
        assert msg_substring in msg


@pytest.mark.parametrize(
    ('generator', 'init', 'run', 'msg_substrings'),
    [
        pytest.param(
            'noise_sample_generator',
            {'sampling_rate': 1000.0},
            {'evnets': None},
            ('NoiseSampleGenerator.generate()', 'unknown', "'evnets'", "'events'"),
            id='misspelled_sample_run_parameter',
        ),
        pytest.param(
            'uniform_event_generator',
            {},
            {'duration': 1.0, 'duraton': 2.0},
            ('UniformEventGenerator.generate()', 'unknown', "'duraton'", "'duration'"),
            id='misspelled_event_run_parameter',
        ),
    ],
)
def test_generator_rejects_unknown_run_parameters(request, generator, init, run, msg_substrings):
    generator = request.getfixturevalue(generator)(**init)

    with pytest.raises(TypeError) as excinfo:
        generator.generate(**run)

    msg, = excinfo.value.args
    for msg_substring in msg_substrings:
        assert msg_substring in msg


def test_generator_with_var_keyword_accepts_any_run_parameter(uniform_event_generator):
    """A ``_generate`` with ``**kwargs`` declares no run parameters, so every key passes."""
    class OpenGenerator(uniform_event_generator):
        def _generate(self, *, rng, duration=1.0, **options):  # pylint: disable=unused-argument
            return super()._generate(rng=rng, duration=duration)

    events = OpenGenerator().generate(seed=42, flavour='plain')

    assert events.metadata['synthetic']['run'] == {'duration': 1.0, 'flavour': 'plain'}


@pytest.mark.parametrize(('generator', 'init', 'run'), LEVELS)
def test_generate_warns_that_it_is_experimental(request, generator, init, run):
    generator = request.getfixturevalue(generator)(**init)

    with pytest.warns(ExperimentalWarning, match='Synthetic gaze generation is experimental'):
        generator.generate(**run)


@pytest.mark.parametrize(('generator', 'init', 'run'), LEVELS)
def test_generate_warns_at_its_caller(request, generator, init, run):
    generator = request.getfixturevalue(generator)(**init)

    with pytest.warns(ExperimentalWarning) as record:
        generator.generate(**run)

    assert record[0].filename == __file__


def test_to_dict_returns_the_dataclass_fields(uniform_event_generator):
    generator = uniform_event_generator(min_duration=50.0)

    assert generator.to_dict() == {'min_duration': 50.0, 'max_duration': 300.0}


def test_to_dict_leaves_out_fields_without_init(noise_sample_generator):
    class WeightedGenerator(noise_sample_generator):
        weights_path: str = 'weights.npz'
        weights: list[float] = dataclasses.field(  # pylint: disable=invalid-field-call
            init=False, default_factory=lambda: [0.1, 0.2],
        )

    generator = WeightedGenerator(sampling_rate=1000.0)

    assert generator.to_dict() == {
        'sampling_rate': 1000.0, 'scale': 1.0, 'weights_path': 'weights.npz',
    }


@pytest.mark.parametrize(
    ('generator', 'init'),
    [
        pytest.param(
            'noise_sample_generator', {'sampling_rate': 500.0, 'scale': 2.0}, id='samples',
        ),
        pytest.param('uniform_event_generator', {'max_duration': 200.0}, id='events'),
        pytest.param(
            'ranged_noise_sample_generator',
            {'sampling_rate': 500.0, 'shift': (2.0, 3.0)},
            id='normalised_range',
        ),
    ],
)
def test_to_dict_rebuilds_an_equal_generator(request, generator, init):
    generator = request.getfixturevalue(generator)(**init)

    assert type(generator)(**generator.to_dict()) == generator


class _NeverGenerates(EventGenerator):
    """Fails if it gets to synthesize, so a rejection is shown to happen before ``_generate``."""

    def _generate(self, **run):
        raise AssertionError('_generate must not run for a generator that is rejected')


class _UnnamedGenerator(_NeverGenerates):
    pass


class _EmptyNameGenerator(_NeverGenerates):
    name = ''


class _AnnotatedNameGenerator(_NeverGenerates):
    name: str = 'annotated'  # type: ignore[misc]


@pytest.mark.parametrize(
    ('generator_class', 'msg_substrings'),
    [
        pytest.param(
            _UnnamedGenerator,
            ('_UnnamedGenerator', "'name'", 'class attribute'),
            id='name_missing',
        ),
        pytest.param(
            _EmptyNameGenerator,
            ('_EmptyNameGenerator', "'name'", 'non-empty'),
            id='name_empty',
        ),
        pytest.param(
            _AnnotatedNameGenerator,
            ('_AnnotatedNameGenerator', "'name'", 'annotation', 'hyperparameter'),
            id='name_declared_as_a_field',
        ),
    ],
)
def test_generate_rejects_a_generator_class_that_cannot_be_recorded(
        generator_class, msg_substrings,
):
    with pytest.raises(TypeError) as excinfo:
        generator_class().generate(seed=42)

    msg, = excinfo.value.args
    for msg_substring in msg_substrings:
        assert msg_substring in msg


@pytest.mark.parametrize(('generator', 'init', 'run'), LEVELS)
def test_undecorated_subclass_is_a_dataclass_with_keyword_only_fields(
        request, generator, init, run,
):
    base_class = request.getfixturevalue(generator)

    class UndecoratedGenerator(base_class):
        extra: float = 2.0

    assert dataclasses.is_dataclass(UndecoratedGenerator)
    parameter = inspect.signature(UndecoratedGenerator).parameters['extra']
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY

    instance = UndecoratedGenerator(**init, extra=3.0)
    assert instance.to_dict()['extra'] == 3.0
    generated = instance.generate(seed=42, **run)
    assert generated.metadata['synthetic']['hyperparameters']['extra'] == 3.0


def test_abstract_subclass_without_annotations_is_a_dataclass():
    class AbstractSubGenerator(EventGenerator):  # pylint: disable=abstract-method
        pass

    assert dataclasses.is_dataclass(AbstractSubGenerator)


def test_event_generator_base_remains_undecorated():
    assert not dataclasses.is_dataclass(EventGenerator)


def test_class_keywords_are_passed_to_dataclass():
    class NonComparingGenerator(EventGenerator, eq=False, repr=False):
        name = 'non_comparing'
        scale: float = 1.0

        def _generate(self, *, rng, **run):
            raise AssertionError('_generate must not run')

    assert NonComparingGenerator(scale=1.0) != NonComparingGenerator(scale=1.0)
    assert NonComparingGenerator.__repr__ is object.__repr__


def test_init_class_keyword_disables_dataclass_constructor():
    class NoInitGenerator(EventGenerator, init=False):
        name = 'no_init'
        scale: float = 1.0

        def _generate(self, *, rng, **run):
            raise AssertionError('_generate must not run')

    assert NoInitGenerator.__init__ is object.__init__


def test_subclass_of_frozen_generator_stays_frozen():
    # Mypy treats the fieldless EventGenerator base as a non-frozen dataclass.
    class FrozenGenerator(EventGenerator, frozen=True):  # type: ignore[misc]
        name = 'frozen'
        scale: float = 1.0

        def _generate(self, *, rng, **run):
            raise AssertionError('_generate must not run')

    # Runtime class creation inherits the frozen setting of its dataclass base.
    class FrozenSubclass(FrozenGenerator):  # type: ignore[misc]
        extra: float = 2.0

    generator = FrozenSubclass(scale=1.0, extra=3.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        generator.extra = 4.0


@pytest.mark.parametrize('option', ['slots', 'weakref_slot'])
def test_generator_class_keywords_reject_slot_options(option):
    with pytest.raises(TypeError, match=rf'{option}=True'):
        new_class('SlottedGenerator', (EventGenerator,), {option: True})


@pytest.mark.parametrize(
    'generator',
    [pm.synthetic.GeometricalSampleGenerator, pm.synthetic.StatisticalSampleGenerator],
)
def test_builtin_samples_preserve_positional_parameters(generator):
    parameters = inspect.signature(generator).parameters

    assert parameters['sampling_rate'].kind is inspect.Parameter.KEYWORD_ONLY
    assert all(
        parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        for name, parameter in parameters.items()
        if name != 'sampling_rate'
    )


class _ClassVariant:
    pass


def test_non_class_var_annotations_become_fields(uniform_event_generator):
    class FieldAnnotationsGenerator(uniform_event_generator):
        variant: _ClassVariant = dataclasses.field(  # pylint: disable=invalid-field-call
            default_factory=_ClassVariant,
        )
        extra: Annotated[float, 'ClassVar'] = 2.0

    field_names = {field.name for field in dataclasses.fields(FieldAnnotationsGenerator)}
    assert {'variant', 'extra'}.issubset(field_names)
    assert FieldAnnotationsGenerator().to_dict()['extra'] == 2.0


class _AnnotatedMixin:
    cache: dict


@pytest.mark.parametrize(('generator', 'init', 'run'), LEVELS)
def test_annotation_of_a_plain_mixin_is_no_field(request, generator, init, run):
    """A mixin is no generator, and dataclasses read no fields from it."""
    base_class = request.getfixturevalue(generator)

    class MixedGenerator(_AnnotatedMixin, base_class):
        pass

    expected = base_class(**init).generate(seed=42, **run)

    generated = MixedGenerator(**init).generate(seed=42, **run)

    assert generated.metadata == expected.metadata


@pytest.mark.parametrize(('generator', 'init', 'run'), LEVELS)
def test_class_var_annotations_stay_class_variables(request, generator, init, run):
    """Adding a class variable leaves the dataclass fields as they are."""
    base_class = request.getfixturevalue(generator)

    class ClassVarGenerator(base_class):
        marker: ClassVar[str] = 'plain'
        quoted_marker: 'ClassVar[str]' = 'quoted'

    field_names = {field.name for field in dataclasses.fields(ClassVarGenerator)}
    assert 'marker' not in field_names
    assert 'quoted_marker' not in field_names

    expected = base_class(**init).generate(seed=42, **run)

    generated = ClassVarGenerator(**init).generate(seed=42, **run)

    assert generated.metadata == expected.metadata


@pytest.mark.parametrize(
    ('run', 'expected_run'),
    [
        pytest.param({}, {'events': None}, id='unconditioned'),
        pytest.param({'events': 'fixations'}, {'n_events': 2}, id='event_conditioned'),
    ],
)
def test_sample_generator_records_provenance(request, noise_sample_generator, run, expected_run):
    run = {key: request.getfixturevalue(value) for key, value in run.items()}

    gaze = noise_sample_generator(sampling_rate=500.0, scale=2.0).generate(seed=42, **run)

    assert gaze.metadata['synthetic'] == {
        'generator': 'test_noise',
        'level': 'samples',
        'hyperparameters': {'sampling_rate': 500.0, 'scale': 2.0},
        'run': expected_run,
        'seed': 42,
        'pymovements_version': __version__,
        'output': None,
    }


def test_declared_sample_generator_records_its_output(
        declared_sample_generator, contiguous_events,
):
    gaze = declared_sample_generator(sampling_rate=1000.0).generate(
        events=contiguous_events, seed=42,
    )

    assert gaze.metadata['synthetic'] == {
        'generator': 'test_declared',
        'level': 'samples',
        'hyperparameters': {'sampling_rate': 1000.0, 'scale': 1.0},
        'run': {'n_events': 3},
        'seed': 42,
        'pymovements_version': __version__,
        'output': 'position',
    }


def test_generator_can_override_how_its_run_is_recorded(noise_sample_generator, fixations):
    class SummarisingGenerator(noise_sample_generator):
        def _record_run(self, run):
            return {'event_names': sorted(set(run['events'].frame['name']))}

    gaze = SummarisingGenerator(sampling_rate=500.0).generate(events=fixations, seed=42)

    assert gaze.metadata['synthetic']['run'] == {'event_names': ['fixation']}


def test_run_defaults_are_recorded(uniform_event_generator):
    """A run that relies on a default of ``_generate`` is reproducible from its record."""
    class DefaultDurationGenerator(uniform_event_generator):
        # The delegation gives the run parameter a default, which is what the test is about.
        def _generate(self, *, rng, duration=1.5):  # pylint: disable=useless-parent-delegation
            return super()._generate(rng=rng, duration=duration)

    events = DefaultDurationGenerator().generate(seed=42)

    assert events.metadata['synthetic']['run'] == {'duration': 1.5}
    assert (events.frame['onset'] + events.frame['duration']).dt.total_milliseconds().max() == 1500


def test_event_generator_records_provenance(uniform_event_generator):
    events = uniform_event_generator(max_duration=200.0).generate(duration=1.5, seed=42)

    assert events.metadata['synthetic'] == {
        'generator': 'test_uniform',
        'level': 'events',
        'hyperparameters': {'min_duration': 100.0, 'max_duration': 200.0},
        'run': {'duration': 1.5},
        'seed': 42,
        'pymovements_version': __version__,
    }


def test_drawn_seed_is_recorded(noise_sample_generator):
    """The drawn seed is exact as a float too, so JSON readers and Int64 columns keep it."""
    gaze = noise_sample_generator(sampling_rate=500.0).generate()

    seed = gaze.metadata['synthetic']['seed']
    assert isinstance(seed, int)
    assert 0 <= seed < 2 ** 53


def test_provenance_records_a_range_as_plain_values(ranged_noise_sample_generator, tmp_path):
    """A record of plain values comes back equal from JSON and from the saved gaze."""
    gaze = ranged_noise_sample_generator(sampling_rate=500.0).generate(seed=42)

    hyperparameters = gaze.metadata['synthetic']['hyperparameters']
    assert hyperparameters['shift'] == {
        'minimum': 0.0, 'maximum': 1.0, 'distribution': 'normal', 'std': 0.5,
    }
    assert json.loads(json.dumps(gaze.metadata)) == gaze.metadata

    gaze.save(tmp_path, verbose=0)

    with open(tmp_path / 'metadata.yaml', encoding='utf-8') as file:
        assert yaml.safe_load(file) == gaze.metadata


@pytest.mark.usefixtures('isolated_registry')
def test_run_is_replayed_from_a_record_with_a_range(ranged_noise_sample_generator):
    """The recorded dict of a range rebuilds the generator, so the run replays exactly."""
    generator_class = register_generator(ranged_noise_sample_generator)
    gaze = generator_class(sampling_rate=500.0, shift=(2.0, 3.0)).generate(seed=42)
    record = gaze.metadata['synthetic']

    replayed = pm.synthetic.generate_samples(
        record['generator'], seed=record['seed'], **record['hyperparameters'],
    )

    assert_frame_equal(replayed.samples, gaze.samples)
    assert replayed.metadata == gaze.metadata
