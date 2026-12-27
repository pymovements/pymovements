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
"""Test dataset definition."""
from dataclasses import dataclass

import pytest
import yaml

from pymovements import DatasetDefinition
from pymovements import DatasetLibrary
from pymovements import Experiment
from pymovements import ResourceDefinition
from pymovements import ResourceDefinitions
from pymovements import WebSource


@pytest.mark.parametrize(
    'init_kwargs',
    [
        pytest.param(
            {'name': 'A'},
            id='name_only',
        ),
        pytest.param(
            {'name': 'A', 'experiment': Experiment(sampling_rate=1000)},
            id='name_and_experiment',
        ),
    ],
)
def test_dataset_definition_is_equal(init_kwargs):
    definition1 = DatasetDefinition(**init_kwargs)
    definition2 = DatasetDefinition(**init_kwargs)

    assert definition1 == definition2


@pytest.mark.parametrize(
    ('init_kwargs', 'expected_resources'),
    [
        pytest.param(
            {},
            ResourceDefinitions(),
            id='default',
        ),

        pytest.param(
            {'resources': None},
            ResourceDefinitions(),
            id='none',
        ),


        pytest.param(
            {'resources': []},
            ResourceDefinitions(),
            id='empty_list',
        ),

        pytest.param(
            {'resources': ResourceDefinitions([ResourceDefinition(content='gaze')])},
            ResourceDefinitions([ResourceDefinition(content='gaze')]),
            id='resource_definitions',
        ),

        pytest.param(
            {'resources': [ResourceDefinition(content='gaze')]},
            ResourceDefinitions([ResourceDefinition(content='gaze')]),
            id='resource_definitions_list',
        ),

        pytest.param(
            {'resources': [{'content': 'gaze'}]},
            ResourceDefinitions([ResourceDefinition(content='gaze')]),
            id='single_gaze_resource',
        ),


        pytest.param(
            {
                'resources': [
                    {'content': 'gaze', 'filename_pattern': 'test.csv'},
                ],
            },
            ResourceDefinitions([ResourceDefinition(content='gaze', filename_pattern='test.csv')]),
            id='single_gaze_resource_filename_pattern',
        ),

        pytest.param(
            {
                'resources': [
                    {
                        'content': 'gaze', 'filename_pattern': 'test.csv',
                        'url': 'https://example.com', 'mirrors': ['https://mirror.com'],
                    },
                ],
            },
            ResourceDefinitions([
                ResourceDefinition(
                    content='gaze',
                    source=WebSource(url='https://example.com', mirrors=['https://mirror.com']),
                    filename_pattern='test.csv',
                ),
            ]),
            marks=pytest.mark.filterwarnings(
                'ignore:.*Please use ResourceDefinition[.]source instead.*:DeprecationWarning',
            ),
            id='single_gaze_resource_with_url_and_mirror_deprecated',
        ),

        pytest.param(
            {
                'resources': [
                    {
                        'content': 'gaze', 'filename_pattern': 'test.csv',
                        'source': {'url': 'https://example.com', 'mirrors': ['https://mirror.com']},
                    },
                ],
            },
            ResourceDefinitions([
                ResourceDefinition(
                    content='gaze',
                    source=WebSource(url='https://example.com', mirrors=['https://mirror.com']),
                    filename_pattern='test.csv',
                ),
            ]),
            id='single_gaze_resource_with_url_and_mirror',
        ),

        pytest.param(
            {'resources': [{'content': 'precomputed_events'}]},
            ResourceDefinitions([ResourceDefinition(content='precomputed_events')]),
            id='single_precomputed_events_resource',
        ),

        pytest.param(
            {
                'resources': [
                    {'content': 'gaze'},
                    {'content': 'precomputed_events'},
                ],
            },
            ResourceDefinitions([
                ResourceDefinition(content='gaze'),
                ResourceDefinition(content='precomputed_events'),
            ]),
            id='two_resources',
        ),


    ],
)
def test_dataset_definition_resources_init_expected(init_kwargs, expected_resources):
    definition = DatasetDefinition(**init_kwargs)
    assert definition.resources == expected_resources


@pytest.mark.parametrize(
    ('definition', 'expected_dict'),
    [
        pytest.param(
            DatasetDefinition(
                name='Example',
                long_name='Example',
            ),
            {
                'name': 'Example',
                'long_name': 'Example',
                'acceleration_columns': None,
                'column_map': None,
                'custom_read_kwargs': None,
                'description': None,
                'citations': None,
                'distance_column': None,
                'experiment': None,
                'pixel_columns': None,
                'position_columns': None,
                'resources': [],
                'sources': {},
                'time_column': None,
                'time_unit': None,
                'trial_columns': None,
                'velocity_columns': None,
            },
            id='no_experiment',
        ),
        pytest.param(
            DatasetDefinition(
                name='Example',
                long_name='Example',
                experiment=Experiment(
                    screen_width_px=1280,
                    screen_height_px=1024,
                    screen_width_cm=38.2,
                    screen_height_cm=30.2,
                    distance_cm=60,
                    origin='center',
                    sampling_rate=2000,
                ),
            ),
            {
                'name': 'Example',
                'long_name': 'Example',
                'acceleration_columns': None,
                'column_map': None,
                'custom_read_kwargs': None,
                'description': None,
                'citations': None,
                'distance_column': None,
                'experiment': {
                    'eyetracker': {
                        'left': None,
                        'model': None,
                        'mount': None,
                        'right': None,
                        'sampling_rate': 2000,
                        'vendor': None,
                        'version': None,
                    },
                    'screen': {
                        'distance_cm': 60,
                        'height_cm': 30.2,
                        'height_px': 1024,
                        'origin': 'center',
                        'width_cm': 38.2,
                        'width_px': 1280,
                    },
                },
                'pixel_columns': None,
                'position_columns': None,
                'resources': [],
                'sources': {},
                'time_column': None,
                'time_unit': None,
                'trial_columns': None,
                'velocity_columns': None,
            },
            id='experiment',
        ),
    ],
)
def test_dataset_definition_to_dict_expected(definition, expected_dict):
    assert definition.to_dict(exclude_none=False) == expected_dict


@pytest.mark.parametrize(
    ('exclude_private', 'expected_dict'),
    [
        pytest.param(
            True,
            {
                'name': 'MyDatasetDefinition',
                'long_name': None,
                'acceleration_columns': None,
                'column_map': None,
                'custom_read_kwargs': None,
                'description': None,
                'citations': None,
                'distance_column': None,
                'experiment': {
                    'eyetracker': {
                        'left': None,
                        'model': None,
                        'mount': None,
                        'right': None,
                        'sampling_rate': None,
                        'vendor': None,
                        'version': None,
                    },
                    'screen': {
                        'distance_cm': None,
                        'height_cm': None,
                        'height_px': None,
                        'origin': None,
                        'width_cm': None,
                        'width_px': None,
                    },
                },
                'pixel_columns': None,
                'position_columns': None,
                'resources': [],
                'sources': {},
                'time_column': None,
                'time_unit': None,
                'trial_columns': None,
                'velocity_columns': None,
            },
            id='True',
        ),

        pytest.param(
            False,
            {
                'name': 'MyDatasetDefinition',
                'long_name': None,
                '_foobar': 'test',
                'acceleration_columns': None,
                'column_map': None,
                'custom_read_kwargs': None,
                'description': None,
                'citations': None,
                'distance_column': None,
                'experiment': {
                    'eyetracker': {
                        'left': None,
                        'model': None,
                        'mount': None,
                        'right': None,
                        'sampling_rate': None,
                        'vendor': None,
                        'version': None,
                    },
                    'screen': {
                        'distance_cm': None,
                        'height_cm': None,
                        'height_px': None,
                        'origin': None,
                        'width_cm': None,
                        'width_px': None,
                    },
                },
                'pixel_columns': None,
                'position_columns': None,
                'resources': [],
                'sources': {},
                'time_column': None,
                'time_unit': None,
                'trial_columns': None,
                'velocity_columns': None,
            },
            id='False',
        ),
    ],
)
def test_dataset_definition_to_dict_exclude_private_expected(exclude_private, expected_dict):
    @dataclass
    class MyDatasetDefinition(DatasetDefinition):
        name: str = 'MyDatasetDefinition'
        _foobar: str = 'test'

    definition = MyDatasetDefinition()

    assert definition.to_dict(exclude_private=exclude_private, exclude_none=False) == expected_dict


@pytest.mark.parametrize(
    ('definition'),
    [
        pytest.param(
            DatasetDefinition(
                name='Example',
            ),
            id='no_exp',
        ),

        pytest.param(
            DatasetDefinition(
                name='Example',
                experiment=Experiment(
                    screen_width_px=1280,
                    screen_height_px=1024,
                    screen_width_cm=38.2,
                    screen_height_cm=30.2,
                    distance_cm=60,
                    origin='center',
                    sampling_rate=2000,
                ),
            ),
            id='no_exp',
        ),
    ],
)
def test_dataset_definition_to_yaml_equal_dicts(definition, tmp_path):
    tmp_file = tmp_path / 'tmp.yaml'

    definition.to_yaml(tmp_file)

    with open(tmp_file, encoding='utf-8') as f:
        yaml_dict = yaml.safe_load(f)

    assert definition.to_dict() == yaml_dict


def test_write_yaml_already_existing_dataset_definition_w_tuple_screen(tmp_path):
    tmp_file = tmp_path / 'tmp.yaml'
    definition = DatasetLibrary.get('ToyDatasetEyeLink')
    definition.to_yaml(tmp_file, exclude_none=False)

    with open(tmp_file, encoding='utf-8') as f:
        yaml.safe_load(f)

    assert DatasetDefinition.from_yaml(tmp_file) == definition


def test_from_yaml_with_named_sources(tmp_path):
    tmp_file = tmp_path / 'tmp.yaml'
    yaml_content = (
        'name: Example\n'
        'sources:\n'
        '  main:\n'
        '    url: http://example.com/file.zip\n'
        '    filename: file.zip\n'
        'resources:\n'
        '- content: gaze\n'
        '  source: main\n'
    )
    tmp_file.write_text(yaml_content, encoding='utf-8')

    definition = DatasetDefinition.from_yaml(tmp_file)

    assert definition.resources[0].source == 'main'
    assert definition.sources == {
        'main': WebSource(url='http://example.com/file.zip', filename='file.zip'),
    }


def test_check_equality_of_load_from_yaml_and_load_from_dictionary_dump(tmp_path):
    dictionary_tmp_file = tmp_path / 'dictionary.yaml'
    yaml_encoding = {
        'name': 'Example',
    }

    with open(dictionary_tmp_file, 'w', encoding='utf-8') as f:
        yaml.safe_dump(yaml_encoding, f)

    yaml_definition = DatasetDefinition.from_yaml(dictionary_tmp_file)

    expected_definition = DatasetDefinition(
        name='Example',
    )

    assert yaml_definition == expected_definition


@pytest.mark.parametrize(
    ('dataset_definition', 'exclude_none', 'expected_dict'),
    [
        pytest.param(
            DatasetDefinition(),
            True,
            {
                'name': '.',
            },
            id='true_default',
        ),

        pytest.param(
            DatasetDefinition(experiment=Experiment(origin=None)),
            True,
            {
                'name': '.',
            },
            id='true_experiment_origin_none',
        ),

        pytest.param(
            DatasetDefinition(),
            False,
            {
                'name': '.',
                'long_name': None,
                'description': None,
                'citations': None,
                'resources': [],
                'sources': {},
                'experiment': None,
                'column_map': None,
                'custom_read_kwargs': None,
                'trial_columns': None,
                'time_column': None,
                'time_unit': None,
                'pixel_columns': None,
                'position_columns': None,
                'velocity_columns': None,
                'acceleration_columns': None,
                'distance_column': None,
            },
            id='false_default',
        ),

        pytest.param(
            DatasetDefinition(experiment=None),
            False,
            {
                'name': '.',
                'long_name': None,
                'description': None,
                'citations': None,
                'resources': [],
                'sources': {},
                'experiment': None,
                'column_map': None,
                'custom_read_kwargs': None,
                'trial_columns': None,
                'time_column': None,
                'time_unit': None,
                'pixel_columns': None,
                'position_columns': None,
                'velocity_columns': None,
                'acceleration_columns': None,
                'distance_column': None,
            },
            id='false_experiment_none',
        ),

        pytest.param(
            DatasetDefinition(experiment=Experiment(origin=None)),
            False,
            {
                'name': '.',
                'long_name': None,
                'description': None,
                'citations': None,
                'resources': [],
                'sources': {},
                'experiment': {
                    'eyetracker': {
                        'sampling_rate': None,
                        'vendor': None,
                        'model': None,
                        'version': None,
                        'mount': None,
                        'left': None,
                        'right': None,
                    },
                    'screen': {
                        'height_cm': None,
                        'width_cm': None,
                        'height_px': None,
                        'width_px': None,
                        'distance_cm': None,
                        'origin': None,
                    },
                },
                'column_map': None,
                'custom_read_kwargs': None,
                'trial_columns': None,
                'time_column': None,
                'time_unit': None,
                'pixel_columns': None,
                'position_columns': None,
                'velocity_columns': None,
                'acceleration_columns': None,
                'distance_column': None,
            },
            id='false_experiment_origin_none',
        ),

        pytest.param(
            DatasetDefinition(
                resources=[
                    {
                        'content': 'gaze',
                        'load_kwargs': {
                            'distance_column': 'test',
                            'position_columns': ['test', 'foo', 'bar'],
                        },
                    },
                ],
            ),
            True,
            {
                'name': '.',
                'resources': [
                    {
                        'content': 'gaze',
                        'load_kwargs': {
                            'distance_column': 'test',
                            'position_columns': ['test', 'foo', 'bar'],
                        },
                    },
                ],
            },
            id='true_resources',
        ),

        pytest.param(
            DatasetDefinition(
                resources=[
                    {
                        'content': 'gaze',
                        'load_kwargs': {
                            'distance_column': 'test',
                            'position_columns': ['test', 'foo', 'bar'],
                        },
                    },
                ],
            ),
            False,
            {
                'acceleration_columns': None,
                'column_map': None,
                'custom_read_kwargs': None,
                'description': None,
                'citations': None,
                'distance_column': None,
                'experiment': None,
                'long_name': None,
                'name': '.',
                'pixel_columns': None,
                'position_columns': None,
                'resources': [
                    {
                        'content': 'gaze',
                        'filename_pattern': None,
                        'filename_pattern_schema_overrides': None,
                        'load_function': None,
                        'load_kwargs': {
                            'distance_column': 'test',
                            'position_columns': [
                                'test',
                                'foo',
                                'bar',
                            ],
                        },
                        'source': None,
                    },
                ],
                'sources': {},
                'time_column': None,
                'time_unit': None,
                'trial_columns': None,
                'velocity_columns': None,
            },
            id='false_resources',
        ),

        pytest.param(
            DatasetDefinition(
                resources=[
                    {
                        'content': 'gaze',
                        'load_kwargs': {
                            'distance_column': 'test',
                            'position_columns': ['test', 'foo', 'bar'],
                        },
                        'source': WebSource(url='http://my.example.here'),
                    },
                ],
            ),
            True,
            {
                'name': '.',
                'resources': [
                    {
                        'content': 'gaze',
                        'load_kwargs': {
                            'distance_column': 'test',
                            'position_columns': ['test', 'foo', 'bar'],
                        },
                        'source': {'url': 'http://my.example.here'},
                    },
                ],
            },
            id='true_resources_with_source',
        ),

        pytest.param(
            DatasetDefinition(
                resources=[
                    {
                        'content': 'gaze',
                        'load_kwargs': {
                            'distance_column': 'test',
                            'position_columns': ['test', 'foo', 'bar'],
                        },
                        'source': WebSource(url='http://my.example.here'),
                    },
                ],
            ),
            False,
            {
                'acceleration_columns': None,
                'column_map': None,
                'custom_read_kwargs': None,
                'description': None,
                'citations': None,
                'distance_column': None,
                'experiment': None,
                'long_name': None,
                'name': '.',
                'pixel_columns': None,
                'position_columns': None,
                'resources': [
                    {
                        'content': 'gaze',
                        'filename_pattern': None,
                        'filename_pattern_schema_overrides': None,
                        'load_function': None,
                        'load_kwargs': {
                            'distance_column': 'test',
                            'position_columns': [
                                'test',
                                'foo',
                                'bar',
                            ],
                        },
                        'source': {
                            'url': 'http://my.example.here',
                            'filename': None,
                            'md5': None,
                            'mirrors': None,
                        },
                    },
                ],
                'sources': {},
                'time_column': None,
                'time_unit': None,
                'trial_columns': None,
                'velocity_columns': None,
            },
            id='false_resources_with_source',
        ),
    ],
)
def test_dataset_to_dict_exclude_none(dataset_definition, exclude_none, expected_dict):
    assert dataset_definition.to_dict(exclude_none=exclude_none) == expected_dict


@pytest.mark.parametrize(
    ('init_kwargs', 'scheduled_version'),
    [
        pytest.param(
            {'trial_columns': ['trial']},
            '0.30.0',
            id='trial_columns',
        ),
        pytest.param(
            {'time_column': 't'},
            '0.30.0',
            id='time_column',
        ),
        pytest.param(
            {'time_unit': 'ms'},
            '0.30.0',
            id='time_unit',
        ),
        pytest.param(
            {'pixel_columns': ['x', 'y']},
            '0.30.0',
            id='pixel_columns',
        ),
        pytest.param(
            {'position_columns': ['x', 'y']},
            '0.30.0',
            id='position_columns',
        ),
        pytest.param(
            {'velocity_columns': ['x', 'y']},
            '0.30.0',
            id='velocity_columns',
        ),
        pytest.param(
            {'acceleration_columns': ['x', 'y']},
            '0.30.0',
            id='acceleration_columns',
        ),
        pytest.param(
            {'distance_column': 'd'},
            '0.30.0',
            id='distance_column',
        ),
        pytest.param(
            {'column_map': {'a': 'b'}},
            '0.30.0',
            id='column_map',
        ),
        pytest.param(
            {'custom_read_kwargs': {'gaze': {'asd': 'def'}}},
            '0.30.0',
            id='custom_read_kwargs',
        ),
    ],
)
def test_dataset_definition_init_parameter_is_deprecated_or_removed(
        init_kwargs, scheduled_version, assert_deprecation_is_removed,
):
    with pytest.raises(DeprecationWarning) as info:
        DatasetDefinition(**init_kwargs)

    assert_deprecation_is_removed(
        function_name=f'DatasetDefinition init keyword argument {list(init_kwargs.keys())[0]}',
        warning_message=info.value.args[0],
        scheduled_version=scheduled_version,

    )


@pytest.mark.parametrize(
    ('init_kwargs', 'exception', 'exception_msg'),
    [
        pytest.param(
            {'resources': 1},
            TypeError,
            'resources is of type int but must be of type ResourceDefinitions or a list of dicts.',
            id='resources_int',
        ),
    ],
)
def test_dataset_definition_init_raises_exception(init_kwargs, exception, exception_msg):
    with pytest.raises(exception) as excinfo:
        DatasetDefinition(**init_kwargs)

    msg, = excinfo.value.args
    assert msg == exception_msg


@pytest.mark.parametrize(
    ('source_value', 'exception_msg'),
    [
        pytest.param(
            'http://example.com/file.zip',
            "source 'main' must be WebSource or dict, but is str",
            id='str',
        ),
        pytest.param(
            1,
            "source 'main' must be WebSource or dict, but is int",
            id='int',
        ),
        pytest.param(
            None,
            "source 'main' must be WebSource or dict, but is NoneType",
            id='none',
        ),
    ],
)
def test_dataset_definition_sources_wrong_value_type_raises(source_value, exception_msg):
    with pytest.raises(TypeError) as excinfo:
        DatasetDefinition(name='test', sources={'main': source_value})

    msg, = excinfo.value.args
    assert msg == exception_msg


def test_dataset_definition_inline_source_is_preserved():
    """Test that an inline WebSource is kept as-is (not rewritten to a reference)."""
    source = WebSource(url='http://example.com/file.zip', filename='file.zip')
    resource = ResourceDefinition(content='gaze', source=source)
    definition = DatasetDefinition(name='test', resources=[resource])

    assert not definition.sources
    assert definition.resources[0].source is source


def test_dataset_definition_named_source_reference():
    """Test that a resource can reference a named source by string."""
    source = WebSource(url='http://example.com/file.zip', filename='file.zip')
    resource = ResourceDefinition(content='gaze', source='main')
    definition = DatasetDefinition(name='test', resources=[resource], sources={'main': source})

    assert definition.resources[0].source == 'main'
    assert definition.sources['main'] is source


def test_dataset_definition_named_source_reference_from_dict():
    """Test that a raw dict value in sources is converted to a WebSource."""
    resource = ResourceDefinition(content='gaze', source='main')
    definition = DatasetDefinition(
        name='test',
        resources=[resource],
        sources={'main': {'url': 'http://example.com/file.zip', 'filename': 'file.zip'}},
    )

    assert definition.sources['main'] == WebSource(
        url='http://example.com/file.zip', filename='file.zip',
    )


def test_dataset_definition_identical_named_sources_deduplicate():
    """Test that fully identical named sources are legal and deduplicated when resolved."""
    source1 = WebSource(url='http://example.com/file.zip', filename='file.zip')
    source2 = WebSource(url='http://example.com/file.zip', filename='file.zip')
    resources = [
        ResourceDefinition(content='gaze', source='a'),
        ResourceDefinition(content='precomputed_events', source='b'),
    ]
    definition = DatasetDefinition(
        name='test', resources=resources, sources={'a': source1, 'b': source2},
    )

    assert definition.resolved_sources() == [source1]


def test_dataset_definition_validation_dangling_reference():
    """Test that dangling source references raise ValueError."""
    resource = ResourceDefinition(content='gaze', source='nonexistent')
    with pytest.raises(
        ValueError, match="Dangling source reference: 'nonexistent' in resource 'gaze'",
    ):
        DatasetDefinition(name='test', resources=[resource])


def test_dataset_definition_resolved_sources_dangling_reference_after_mutation():
    """Test that a dangling source reference introduced after init raises ValueError."""
    source = WebSource(url='http://example.com/file.zip', filename='file.zip')
    resource = ResourceDefinition(content='gaze', source='main')
    definition = DatasetDefinition(name='test', resources=[resource], sources={'main': source})

    definition.resources[0].source = 'typo'

    with pytest.raises(ValueError, match="Dangling source reference: 'typo' in resource 'gaze'"):
        definition.resolved_sources()


def test_dataset_definition_unreferenced_named_source_is_legal():
    """Test that a named source not referenced by any resource constructs cleanly."""
    source = WebSource(url='http://example.com/file.zip', filename='file.zip')
    definition = DatasetDefinition(name='test', sources={'main': source})

    assert definition.sources == {'main': source}
    assert not definition.resolved_sources()


def test_dataset_definition_named_source_without_url_raises():
    """Test that a named source without a url raises ValueError at construction."""
    source = WebSource(url=None, filename='file.zip')

    with pytest.raises(
        ValueError, match="Source 'main' has no url. A named source must define a url.",
    ):
        DatasetDefinition(name='test', sources={'main': source})


def test_dataset_definition_filename_none_excluded_from_uniqueness():
    """Test that sources with filename=None are excluded from uniqueness check."""
    source1 = WebSource(url='http://example.com/1.zip', filename=None)
    source2 = WebSource(url='http://example.com/2.zip', filename=None)
    resources = [
        ResourceDefinition(content='gaze', source='a'),
        ResourceDefinition(content='precomputed_events', source='b'),
    ]
    definition = DatasetDefinition(
        name='test', resources=resources, sources={'a': source1, 'b': source2},
    )
    assert len(definition.sources) == 2


def test_dataset_definition_resolved_sources_deduplicates():
    """Test that resolved_sources returns a source shared by several resources only once."""
    source = WebSource(url='http://example.com/file.zip', filename='file.zip')
    resources = [
        ResourceDefinition(content='gaze', source='main'),
        ResourceDefinition(content='precomputed_events', source='main'),
        ResourceDefinition(
            content='imagestimulus',
            source=WebSource(url='http://example.com/file.zip', filename='file.zip'),
        ),
    ]
    definition = DatasetDefinition(name='test', resources=resources, sources={'main': source})

    assert definition.resolved_sources() == [source]


def test_dataset_definition_conflicting_sources_md5_raises():
    """Test that sources sharing (url, filename) but differing md5 raise ValueError on init."""
    resource1 = ResourceDefinition(
        content='gaze',
        source=WebSource(url='http://example.com/file.zip', filename='file.zip', md5='abc'),
    )
    resource2 = ResourceDefinition(
        content='precomputed_events',
        source=WebSource(url='http://example.com/file.zip', filename='file.zip', md5='def'),
    )

    with pytest.raises(ValueError, match="md5 differs between resources \\('abc' != 'def'\\)"):
        DatasetDefinition(name='test', resources=[resource1, resource2])


def test_dataset_definition_conflicting_sources_asymmetric_md5_raises():
    """Test that a shared (url, filename) with md5 set on only one resource raises ValueError."""
    resource1 = ResourceDefinition(
        content='gaze',
        source=WebSource(url='http://example.com/file.zip', filename='file.zip', md5='abc'),
    )
    resource2 = ResourceDefinition(
        content='precomputed_events',
        source=WebSource(url='http://example.com/file.zip', filename='file.zip'),
    )

    with pytest.raises(ValueError, match="md5 differs between resources \\('abc' != 'None'\\)"):
        DatasetDefinition(name='test', resources=[resource1, resource2])


def test_dataset_definition_conflicting_sources_mirrors_raises():
    """Test that a shared (url, filename) with differing mirrors raises ValueError on init."""
    resource1 = ResourceDefinition(
        content='gaze',
        source=WebSource(
            url='http://example.com/file.zip', filename='file.zip',
            mirrors=['http://mirror.com/file.zip'],
        ),
    )
    resource2 = ResourceDefinition(
        content='precomputed_events',
        source=WebSource(url='http://example.com/file.zip', filename='file.zip'),
    )

    with pytest.raises(ValueError, match='mirrors differ between resources'):
        DatasetDefinition(name='test', resources=[resource1, resource2])


def test_dataset_definition_conflicting_sources_other_field_raises():
    """Test that a shared (url, filename) with any other field difference raises ValueError."""
    @dataclass(frozen=True)
    class ExtendedWebSource(WebSource):
        sha256: str | None = None

    resource1 = ResourceDefinition(
        content='gaze',
        source=ExtendedWebSource(
            url='http://example.com/file.zip', filename='file.zip', sha256='abc',
        ),
    )
    resource2 = ResourceDefinition(
        content='precomputed_events',
        source=ExtendedWebSource(
            url='http://example.com/file.zip', filename='file.zip', sha256='def',
        ),
    )

    with pytest.raises(ValueError, match='sources differ between resources'):
        DatasetDefinition(name='test', resources=[resource1, resource2])


@pytest.mark.parametrize(
    ('resources', 'sources'),
    [
        pytest.param(
            [
                ResourceDefinition(
                    content='gaze',
                    source=WebSource(url='http://example.com/a.zip', filename='file.zip'),
                ),
                ResourceDefinition(
                    content='precomputed_events',
                    source=WebSource(url='http://example.com/b.zip', filename='file.zip'),
                ),
            ],
            None,
            id='inline_sources',
        ),
        pytest.param(
            [
                ResourceDefinition(content='gaze', source='main'),
                ResourceDefinition(
                    content='precomputed_events',
                    source=WebSource(url='http://example.com/b.zip', filename='file.zip'),
                ),
            ],
            {'main': WebSource(url='http://example.com/a.zip', filename='file.zip')},
            id='named_and_inline_sources',
        ),
        pytest.param(
            None,
            {
                'a': WebSource(url='http://example.com/a.zip', filename='file.zip'),
                'b': WebSource(url='http://example.com/b.zip', filename='file.zip'),
            },
            id='named_sources',
        ),
    ],
)
def test_dataset_definition_same_filename_different_urls_raises(resources, sources):
    """Test that two sources sharing a filename but differing in url raise ValueError on init."""
    with pytest.raises(
        ValueError,
        match=r'the same filename is claimed by different urls '
              r"\('http://example.com/a.zip' != 'http://example.com/b.zip'\)",
    ):
        DatasetDefinition(name='test', resources=resources, sources=sources)


def test_dataset_definition_does_not_mutate_input_resources():
    """Test that the caller's input objects are not mutated."""
    source = WebSource(url='http://example.com', filename='data.zip')
    resource = ResourceDefinition(content='gaze', source=source)
    resources_input = [resource]

    definition = DatasetDefinition(name='test', resources=resources_input)

    assert definition.resources[0].source is source
    assert resources_input[0].source is source
    assert isinstance(resources_input[0].source, WebSource)


def test_dataset_definition_to_dict_with_named_sources():
    """Test that named sources are serialized as nested dictionaries by to_dict."""
    source = WebSource(url='http://example.com/file.zip', filename='file.zip', md5='abc')
    resource = ResourceDefinition(content='gaze', source='main')
    definition = DatasetDefinition(name='test', resources=[resource], sources={'main': source})

    data = definition.to_dict(exclude_none=False)

    assert data['sources'] == {
        'main': {
            'url': 'http://example.com/file.zip',
            'filename': 'file.zip',
            'md5': 'abc',
            'mirrors': None,
        },
    }
    # A referenced resource keeps the string reference instead of an inline source.
    assert data['resources'][0]['source'] == 'main'


def test_dataset_definition_to_yaml_roundtrip_with_named_sources(tmp_path):
    """Test that a definition with named sources survives a to_yaml / from_yaml round-trip."""
    source = WebSource(url='http://example.com/file.zip', filename='file.zip', md5='abc')
    resources = [
        ResourceDefinition(content='gaze', source='main'),
        ResourceDefinition(content='precomputed_events', source='main'),
    ]
    definition = DatasetDefinition(name='test', resources=resources, sources={'main': source})

    tmp_file = tmp_path / 'tmp.yaml'
    definition.to_yaml(tmp_file)
    reloaded = DatasetDefinition.from_yaml(tmp_file)

    assert reloaded.sources == definition.sources
    assert reloaded.resources == definition.resources
    assert [resource.source for resource in reloaded.resources] == ['main', 'main']


@pytest.mark.parametrize(
    ('init_kwargs', 'expected_citations'),
    [
        pytest.param({}, None, id='default'),
        pytest.param({'citations': None}, None, id='none'),
        pytest.param(
            {'citations': '@article{Key,\n  title={Title},\n  year={2026},\n}'},
            ['@article{Key,\n  title={Title},\n  year={2026},\n}'],
            id='single_string',
        ),
        pytest.param(
            {'citations': ['@article{A,\n  year={2025},\n}', '@misc{B,\n  year={2026},\n}']},
            ['@article{A,\n  year={2025},\n}', '@misc{B,\n  year={2026},\n}'],
            id='list_of_strings',
        ),
        pytest.param({'citations': []}, [], id='empty_list'),
    ],
)
def test_dataset_definition_citations_init_expected(init_kwargs, expected_citations):
    definition = DatasetDefinition(**init_kwargs)
    assert definition.citations == expected_citations


@pytest.mark.parametrize(
    ('citations', 'expected_msg'),
    [
        pytest.param(
            123,
            'citations is of type int but must be of type str, list of str, or None.',
            id='int',
        ),
        pytest.param(
            ('@article{A, year={2026}}',),
            'citations is of type tuple but must be of type str, list of str, or None.',
            id='tuple',
        ),
        pytest.param(
            ['@article{A, year={2026}}', 123],
            'citations list entries must be of type str.',
            id='list_with_non_str',
        ),
    ],
)
def test_dataset_definition_citations_wrong_type_raises(citations, expected_msg):
    with pytest.raises(TypeError) as excinfo:
        DatasetDefinition(name='test', citations=citations)

    msg, = excinfo.value.args
    assert msg == expected_msg


def test_dataset_definition_does_not_mutate_input_citations():
    entries = ['@article{A, year={2026}}']
    definition = DatasetDefinition(name='test', citations=entries)

    assert definition.citations is not None
    definition.citations.append('@misc{B, year={2026}}')

    assert entries == ['@article{A, year={2026}}']


@pytest.mark.parametrize(
    ('citations', 'expected_citations'),
    [
        pytest.param(
            '@article{A,\n  title={Paper},\n  year={2025},\n}',
            ['@article{A,\n  title={Paper},\n  year={2025},\n}'],
            id='single_entry',
        ),
        pytest.param(
            [
                '@article{A,\n  title={Paper},\n  year={2025},\n}',
                '@misc{B,\n  title={Data},\n  year={2026},\n}',
            ],
            [
                '@article{A,\n  title={Paper},\n  year={2025},\n}',
                '@misc{B,\n  title={Data},\n  year={2026},\n}',
            ],
            id='multiple_entries',
        ),
    ],
)
def test_dataset_definition_to_yaml_roundtrip_with_citations(
        citations, expected_citations, tmp_path,
):
    definition = DatasetDefinition(name='test', citations=citations)
    tmp_file = tmp_path / 'tmp.yaml'

    definition.to_yaml(tmp_file)
    reloaded = DatasetDefinition.from_yaml(tmp_file)

    assert reloaded.citations == expected_citations


def test_dataset_definition_to_dict_with_citations():
    entry = '@article{A,\n  year={2026},\n}'
    definition = DatasetDefinition(name='test', citations=entry)

    assert definition.to_dict(exclude_none=True)['citations'] == [entry]
    assert definition.to_dict(exclude_none=False)['citations'] == [entry]
    assert 'citations' not in DatasetDefinition(name='test', citations=[]).to_dict(
        exclude_none=True,
    )
