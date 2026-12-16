# Copyright (c) 2024-2026 The pymovements Project Authors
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
"""Test Image stimulus class."""
from pathlib import Path
from unittest.mock import Mock

import pytest
from matplotlib import pyplot
from PIL import Image

from pymovements.plotting import make_screen_axes
from pymovements.stimulus.image import from_file
from pymovements.stimulus.image import from_files
from pymovements.stimulus.image import ImageStimulus


def test_image_stimulus_from_file_has_correct_path(make_example_file):
    example_file = 'stimuli/pexels-zoorg-1000498.jpg'
    image_path = make_example_file(example_file)
    image_stimulus = from_file(image_path)
    assert image_stimulus.images[0] == image_path


def test_image_stimulus_from_file_has_correct_path_str(make_example_file):
    example_file = 'stimuli/pexels-zoorg-1000498.jpg'
    image_path = make_example_file(example_file)
    image_stimulus = from_file(str(image_path))
    assert image_stimulus.images[0] == image_path


def test_image_stimulus_from_file_has_correct_metadata_default(make_example_file):
    example_file = 'stimuli/pexels-zoorg-1000498.jpg'
    image_path = make_example_file(example_file)
    image_stimulus = from_file(image_path)
    assert image_stimulus.metadata == {'Sources': [Path(image_path).as_posix()]}


@pytest.mark.parametrize(
    'metadata',
    (
        pytest.param({}, id='empty'),
        pytest.param({'key': 'value'}, id='dict'),
    ),
)
def test_image_stimulus_from_file_has_correct_metadata(metadata, make_example_file):
    image_path = make_example_file('stimuli/pexels-zoorg-1000498.jpg')
    image_stimulus = from_file(image_path, metadata=metadata)
    expected_sources = [Path(image_path).as_posix()]
    assert image_stimulus.metadata == {**metadata, 'Sources': expected_sources}


def test_image_stimulus_from_file_does_not_mutate_passed_metadata(make_example_file):
    image_path = make_example_file('stimuli/pexels-zoorg-1000498.jpg')
    metadata = {'key': 'value'}

    image_stimulus = from_file(image_path, metadata=metadata)

    assert metadata == {'key': 'value'}
    assert image_stimulus.metadata == {
        'key': 'value',
        'Sources': [Path(image_path).as_posix()],
    }


def test_image_stimulus_from_files(testfiles_dirpath):
    dirpath = testfiles_dirpath / 'stimuli'
    image_stimulus = from_files(dirpath, r'{book_name}-{page_num}-{line_num}.jpg')
    assert image_stimulus.images[0] == dirpath / 'pexels-zoorg-1000498.jpg'
    assert image_stimulus.metadata['Sources'] == [
        Path(image).as_posix() for image in image_stimulus.images
    ]


def test_image_stimulus_from_files_no_matching_files_has_empty_metadata(tmp_path):
    image_stimulus = from_files(tmp_path, r'{book_name}-{page_num}-{line_num}.jpg')
    assert image_stimulus.images == []
    assert image_stimulus.metadata == {}


def test_image_stimulus_from_files_str(testfiles_dirpath):
    dirpath = testfiles_dirpath / 'stimuli'
    image_stimulus = from_files(dirpath, r'{book_name}-{page_num}-{line_num}.jpg')
    assert image_stimulus.images[0] == dirpath / 'pexels-zoorg-1000498.jpg'


@pytest.mark.parametrize(
    ('stimulus_id'),
    (
        pytest.param(0, id='stimulus_id_0'),
    ),
)
@pytest.mark.parametrize(
    ('origin'),
    (
        pytest.param('upper', id='origin_upper'),
        pytest.param('lower', id='origin_lower'),
    ),
)
def test_not_showing_image_stimulus_from_file(stimulus_id, origin, make_example_file, monkeypatch):
    image_path = make_example_file('stimuli/pexels-zoorg-1000498.jpg')
    mock = Mock()
    monkeypatch.setattr(pyplot, 'show', mock)
    image_stimulus = from_file(image_path)
    assert image_stimulus.images[0] == image_path
    with pytest.warns(DeprecationWarning, match='Please use ImageStimulus.plot'):
        image_stimulus.show(stimulus_id, origin)
    pyplot.close()
    mock.assert_called_once()


@pytest.mark.parametrize(
    ('image_path'),
    (
        pytest.param('tests/files/stimuli/pexels-zoorg-1000498.jpg', id='image_path_str'),
        pytest.param(Path('tests/files/stimuli/pexels-zoorg-1000498.jpg'), id='image_path_Path'),
    ),
)
@pytest.mark.parametrize(
    ('stimulus_id'),
    (
        pytest.param(0, id='stimulus_id_0'),
    ),
)
def test_plot_image_stimulus(image_path, stimulus_id, monkeypatch):
    """Test the new plot method."""
    mock = Mock()
    monkeypatch.setattr(pyplot, 'show', mock)

    image_stimulus = from_file(image_path)
    assert image_stimulus.images[0].as_posix() == 'tests/files/stimuli/pexels-zoorg-1000498.jpg'

    fig, ax = image_stimulus.plot(stimulus_id)

    assert fig is not None
    assert ax is not None
    mock.assert_not_called()


@pytest.mark.parametrize(
    ('image_path'),
    (
        pytest.param('tests/files/stimuli/pexels-zoorg-1000498.jpg', id='image_path_str'),
        pytest.param(Path('tests/files/stimuli/pexels-zoorg-1000498.jpg'), id='image_path_Path'),
    ),
)
@pytest.mark.parametrize(
    ('stimulus_id'),
    (
        pytest.param(0, id='stimulus_id_0'),
    ),
)
def test_plot_image_stimulus_with_custom_axes(image_path, stimulus_id):
    """Test plotting on custom axes."""
    fig, ax = pyplot.subplots(figsize=(10, 8))
    image_stimulus = from_file(image_path)

    returned_fig, returned_ax = image_stimulus.plot(stimulus_id, ax=ax)

    assert returned_fig is fig
    assert returned_ax is ax
    pyplot.close(fig)


@pytest.mark.parametrize(
    ('image_path'),
    (
        pytest.param('tests/files/stimuli/pexels-zoorg-1000498.jpg', id='image_path_str'),
        pytest.param(Path('tests/files/stimuli/pexels-zoorg-1000498.jpg'), id='image_path_Path'),
    ),
)
def test_show_method_deprecation(image_path, monkeypatch):
    """Test that the show method raises a deprecation warning."""
    mock = Mock()
    monkeypatch.setattr(pyplot, 'show', mock)

    image_stimulus = from_file(image_path)

    with pytest.warns(DeprecationWarning, match='Please use ImageStimulus.plot'):
        image_stimulus.show(0, 'upper')

    mock.assert_called_once()


@pytest.mark.parametrize(
    ('image_path'),
    (
        pytest.param('tests/files/stimuli/pexels-zoorg-1000498.jpg', id='image_path_str'),
        pytest.param(Path('tests/files/stimuli/pexels-zoorg-1000498.jpg'), id='image_path_Path'),
    ),
)
def test_show_method_updates_origin(image_path, monkeypatch):
    """Test that show still updates the origin attribute."""
    mock = Mock()
    monkeypatch.setattr(pyplot, 'show', mock)

    image_stimulus = from_file(image_path)
    # image_stimulus.origin

    with pytest.warns(DeprecationWarning, match='Please use ImageStimulus.plot'):
        image_stimulus.show(0, 'lower')

    assert image_stimulus.origin == 'lower'
    mock.assert_called_once()


def test_show_is_deprecated_and_removed_as_scheduled(assert_deprecation_is_removed, monkeypatch):
    mock = Mock()
    monkeypatch.setattr(pyplot, 'show', mock)

    image_stimulus = from_file('tests/files/stimuli/pexels-zoorg-1000498.jpg')

    with pytest.raises(DeprecationWarning) as info:
        image_stimulus.show(0, 'upper')

    assert_deprecation_is_removed(
        function_name='ImageStimulus.show',
        warning_message=info.value.args[0],
        scheduled_version='0.33.0',
    )


def test_plot_with_invalid_stimulus_id_raises_error():
    """Test that plot raises IndexError with invalid stimulus_id."""
    image_stimulus = from_file('tests/files/stimuli/pexels-zoorg-1000498.jpg')

    with pytest.raises(IndexError):
        image_stimulus.plot(999)


@pytest.mark.parametrize(
    ('image_path'),
    (
        pytest.param('tests/files/stimuli/pexels-zoorg-1000498.jpg', id='image_path_str'),
        pytest.param(Path('tests/files/stimuli/pexels-zoorg-1000498.jpg'), id='image_path_Path'),
    ),
)
def test_plot_returns_figure_and_axes(image_path):
    """Test that plot returns figure and axes."""
    image_stimulus = from_file(image_path)
    fig, ax = image_stimulus.plot(0)

    assert fig is not None
    assert ax is not None

    assert isinstance(fig, pyplot.Figure)
    assert isinstance(ax, pyplot.Axes)
    pyplot.close(fig)


@pytest.mark.parametrize(
    ('image_path'),
    (
        pytest.param('tests/files/stimuli/pexels-zoorg-1000498.jpg', id='image_path_str'),
        pytest.param(Path('tests/files/stimuli/pexels-zoorg-1000498.jpg'), id='image_path_Path'),
    ),
)
def test_multiple_stimuli(image_path):
    """Test ImageStimulus with multiple images."""
    images = [Path(image_path), Path(image_path)]
    image_stimulus = ImageStimulus(images=images)

    assert len(image_stimulus.images) == 2
    fig1, _ = image_stimulus.plot(0)
    assert fig1 is not None

    pyplot.close(fig1)

    fig2, _ = image_stimulus.plot(1)
    assert fig2 is not None
    pyplot.close(fig2)


def test_from_file_returns_image_stimulus():
    """Test from_file returns ImageStimulus instance."""
    result = from_file('tests/files/stimuli/pexels-zoorg-1000498.jpg')
    assert isinstance(result, ImageStimulus)
    assert len(result.images) == 1


def test_from_files_returns_image_stimulus():
    """Test from_files returns ImageStimulus instance."""
    result = from_files('tests/files/', r'{book_name}-{page_num}-{line_num}.jpg')
    assert isinstance(result, ImageStimulus)
    assert len(result.images) >= 1


@pytest.fixture(name='tiny_image_path')
def fixture_tiny_image_path(tmp_path):
    path = tmp_path / 'stimulus.png'
    image = Image.new('RGB', (3, 2), 'white')
    image.putpixel((0, 0), (255, 0, 0))
    image.save(path)
    return path


@pytest.mark.parametrize(
    ('screen_size', 'screen_origin', 'extent'),
    [
        ((3, 2), 'upper left', (0, 3, 2, 0)),
        ((3, 2), 'center', (-1.5, 1.5, 1, -1)),
        ((8, 6), 'upper left', (0, 3, 2, 0)),
        ((8, 6), 'center', (-4, -1, -1, -3)),
        ((2, 1), 'center', (-1, 2, 1.5, -0.5)),
    ],
    ids=['full-upper-left', 'full-center', 'small-upper-left', 'small-center', 'large-center'],
)
@pytest.mark.parametrize('image_origin', ['upper', 'lower'])
def test_plot_image_stimulus_on_screen_axes(
        tiny_image_path, screen_size, screen_origin, extent, image_origin,
):
    """Align the image with the screen origin while preserving native pixel size."""
    stimulus = ImageStimulus([tiny_image_path], origin=image_origin)
    fig, ax = make_screen_axes(*screen_size, origin=screen_origin)
    xlim, ylim = ax.get_xlim(), ax.get_ylim()

    try:
        returned_fig, returned_ax = stimulus.plot(0, ax=ax)
        artist = ax.images[0]

        assert returned_fig is fig
        assert returned_ax is ax
        assert tuple(artist.get_extent()) == extent
        assert artist.origin == 'upper'
        assert tuple(artist.get_array()[0, 0]) == (255, 0, 0)
        assert ax.get_xlim() == xlim
        assert ax.get_ylim() == ylim
        assert stimulus.origin == image_origin
    finally:
        pyplot.close(fig)


def test_plot_image_stimulus_on_zoomed_screen_axes(tiny_image_path):
    """A zoomed view keeps the original screen anchor."""
    stimulus = ImageStimulus([tiny_image_path], origin='lower')
    fig, ax = pyplot.subplots()

    try:
        make_screen_axes(8, 6, origin='center', ax=ax)
        ax.set_xlim(-2, 2)
        ax.set_ylim(1, -1)
        stimulus.plot(0, ax=ax)

        assert tuple(ax.images[0].get_extent()) == (-4, -1, -1, -3)
        assert ax.get_xlim() == (-2, 2)
        assert ax.get_ylim() == (1, -1)
    finally:
        pyplot.close(fig)


@pytest.fixture(name='standalone_axes')
def fixture_standalone_axes():
    """Let the plot create its own axes."""
    return None


@pytest.fixture(name='ordinary_axes')
def fixture_ordinary_axes():
    """Provide axes with explicit limits and no screen extent."""
    fig, ax = pyplot.subplots()
    ax.set_xlim(-4, 4)
    ax.set_ylim(3, -3)
    yield ax
    pyplot.close(fig)


@pytest.mark.parametrize(
    'axes_fixture', ['standalone_axes', 'ordinary_axes'], ids=['standalone', 'ordinary'],
)
def test_plot_image_stimulus_preserves_native_extent_without_screen(
        tiny_image_path, request, axes_fixture,
):
    """Standalone and ordinary axes keep native image size and orientation."""
    stimulus = ImageStimulus([tiny_image_path], origin='lower')
    ax = request.getfixturevalue(axes_fixture)
    fig, plotted_ax = stimulus.plot(0, ax=ax)

    try:
        artist = plotted_ax.images[0]
        height, width = artist.get_array().shape[:2]
        assert tuple(artist.get_extent()) == (-0.5, width - 0.5, -0.5, height - 0.5)
        assert artist.origin == 'lower'
    finally:
        pyplot.close(fig)
