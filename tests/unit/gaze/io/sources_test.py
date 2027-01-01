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
"""Test Sources metadata population in gaze I/O functions."""
import pytest

from pymovements.gaze.io import from_asc
from pymovements.gaze.io import from_begaze
from pymovements.gaze.io import from_csv
from pymovements.gaze.io import from_ipc


@pytest.mark.parametrize(
    ('load_function', 'example_filename', 'load_kwargs'),
    [
        pytest.param(
            from_csv, 'monocular_example.csv',
            {'pixel_columns': ['x_left_pix', 'y_left_pix']},
            id='from_csv',
        ),
        pytest.param(from_ipc, 'monocular_example.feather', {}, id='from_ipc'),
        pytest.param(from_asc, 'eyelink_monocular_example.asc', {}, id='from_asc'),
        pytest.param(from_begaze, 'didec_example.txt', {}, id='from_begaze'),
    ],
)
class TestLoadFunctionSources:
    def test_adds_source_as_given(
            self, load_function, example_filename, load_kwargs, make_example_file,
    ):
        filepath = make_example_file(example_filename)

        gaze = load_function(filepath, **load_kwargs)

        expected_sources = [filepath.as_posix()]
        assert gaze.metadata['Sources'] == expected_sources
        # The source files are propagated to the events container.
        assert gaze.events.metadata['Sources'] == expected_sources

    def test_accepts_str_filepath(
            self, load_function, example_filename, load_kwargs, make_example_file,
    ):
        filepath = make_example_file(example_filename)

        gaze = load_function(str(filepath), **load_kwargs)

        assert gaze.metadata['Sources'] == [filepath.as_posix()]

    def test_keeps_relative_filepath_relative(
            self, load_function, example_filename, load_kwargs, make_example_file, monkeypatch,
    ):
        filepath = make_example_file(example_filename)
        monkeypatch.chdir(filepath.parent)

        gaze = load_function(filepath.name, **load_kwargs)

        # A standalone load has no dataset root, the path is recorded as given.
        assert gaze.metadata['Sources'] == [filepath.name]

    @pytest.mark.parametrize(
        ('malformed_sources', 'message'),
        [
            pytest.param(
                'raw/sub_1.csv', 'must be a list of path strings',
                id='not_a_list',
            ),
            pytest.param(
                [1], 'entries must be path strings',
                id='non_path_entry',
            ),
        ],
    )
    def test_raises_type_error_on_malformed_sources(
            self, load_function, example_filename, load_kwargs, make_example_file,
            malformed_sources, message,
    ):
        filepath = make_example_file(example_filename)

        with pytest.raises(TypeError, match=message):
            load_function(filepath, metadata={'Sources': malformed_sources}, **load_kwargs)
