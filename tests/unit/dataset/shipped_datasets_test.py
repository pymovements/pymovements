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
"""Test the correctness of all shipped dataset definitions."""
import pytest

from pymovements.dataset.dataset_library import DatasetLibrary


@pytest.fixture(name='definition')
def fixture_definition(name):
    """Get the dataset definition for a given name."""
    return DatasetLibrary.get(name)


@pytest.mark.parametrize('name', DatasetLibrary.names())
def test_shipped_definition_constructs(definition, name):
    """Test that the shipped definition constructs and passes init validation."""
    assert definition.name == name


@pytest.mark.parametrize('name', DatasetLibrary.names())
def test_shipped_definition_sources_no_duplicate_url_filename(definition):
    """Test that sources contains no duplicate (url, filename) pairs."""
    urls_filenames = [(s.url, s.filename) for s in definition.sources.values()]
    assert len(urls_filenames) == len(set(urls_filenames)), \
        f'Duplicate (url, filename) pairs in sources of {definition.name}: {urls_filenames}'


@pytest.mark.parametrize('name', DatasetLibrary.names())
def test_shipped_definition_resolves_sources_without_conflicts(definition):
    """Test that all resource sources resolve to downloadable sources without conflicts."""
    assert definition.resolved_sources()
