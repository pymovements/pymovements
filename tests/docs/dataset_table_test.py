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
"""Test dataset overview table documentation."""
import csv
import json
import re

import pytest

EXPECTED_HEADER = [
    'Dataset',
    'Content',
    '# Subjects',
    '# Sessions per Subject',
    'Sampling Rate',
    'Stimulus Type',
]
CONTENT_ORDER = ('Samples', 'Events', 'Reading Measures')


@pytest.mark.parametrize('filename', ['public_datasets.csv', 'example_datasets.csv'])
def test_dataset_table_uses_content_column(request: pytest.FixtureRequest, filename: str) -> None:
    """Require merged Content column with valid ordered content types."""
    csv_path = request.config.rootpath / 'docs' / 'source' / 'datasets' / filename
    with csv_path.open(encoding='utf-8', newline='') as csv_file:
        rows = list(csv.reader(csv_file))

    assert rows[0] == EXPECTED_HEADER
    for row_number, row in enumerate(rows[1:], start=2):
        assert len(row) == len(EXPECTED_HEADER), f'{filename}:{row_number} has {len(row)} columns'
        items = row[1].split(', ')
        assert items and all(item in CONTENT_ORDER for item in items), (
            f'{filename}:{row_number} has invalid Content value: {row[1]!r}'
        )
        expected_items = [item for item in CONTENT_ORDER if item in items]
        assert items == expected_items, (
            f'{filename}:{row_number} Content is unordered or duplicated: {row[1]!r}'
        )


def test_dataset_index_table_widths_match_columns(request: pytest.FixtureRequest) -> None:
    """Require every csv-table widths directive in datasets/index.rst to match column count."""
    index_path = request.config.rootpath / 'docs' / 'source' / 'datasets' / 'index.rst'
    widths_directives = re.findall(r':widths:\s*(.+)', index_path.read_text(encoding='utf-8'))

    assert len(widths_directives) == 2
    for widths in widths_directives:
        columns = [column.strip() for column in widths.split(',')]
        assert len(columns) == len(EXPECTED_HEADER)


def test_contributing_datasets_documents_content_column(request: pytest.FixtureRequest) -> None:
    """Require contributing-datasets guide to document the merged Content column."""
    notebook_path = (
        request.config.rootpath
        / 'docs'
        / 'source'
        / 'contributing'
        / 'contributing-datasets.ipynb'
    )
    notebook = json.loads(notebook_path.read_text(encoding='utf-8'))
    markdown = '\n'.join(
        ''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'markdown'
    )

    assert '**Content:**' in markdown
    assert 'Samples / Events / Reading Measures' not in markdown
    assert ',X,,,' not in markdown
