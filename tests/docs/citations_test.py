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
"""Tests for dataset citations and bibliography consistency."""
from __future__ import annotations

import json
import re
from pathlib import Path

import bibtexparser
import pytest
import yaml
from conf import collect_dataset_citations  # pylint: disable=import-error

from pymovements import DatasetDefinition

REPO_ROOT = Path(__file__).resolve().parents[2]
BIB_PATH = REPO_ROOT / 'docs' / 'source' / 'bibliography.bib'
DATASETS_DIR = REPO_ROOT / 'src' / 'pymovements' / 'datasets'
PUBLIC_DATASETS_CSV = REPO_ROOT / 'docs' / 'source' / 'datasets' / 'public_datasets.csv'
EXAMPLE_DATASETS = {'ToyDataset', 'ToyDatasetEyeLink'}

CITE_ROLE_PATTERN = re.compile(r':cite(?::[a-z]+)?:`([^`]+)`')
MYST_CITE_PATTERN = re.compile(r'\{cite(?::[a-z]+)?\}`([^`]+)`')
FENCED_CODE_PATTERN = re.compile(r'```.*?```', re.DOTALL)
INLINE_LITERAL_PATTERN = re.compile(r'``.+?``')
ROLE_NAME_CODE_PATTERN = re.compile(r'`:cite(?::[a-z]+)?:`')


def _load_shipped_definitions() -> list[DatasetDefinition]:
    dataset_stems = yaml.safe_load((DATASETS_DIR / 'datasets.yaml').read_text(encoding='utf-8'))
    definitions = [
        DatasetDefinition.from_yaml(DATASETS_DIR / f'{stem}.yaml')
        for stem in dataset_stems
    ]
    return sorted(definitions, key=lambda definition: definition.name)


def _read_base_bib_keys() -> set[str]:
    library = bibtexparser.parse_string(BIB_PATH.read_text(encoding='utf-8'))
    assert not library.failed_blocks, f'Failed to parse bibliography.bib: {library.failed_blocks}'
    keys = [entry.key for entry in library.entries]
    assert len(keys) == len(set(keys)), 'Duplicate keys found in bibliography.bib.'
    return set(keys)


def _extract_cite_keys_from_text(text: str) -> set[str]:
    stripped = FENCED_CODE_PATTERN.sub('', text)
    stripped = INLINE_LITERAL_PATTERN.sub('', stripped)
    stripped = ROLE_NAME_CODE_PATTERN.sub('', stripped)
    keys: set[str] = set()
    for pattern in (CITE_ROLE_PATTERN, MYST_CITE_PATTERN):
        for match in pattern.finditer(stripped):
            for key in match.group(1).split(','):
                cleaned = key.strip()
                if cleaned:
                    keys.add(cleaned)
    return keys


def _read_document_cite_keys(path: Path) -> set[str]:
    if path.suffix == '.ipynb':
        notebook = json.loads(path.read_text(encoding='utf-8'))
        text = '\n'.join(
            ''.join(cell.get('source', []))
            for cell in notebook.get('cells', [])
            if cell.get('cell_type') == 'markdown'
        )
        return _extract_cite_keys_from_text(text)
    return _extract_cite_keys_from_text(path.read_text(encoding='utf-8'))


def test_bibliography_bib_parses_and_has_unique_keys():
    keys = _read_base_bib_keys()
    assert keys


def test_bibliography_bib_contains_no_dataset_keys():
    base_keys = _read_base_bib_keys()
    dataset_cited_keys: set[str] = set()
    for yaml_path in sorted(DATASETS_DIR.glob('*.yaml')):
        if yaml_path.name == 'datasets.yaml':
            continue
        dataset_cited_keys |= _extract_cite_keys_from_text(yaml_path.read_text(encoding='utf-8'))
    dataset_cited_keys |= _extract_cite_keys_from_text(
        PUBLIC_DATASETS_CSV.read_text(encoding='utf-8'),
    )

    overlap = sorted(base_keys & dataset_cited_keys)
    assert not overlap, f'Dataset keys still present in bibliography.bib: {overlap}'


def test_shipped_dataset_citations_parse_and_do_not_conflict():
    base_keys = _read_base_bib_keys()
    definitions = _load_shipped_definitions()

    missing = [
        definition.name
        for definition in definitions
        if definition.name not in EXAMPLE_DATASETS and not definition.citations
    ]
    assert not missing, f'Shipped datasets missing citations: {missing}'

    assembled = collect_dataset_citations(definitions, base_bib_keys=base_keys)
    library = bibtexparser.parse_string(assembled)
    assert not library.failed_blocks
    assert library.entries


def test_all_cite_keys_resolve():
    base_keys = _read_base_bib_keys()
    definitions = _load_shipped_definitions()
    assembled = collect_dataset_citations(definitions, base_bib_keys=base_keys)
    dataset_keys = {entry.key for entry in bibtexparser.parse_string(assembled).entries}
    known_keys = base_keys | dataset_keys

    missing: dict[str, list[str]] = {}
    search_roots = [REPO_ROOT / 'src', REPO_ROOT / 'docs' / 'source']
    suffixes = {'.py', '.yaml', '.yml', '.rst', '.md', '.ipynb', '.csv'}
    for root in search_roots:
        for path in sorted(root.rglob('*')):
            if not path.is_file() or path.suffix not in suffixes:
                continue
            if '_generated' in path.parts or 'meta' in path.parts:
                continue
            for key in sorted(_read_document_cite_keys(path)):
                if key not in known_keys:
                    missing.setdefault(key, []).append(str(path.relative_to(REPO_ROOT)))

    assert not missing, f'Unresolved citation keys: {missing}'


def test_collect_dataset_citations_empty():
    assert collect_dataset_citations([DatasetDefinition(name='Empty')]) == ''


def test_collect_dataset_citations_deduplicates_identical_entries():
    entry = '@article{Shared,\n  author = {Doe, Jane},\n  year = {2025},\n}'
    definitions = [
        DatasetDefinition(name='First', citations=entry),
        DatasetDefinition(name='Second', citations=f'\n{entry}\n'),
    ]

    result = collect_dataset_citations(definitions)

    assert result == f'{entry}\n'


@pytest.mark.parametrize(
    ('definitions', 'base_keys', 'match'),
    [
        pytest.param(
            [DatasetDefinition(name='Bad', citations='@article{Bad, author = {unclosed')],
            (),
            "Failed to parse BibTeX entry in dataset 'Bad'",
            id='parse_error',
        ),
        pytest.param(
            [
                DatasetDefinition(
                    name='Multi',
                    citations='@article{A, year={2025}}\n@article{B, year={2026}}',
                ),
            ],
            (),
            (
                "Each citations item in dataset 'Multi' must contain exactly one "
                'BibTeX entry, found 2.'
            ),
            id='multiple_entries_in_item',
        ),
        pytest.param(
            [DatasetDefinition(name='Empty', citations='')],
            (),
            (
                "Each citations item in dataset 'Empty' must contain exactly one "
                'BibTeX entry, found 0.'
            ),
            id='empty_entry_string',
        ),
        pytest.param(
            [DatasetDefinition(name='NoKey', citations='@article{, year={2025}}')],
            (),
            "BibTeX entry in dataset 'NoKey' has an empty key.",
            id='empty_key',
        ),
        pytest.param(
            [DatasetDefinition(name='Clash', citations='@article{Known, year={2025}}')],
            {'Known'},
            "BibTeX key 'Known' in dataset 'Clash' collides with bibliography.bib.",
            id='collides_with_base_bib',
        ),
        pytest.param(
            [
                DatasetDefinition(
                    name='Dup',
                    citations=['@article{Same, year={2025}}', '@article{Same, year={2025}}'],
                ),
            ],
            (),
            "Duplicate BibTeX key 'Same' within dataset 'Dup'.",
            id='duplicate_within_dataset',
        ),
        pytest.param(
            [
                DatasetDefinition(name='First', citations='@article{Same, year={2025}}'),
                DatasetDefinition(name='Second', citations='@article{Same, year={2026}}'),
            ],
            (),
            "Duplicate BibTeX key 'Same' with differing content in datasets 'First' and 'Second'.",
            id='duplicate_differing_content',
        ),
    ],
)
def test_collect_dataset_citations_invalid_raises(definitions, base_keys, match):
    with pytest.raises(ValueError, match=match):
        collect_dataset_citations(definitions, base_bib_keys=base_keys)
