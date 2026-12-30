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
"""Provides private functions for downloading and extracting datasets."""
from __future__ import annotations

import shutil
from collections import Counter
from collections.abc import Sequence
from functools import partial
from pathlib import Path

from pymovements.dataset._utils.archives import extract_archive
from pymovements.dataset.dataset_definition import DatasetDefinition
from pymovements.dataset.dataset_paths import DatasetPaths
from pymovements.exceptions import UnknownFileType


def download_dataset(
        definition: DatasetDefinition,
        paths: DatasetPaths,
        *,
        source_selection: str | Sequence[str] | None = None,
        extract: bool = True,
        remove_finished: bool = False,
        resume: bool = True,
        verify_checksum: bool = True,
        verbose: bool = True,
) -> None:
    """Download dataset resources.

    Download all sources referenced by dataset resources, or only the specified named sources.
    Extract archives needed by the requested resources by default.
    To save space on your device, you can remove the archive files after
    successful extraction with ``remove_finished=True``.

    If a corresponding file already exists in the local system, its checksum is calculated and
    checked against the expected checksum.
    Downloading will be evaded if the integrity of the existing file can be verified.
    If the existing file does not match the expected checksum, it is overwritten with the
    downloaded new file.

    Parameters
    ----------
    definition: DatasetDefinition
        The dataset definition.
    paths: DatasetPaths
        The dataset paths.
    source_selection: str | Sequence[str] | None
        Named sources to download. If None, download all referenced sources. (default: None)
    extract: bool
        Extract dataset archive files. (default: True)
    remove_finished: bool
        Remove archive files after extraction. (default: False)
    resume: bool
        Resume previous extraction by skipping existing files.
        Checks for correct size of existing files but not integrity. (default: True)
    verify_checksum : bool
        If True, check integrity by using the md5 checksum. (default: True)
    verbose: bool
        If True, show progress of download and print status messages for integrity checking and
        file extraction. (default: True)

    Raises
    ------
    AttributeError
        If no downloadable sources are found in the dataset definition.
    RuntimeError
        If downloading a resource failed for all given mirrors.
    ValueError
        If a requested source name is missing from the dataset definition.
    """
    source_names = None
    if source_selection is None:
        sources = definition.resolved_sources()
    else:
        requested = [source_selection] if isinstance(source_selection, str) else source_selection
        source_names = set(requested)
        unknown = source_names.difference(definition.sources)
        if unknown:
            raise ValueError(f'Unknown dataset sources: {", ".join(sorted(unknown))}')
        if not source_names:
            return
        selected = (definition.sources[name] for name in requested)
        sources = list({(source.url, source.filename): source for source in selected}.values())

    if not sources:
        raise AttributeError(
            'No downloadable sources found in DatasetDefinition. '
            'ResourceDefinition.source must be specified to download a dataset.',
        )

    for source in sources:
        source.download(
            target_dirpath=paths.downloads,
            verbose=verbose,
            verify_checksum=verify_checksum,
        )

    if extract:
        extract_dataset(
            definition=definition,
            paths=paths,
            source_names=source_names,
            remove_finished=remove_finished,
            resume=resume,
            verbose=verbose,
        )


def extract_dataset(
        definition: DatasetDefinition,
        paths: DatasetPaths,
        *,
        source_names: set[str] | None = None,
        remove_finished: bool = False,
        remove_top_level: bool = True,
        resume: bool = True,
        verbose: int = 1,
) -> None:
    """Extract downloaded dataset archive files.

    Parameters
    ----------
    definition: DatasetDefinition
        The dataset definition.
    paths: DatasetPaths
        The dataset paths.
    source_names: set[str] | None
        Extract resources referencing these named sources. (default: None)
    remove_finished: bool
        Remove archive files after extraction. (default: False)
    remove_top_level: bool
        If ``True``, remove the top-level directory if it has only one child. (default: True)
    resume: bool
        Resume previous extraction by skipping existing files.
        Checks for correct size of existing files but not integrity. (default: True)
    verbose: int
        Verbosity levels: (1) Print messages for extracting each dataset resource without printing
        messages for recursive archives. (2) Print messages for extracting each dataset resource and
        each recursive archive extract. (default: 1)

    Raises
    ------
    AttributeError
        If a resource resolves to a source without a filename, since such a file can never have
        been downloaded.
    ValueError
        If the resolved sources of the resources conflict (see
        :py:meth:`~pymovements.DatasetDefinition.resolved_sources`).
    """
    # Re-validate resolved sources like the download path does, to catch conflicts
    # introduced by mutation after initialization.
    definition.resolved_sources()

    content_dirnames = {
        'gaze': 'raw',
        'precomputed_events': 'precomputed_events',
        'precomputed_reading_measures': 'precomputed_reading_measures',
        'textstimulus': 'stimuli',
        'TextStimulus': 'stimuli',
        'imagestimulus': 'stimuli',
        'ImageStimulus': 'stimuli',
    }

    extraction_jobs: list[tuple[Path, Path]] = []
    for content, content_directory in content_dirnames.items():
        resources = [
            resource for resource in definition.resources.filter(content)
            if source_names is None or (
                isinstance(resource.source, str) and resource.source in source_names
            )
        ]
        if not resources:
            continue
        destination_dirpath = getattr(paths, content_directory)
        destination_dirpath.mkdir(parents=True, exist_ok=True)
        for resource in resources:
            source = definition.resolve_source(resource)
            if source is None:
                continue
            if source.filename is None:
                raise AttributeError(
                    'WebSource.filename must not be None for source of resource '
                    f"with content '{resource.content}'",
                )
            extraction_jobs.append((paths.downloads / source.filename, destination_dirpath))

    remaining = Counter(source_path for source_path, _ in extraction_jobs)
    for source_path, destination_dirpath in extraction_jobs:
        remaining[source_path] -= 1
        extract = extract_archive
        if remove_finished and remaining[source_path] > 0:
            extract = partial(extract_archive, keep_source=True)
        try:
            extract(
                source_path=source_path,
                destination_path=destination_dirpath,
                recursive=True,
                remove_finished=remove_finished,
                remove_top_level=remove_top_level,
                resume=resume,
                verbose=verbose,
            )
        except UnknownFileType:  # just copy file to target if not an archive.
            shutil.copy(source_path, destination_dirpath / source_path.name)
