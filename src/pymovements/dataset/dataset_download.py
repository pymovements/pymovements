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
from typing import TYPE_CHECKING

from pymovements.dataset._utils.archives import extract_archive
from pymovements.dataset.dataset_definition import DatasetDefinition
from pymovements.dataset.dataset_paths import DatasetPaths
from pymovements.exceptions import UnknownFileType

if TYPE_CHECKING:
    from pathlib import Path


def download_dataset(
        definition: DatasetDefinition,
        paths: DatasetPaths,
        *,
        extract: bool = True,
        remove_finished: bool = False,
        resume: bool = True,
        verify_checksum: bool = True,
        verbose: bool = True,
) -> None:
    """Download dataset resources.

    This downloads all resources of the dataset. Per default this also extracts all archives
    into :py:attr:`~pymovements.DatasetPaths.raw`,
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
    extract: bool
        Extract dataset archive files. (default: True)
    remove_finished: bool
        Remove archive files after extraction to every resource destination. (default: False)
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
    """
    sources = definition.resolved_sources()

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
            remove_finished=remove_finished,
            resume=resume,
            verbose=verbose,
        )


def extract_dataset(
        definition: DatasetDefinition,
        paths: DatasetPaths,
        *,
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
    remove_finished: bool
        Remove archive files after extraction to every resource destination. (default: False)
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

    extractions: list[tuple[Path, list[str]]] = []
    remaining_extractions: Counter[Path] = Counter()
    for content, content_directory in content_dirnames.items():
        if not definition.resources.has_content(content):
            continue
        destination_dirpath = getattr(paths, content_directory)
        source_filenames = []
        for resource in definition.resources.filter(content):
            source = definition.resolve_source(resource)
            if source is None:
                continue
            if source.filename is None:
                raise AttributeError(
                    'WebSource.filename must not be None for source of resource '
                    f"with content '{resource.content}'",
                )
            source_filenames.append(source.filename)
            remaining_extractions[paths.downloads / source.filename] += 1
        extractions.append((destination_dirpath, source_filenames))

    shared_downloads = {path for path, count in remaining_extractions.items() if count > 1}
    for destination_dirpath, source_filenames in extractions:
        destination_dirpath.mkdir(parents=True, exist_ok=True)
        for filename in source_filenames:
            source_path = paths.downloads / filename
            remaining_extractions[source_path] -= 1
            keep_source = remove_finished and source_path in shared_downloads
            try:
                extract_archive(
                    source_path=source_path,
                    destination_path=destination_dirpath,
                    recursive=True,
                    remove_finished=remove_finished,
                    keep_source=keep_source,
                    remove_top_level=remove_top_level,
                    resume=resume,
                    verbose=verbose,
                )
            except UnknownFileType:  # just copy file to target if not an archive.
                shutil.copy(source_path, destination_dirpath / filename)
            else:
                if keep_source and remaining_extractions[source_path] == 0:
                    source_path.unlink()
