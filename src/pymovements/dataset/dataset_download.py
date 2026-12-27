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

from pymovements.dataset._utils.archives import extract_archive
from pymovements.dataset.dataset_definition import DatasetDefinition
from pymovements.dataset.dataset_paths import DatasetPaths
from pymovements.dataset.websource import _MAX_RETRIES
from pymovements.dataset.websource import _MAX_RETRY_WAIT
from pymovements.exceptions import UnknownFileType


def download_dataset(
        definition: DatasetDefinition,
        paths: DatasetPaths,
        *,
        extract: bool = True,
        remove_finished: bool = False,
        resume: bool = True,
        verify_checksum: bool = True,
        verbose: bool = True,
        max_retries: int = _MAX_RETRIES,
        max_retry_wait: float = _MAX_RETRY_WAIT,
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
        Remove archive files after extraction. (default: False)
    resume: bool
        Resume previous extraction by skipping existing files.
        Checks for correct size of existing files but not integrity. (default: True)
    verify_checksum : bool
        If True, check integrity by using the md5 checksum. (default: True)
    verbose: bool
        If True, show progress of download and print status messages for integrity checking and
        file extraction. (default: True)
    max_retries: int
        Number of download retries per URL after the initial attempt. ``0`` disables retries.
        (default: 4)
    max_retry_wait: float
        Maximum total time in seconds spent waiting between download attempts across all URLs of
        one resource. (default: 120.0)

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
            max_retries=max_retries,
            max_retry_wait=max_retry_wait,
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

    for content, content_directory in content_dirnames.items():
        if definition.resources.has_content(content):
            destination_dirpath = getattr(paths, content_directory)
            destination_dirpath.mkdir(parents=True, exist_ok=True)
            for resource in definition.resources.filter(content):
                source = definition.resolve_source(resource)
                if source is None:
                    continue
                if source.filename is None:
                    raise AttributeError(
                        'WebSource.filename must not be None for source of resource '
                        f"with content '{resource.content}'",
                    )

                source_path = paths.downloads / source.filename

                try:
                    extract_archive(
                        source_path=source_path,
                        destination_path=destination_dirpath,
                        recursive=True,
                        remove_finished=remove_finished,
                        remove_top_level=remove_top_level,
                        resume=resume,
                        verbose=verbose,
                    )
                except UnknownFileType:  # just copy file to target if not an archive.
                    shutil.copy(source_path, destination_dirpath / source.filename)
