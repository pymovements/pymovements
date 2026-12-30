# Copyright (c) 2022-2026 The pymovements Project Authors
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
"""WebSource definition and download helper."""
from __future__ import annotations

import errno
import hashlib
import math
import os
import random
import time
import urllib.request
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import KW_ONLY
from datetime import datetime
from datetime import timezone
from email.utils import parsedate_to_datetime
from http.client import IncompleteRead
from pathlib import Path
from typing import Any
from urllib.error import ContentTooShortError
from urllib.error import HTTPError
from urllib.error import URLError
from warnings import warn

from tqdm.auto import tqdm

from pymovements._version import __version__
from pymovements.exceptions import ChecksumError

USER_AGENT: str = f'pymovements/{__version__}'

_CHUNK_SIZE: int = 64 * 1024

_MAX_RETRIES: int = 4
_MAX_RETRY_WAIT: float = 120.0

_RETRY_BACKOFF_BASE: float = 1.0
_RETRY_BACKOFF_JITTER: float = 0.25
_RETRYABLE_HTTP_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_RETRY_AFTER_HTTP_STATUS_CODES = frozenset({429, 503})


@dataclass
class _RetryState:
    """Shared retry state for all URLs of one resource."""

    remaining_wait: float
    attempts: int = 0


@dataclass(frozen=True)
class WebSource:
    """Web-based source of a dataset resource.

    Attributes
    ----------
    url: str
        Primary URL of the resource to be downloaded.
    filename: str | None
        Optional target filename. Must be provided for calling
        :py:meth:`~pymovements.WebSource.download`.
    md5: str | None
        Optional MD5 checksum for integrity verification.
    mirrors: list[str] | None
        Optional list of full mirror URLs. Tried in order if primary URL fails.
    """

    url: str

    _: KW_ONLY

    filename: str | None = None
    md5: str | None = None
    mirrors: list[str] | None = None

    @staticmethod
    def from_dict(data: dict[str, Any]) -> WebSource:
        """Create a `WebSource` from a dictionary."""
        return WebSource(
            url=data.get('url'),  # type: ignore[arg-type]
            filename=data.get('filename'),
            md5=data.get('md5'),
            mirrors=data.get('mirrors'),
        )

    def to_dict(self, *, exclude_none: bool = True) -> dict[str, Any]:
        """Serialize this `WebSource` to a dictionary.

        Omits None values if `exclude_none` is True.
        """
        data = asdict(self)
        if exclude_none:
            return {key: value for key, value in data.items() if value}
        return data

    def download(
            self,
            target_dirpath: Path | str,
            *,
            verify_checksum: bool = True,
            verbose: bool = True,
            max_retries: int = _MAX_RETRIES,
            max_retry_wait: float = _MAX_RETRY_WAIT,
    ) -> Path:
        """Download this resource into `target_dirpath`.

        Tries the primary `url` first, then any `mirrors` in order. Integrity is
        validated via MD5 when available. Returns the local file path.

        Transient failures (HTTP 429, 500, 502, 503, 504, connection errors, timeouts and
        interrupted transfers) are retried with exponential backoff and jitter. A ``Retry-After``
        header on HTTP 429 or 503 is honored. The total time spent waiting is capped at
        ``max_retry_wait`` seconds across all URLs of this resource. Other errors are not retried
        on the same URL. This includes checksum mismatches, which only fall back to the mirrors.

        The file is streamed into a temporary ``<filename>.part`` next to the target and moved
        into place once the download has completed, so a failed download never leaves a file at
        the target path.

        Parameters
        ----------
        target_dirpath: Path | str
            Directory to download the resource into.
        verify_checksum: bool
            If True, check integrity by using the MD5 checksum. (default: True)
        verbose: bool
            If True, show a progress bar and print retry notices. (default: True)
        max_retries: int
            Number of retries per URL after the initial attempt. ``0`` disables retries.
            (default: 4)
        max_retry_wait: float
            Maximum total time in seconds spent waiting between attempts across all URLs of this
            resource. (default: 120.0)

        Returns
        -------
        Path
            Filepath to downloaded file.

        Raises
        ------
        AttributeError
            If url or filename is None.
        ValueError
            If ``max_retries`` or ``max_retry_wait`` is negative.
        RuntimeError
            If downloading fails.
        """
        dirpath = Path(target_dirpath).expanduser()

        if self.url is None:
            raise AttributeError('WebSource.url must not be None')
        if self.filename is None:
            raise AttributeError('WebSource.filename must not be None')
        if max_retries < 0:
            raise ValueError('max_retries must be non-negative')
        if max_retry_wait < 0:
            raise ValueError('max_retry_wait must be non-negative')

        state = _RetryState(remaining_wait=max_retry_wait)

        # Attempt downloading from primary URL.
        try:
            return _download_url_with_retries(
                url=self.url,
                dirpath=dirpath,
                filename=self.filename,
                md5=self.md5,
                verbose=verbose,
                verify_checksum=verify_checksum,
                max_retries=max_retries,
                state=state,
            )
        except (OSError, RuntimeError, ChecksumError, IncompleteRead) as primary_error:
            # No mirrors to try
            if not self.mirrors:
                raise _download_failed_error(
                    f'Downloading resource {self.url} failed',
                    state.attempts,
                    primary_error,
                ) from primary_error

            warn(UserWarning(f"Downloading resource {self.url} failed. Trying mirror."))

            last_error = primary_error
            # Try mirrors in order
            for mirror_idx, mirror_url in enumerate(self.mirrors, start=1):
                try:
                    return _download_url_with_retries(
                        url=mirror_url,
                        dirpath=dirpath,
                        filename=self.filename,
                        md5=self.md5,
                        verbose=verbose,
                        verify_checksum=verify_checksum,
                        max_retries=max_retries,
                        state=state,
                    )
                except (OSError, RuntimeError, ChecksumError, IncompleteRead) as mirror_error:
                    last_error = mirror_error
                    msg = f"Downloading resource from mirror {mirror_url} failed."
                    if mirror_idx < len(self.mirrors):
                        msg = msg + \
                            f" Trying next mirror ({len(self.mirrors) - mirror_idx} remaining)."
                    warning = UserWarning(msg)
                    warning.__cause__ = mirror_error
                    warn(warning)
                    # Continue to next mirror

            # If we are here, downloading failed for all mirrors.
            raise _download_failed_error(
                f'Downloading resource {self.filename} failed for all mirrors',
                state.attempts,
                last_error,
            ) from last_error

    def verify_checksum(self, path: Path, *, chunk_size: int = 1024 * 1024) -> None:
        """Verify file integrity by comparing MD5 checksums.

        The checksum from `path` is compared against :py:attr:`~pymovements.WebSource.md5`.

        Parameters
        ----------
        path: Path
            Path to file to verify checksum for.
        chunk_size : int
            Byte size of processed chunks. (default: 1024 * 1024)

        Raises
        ------
        ChecksumError
            If file checksum does not match passed `md5` or `filepath` doesn't exist.
        FileNotFoundError
            If file does not exist.
        TypeError
            If :py:attr:`~pymovements.WebSource.md5` is not of type string.
        """
        if not isinstance(self.md5, str):
            raise TypeError(
                f"WebSource.md5 must be of type string but got {type(self.md5).__name__}",
            )

        if not path.is_file():
            raise FileNotFoundError(
                errno.ENOENT,  # errno
                os.strerror(errno.ENOENT),  # strerror
                path,  # filename
            )

        # Calculate checksum and check for match.
        actual_checksum = WebSource.checksum(path, chunk_size=chunk_size)

        if actual_checksum != self.md5:
            raise ChecksumError(
                expected=self.md5,
                actual=actual_checksum,
                path=path,
                algorithm='MD5',
            )

    @staticmethod
    def checksum(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
        """Calculate MD5 checksum.

        Parameters
        ----------
        path: Path
            Path to file to calculate checksum for.
        chunk_size : int
            Byte size of processed chunks. (default: 1024 * 1024)

        Returns
        -------
        str
            Calculated MD5 checksum.
        """
        # Setting the `usedforsecurity` flag does not change anything about the functionality, but
        # indicates that we are not using the MD5 checksum for cryptography.
        # This enables its usage in restricted environments like FIPS without raising an error.
        file_md5 = hashlib.new('md5', usedforsecurity=False)

        with open(path, 'rb') as f:
            while chunk := f.read(chunk_size):
                file_md5.update(chunk)
        return file_md5.hexdigest()


def _download_failed_error(message: str, attempts: int, error: Exception) -> RuntimeError:
    """Build the final download error naming the attempts made.

    Parameters
    ----------
    message: str
        Leading error message.
    attempts: int
        Number of attempts made.
    error: Exception
        Last error that caused the download to fail.

    Returns
    -------
    RuntimeError
        Error with attempt count and last error message.
    """
    attempt_word = 'attempt' if attempts == 1 else 'attempts'
    return RuntimeError(f'{message} after {attempts} {attempt_word}: {error}')


def _download_url_with_retries(
        *,
        url: str,
        dirpath: Path,
        filename: str,
        md5: str | None,
        verify_checksum: bool,
        verbose: bool,
        max_retries: int,
        state: _RetryState,
) -> Path:
    """Download one URL, retrying transient errors within the shared wait budget.

    Parameters
    ----------
    url: str
        URL of file to be downloaded.
    dirpath: Path
        Path to directory where file will be saved to.
    filename: str
        Target filename of saved file.
    md5: str | None
        MD5 checksum of downloaded file.
    verify_checksum: bool
        If True, check integrity by using the md5 checksum.
    verbose: bool
        If True, print retry notices.
    max_retries: int
        Number of retries after the initial attempt.
    state: _RetryState
        Shared retry state across all URLs of one resource.

    Returns
    -------
    Path
        Filepath to downloaded file.
    """
    retry_number = 0
    while True:
        state.attempts += 1
        try:
            return _download_file(
                url=url,
                dirpath=dirpath,
                filename=filename,
                md5=md5,
                verbose=verbose,
                verify_checksum=verify_checksum,
            )
        except (URLError, ConnectionError, TimeoutError, IncompleteRead) as error:
            if not _is_retryable_error(error) or retry_number >= max_retries:
                raise

            retry_after = _retry_after_seconds(error)
            if retry_after is not None and retry_after > state.remaining_wait:
                raise RuntimeError(
                    f'Retry-After of {retry_after:g} seconds exceeds remaining retry wait '
                    f'budget of {state.remaining_wait:g} seconds.',
                ) from error

            delay = retry_after if retry_after is not None else _backoff_delay(retry_number)
            if delay > state.remaining_wait:
                if state.remaining_wait <= 0:
                    raise
                delay = state.remaining_wait

            if verbose:
                print(
                    f'Retrying {url} in {delay:g} seconds '
                    f'(attempt {retry_number + 2} of {max_retries + 1}).',
                )
            time.sleep(delay)
            state.remaining_wait -= delay
            retry_number += 1


def _is_retryable_error(error: Exception) -> bool:
    """Return whether a download error is transient and can be retried.

    Parameters
    ----------
    error: Exception
        Error raised by a download attempt.

    Returns
    -------
    bool
        True if the error is retryable.
    """
    if isinstance(error, HTTPError):
        return error.code in _RETRYABLE_HTTP_STATUS_CODES
    return isinstance(error, (URLError, ConnectionError, TimeoutError, IncompleteRead))


def _retry_after_seconds(error: Exception) -> float | None:
    """Return the delay requested by a Retry-After header, if present and valid.

    Parameters
    ----------
    error: Exception
        Error raised by a download attempt.

    Returns
    -------
    float | None
        Requested delay in seconds, or None if the error has no applicable header.
    """
    if not isinstance(error, HTTPError):
        return None
    if error.code not in _RETRY_AFTER_HTTP_STATUS_CODES:
        return None
    retry_after = error.headers.get('Retry-After') if error.headers else None
    if retry_after is None:
        return None

    retry_after = retry_after.strip()
    try:
        seconds = float(retry_after)
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(retry_after)
        except (TypeError, ValueError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        seconds = (retry_at - datetime.now(timezone.utc)).total_seconds()

    if not math.isfinite(seconds):
        return None
    return max(0.0, seconds)


def _backoff_delay(retry_number: int) -> float:
    """Return the jittered exponential backoff delay for a retry.

    Parameters
    ----------
    retry_number: int
        Zero-based retry index.

    Returns
    -------
    float
        Delay in seconds.
    """
    delay = _RETRY_BACKOFF_BASE * (2 ** retry_number)
    return delay * random.uniform(
        1 - _RETRY_BACKOFF_JITTER,
        1 + _RETRY_BACKOFF_JITTER,
    )


def _download_file(
        url: str,
        dirpath: Path,
        filename: str,
        md5: str | None = None,
        *,
        verify_checksum: bool = True,
        verbose: bool = True,
) -> Path:
    """Download a file from a URL and place it in root.

    Parameters
    ----------
    url : str
        URL of file to be downloaded.
    dirpath : Path
        Path to directory where file will be saved to.
    filename : str
        Target filename of saved file.
    md5 : str | None
        MD5 checksum of downloaded file. If None, do not check. (default: None)
    verify_checksum : bool
        If True, check integrity by using the md5 checksum. (default: True)
    verbose : bool
        If True, show a progress bar and print info messages on the downloading file.
        (default: True)

    Returns
    -------
    Path
        Filepath to downloaded file.

    Raises
    ------
    OSError
        If the download process failed.
    ChecksumError
        If the MD5 checksum of the downloaded file did not match the expected checksum.
    """
    dirpath = dirpath.expanduser()
    dirpath.mkdir(parents=True, exist_ok=True)
    filepath = dirpath / filename

    if filepath.is_file():
        if verify_checksum and md5:
            if verbose:
                print('Verifying existing file:', filepath)
            try:
                WebSource(url=url, md5=md5).verify_checksum(filepath)
            except ChecksumError as e:
                if verbose:
                    print('Local file failed checksum verification:')
                    print(f"expected '{e.expected}', got '{e.actual}'")
                    print('Re-downloading file.')
            else:
                if verbose:
                    print('Using existing verified file:', filepath)
                return filepath
        else:
            if verbose:
                print('Using existing unverified file:', filepath)
                print('Please set verify_checksum to True if you require checksum verification.')
            return filepath

    if verbose:
        print(f'Downloading {url} to {filepath}')

    # download the file
    _download_url(url=url, destination=filepath, verbose=verbose)

    # check integrity of downloaded file
    if verify_checksum and md5:
        if verbose:
            print(f'Checking integrity of {filepath.name}')
        WebSource(url=url, md5=md5).verify_checksum(filepath)

    return filepath


class _DownloadProgressBar(tqdm):
    """Progress bar for downloads, counting bytes.

    Parameters
    ----------
    **kwargs : Any
    """

    def __init__(self, **kwargs: Any):
        super().__init__(unit='B', unit_scale=True, unit_divisor=1024, miniters=1, **kwargs)


def _download_url(url: str, destination: Path, verbose: bool = True) -> None:
    """Download file from URL and save to destination.

    A single request is issued, redirects are followed by urllib. The response is streamed into
    ``<destination>.part`` and moved to ``destination`` only after the transfer has completed, so
    a failed download never leaves a file at ``destination``.

    Parameters
    ----------
    url : str
        URL of file to be downloaded.
    destination : Path
        Destination path of downloaded file.
    verbose : bool
        If True, show progressbar.

    Raises
    ------
    HTTPError
        If the server returns an HTTP error status.
    URLError
        If the connection to the server fails.
    ContentTooShortError
        If the server announced a content length and the response ended before reaching it.
    OSError
        If writing the temporary file or moving it into place fails.
    """
    request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    try:
        response = urllib.request.urlopen(request)
    except HTTPError as e:
        # Close explicitly, otherwise the buffered error response leaks a temporary file
        # on Python 3.14, causing a ResourceWarning during garbage collection.
        e.close()
        raise

    part_path = destination.with_name(f'{destination.name}.part')
    completed = False
    try:
        with response:
            try:
                expected_size = int(response.headers.get('Content-Length'))
            except (TypeError, ValueError):
                # A missing or malformed header means no expected size.
                expected_size = None

            with open(part_path, 'wb') as part_file, _DownloadProgressBar(
                    desc=destination.name, total=expected_size, disable=not verbose,
            ) as progress_bar:
                bytes_read = 0
                while chunk := response.read(_CHUNK_SIZE):
                    part_file.write(chunk)
                    bytes_read += len(chunk)
                    progress_bar.update(len(chunk))

                progress_bar.total = bytes_read
                if expected_size is not None and bytes_read < expected_size:
                    raise ContentTooShortError(
                        f'retrieval incomplete: got only {bytes_read} out of {expected_size} bytes',
                        (str(destination), response.headers),
                    )

        os.replace(part_path, destination)
        completed = True
    finally:
        if not completed:
            part_path.unlink(missing_ok=True)
