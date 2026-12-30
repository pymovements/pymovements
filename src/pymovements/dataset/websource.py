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
import os
import urllib.request
from contextlib import ExitStack
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import KW_ONLY
from email.message import Message
from email.utils import collapse_rfc2231_value
from http.client import HTTPResponse
from pathlib import Path
from typing import Any
from urllib.error import ContentTooShortError
from urllib.error import HTTPError
from urllib.error import URLError
from urllib.parse import unquote
from urllib.parse import urlsplit
from urllib.response import addinfourl
from warnings import warn

from tqdm.auto import tqdm

from pymovements._version import __version__
from pymovements.exceptions import ChecksumError

USER_AGENT: str = f'pymovements/{__version__}'

_CHUNK_SIZE: int = 64 * 1024


@dataclass(frozen=True)
class WebSource:
    """Web-based source of a dataset resource.

    Attributes
    ----------
    url: str
        Primary URL of the resource to be downloaded.
    filename: str | None
        Optional target filename. If omitted, :py:meth:`~pymovements.WebSource.download`
        uses the server's Content-Disposition filename or the final URL's basename.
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
    ) -> Path:
        """Download this resource into `target_dirpath`.

        Tries the primary `url` first, then any `mirrors` in order. Integrity is
        validated via MD5 when available. Returns the local file path.

        When `filename` is omitted, a response is needed to infer the filename even if the
        local file already exists.

        The file is streamed into a temporary ``<filename>.part`` next to the target and moved
        into place once the download has completed, so a failed download never leaves a file at
        the target path.
        """
        dirpath = Path(target_dirpath).expanduser()

        if self.url is None:
            raise AttributeError('WebSource.url must not be None')

        # Attempt downloading from primary URL.
        try:
            return _download_file(
                url=self.url,
                dirpath=dirpath,
                filename=self.filename,
                md5=self.md5,
                verbose=verbose,
                verify_checksum=verify_checksum,
            )
        except (OSError, RuntimeError, ChecksumError) as primary_error:
            # No mirrors to try
            if not self.mirrors:
                raise RuntimeError(f"Downloading resource {self.url} failed.") from primary_error

            warn(UserWarning(f"Downloading resource {self.url} failed. Trying mirror."))

            # Try mirrors in order
            for mirror_idx, mirror_url in enumerate(self.mirrors, start=1):
                try:
                    return _download_file(
                        url=mirror_url,
                        dirpath=dirpath,
                        filename=self.filename,
                        md5=self.md5,
                        verbose=verbose,
                        verify_checksum=verify_checksum,
                    )
                # pylint: disable=overlapping-except
                except (URLError, OSError, RuntimeError) as mirror_error:
                    msg = f"Downloading resource from mirror {mirror_url} failed."
                    if mirror_idx < len(self.mirrors):
                        msg = msg + \
                            f" Trying next mirror ({len(self.mirrors) - mirror_idx} remaining)."
                    warning = UserWarning(msg)
                    warning.__cause__ = mirror_error
                    warn(warning)
                    # Continue to next mirror

            # If we are here, downloading failed for all mirrors.
            raise RuntimeError(
                f"Downloading resource {self.filename or self.url} failed for all mirrors.",
            ) from primary_error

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


def _download_file(
        url: str,
        dirpath: Path,
        filename: str | None,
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
    filename : str | None
        Target filename of saved file. If None, infer it from the response.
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

    with ExitStack() as stack:
        response = None
        if filename is None:
            response = _open_download(url)
            stack.enter_context(response)
            filename = _infer_filename(response)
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
                    print(
                        'Please set verify_checksum to True if you require checksum verification.',
                    )
                return filepath

        if verbose:
            print(f'Downloading {url} to {filepath}')
        if response is None:
            response = _open_download(url)
            stack.enter_context(response)
        _stream_download(response, filepath, verbose=verbose)

    # check integrity of downloaded file
    if verify_checksum and md5:
        if verbose:
            print(f'Checking integrity of {filepath.name}')
        WebSource(url=url, md5=md5).verify_checksum(filepath)

    return filepath


def _open_download(url: str) -> HTTPResponse | addinfourl:
    """Open a single download request and close any HTTP error response."""
    request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    try:
        return urllib.request.urlopen(request)
    except HTTPError as e:
        # Close explicitly to avoid a ResourceWarning for the buffered error response.
        e.close()
        raise


def _infer_filename(response: HTTPResponse | addinfourl) -> str:
    """Use the response's suggested filename or its final URL basename."""
    message = Message()
    message['Content-Disposition'] = response.headers.get('Content-Disposition', '')
    filename = message.get_filename()

    # Extended parameters take precedence when the server also supplies a legacy filename.
    for key, value in message.get_params(header='Content-Disposition') or ():
        if key == 'filename' and isinstance(value, tuple):
            filename = collapse_rfc2231_value(value)
            break

    if not filename:
        url_path = urlsplit(response.geturl()).path
        filename = unquote(url_path.rsplit('/', 1)[-1])

    if not filename or filename != filename.rstrip(' .') or any(
            char in '/\\:<>|?*"' or ord(char) < 32 for char in filename
    ):
        raise RuntimeError('Could not infer a local filename. Specify WebSource.filename.')
    return filename


class _DownloadProgressBar(tqdm):
    """Progress bar for downloads, counting bytes.

    Parameters
    ----------
    **kwargs : Any
    """

    def __init__(self, **kwargs: Any):
        super().__init__(unit='B', unit_scale=True, unit_divisor=1024, miniters=1, **kwargs)


def _stream_download(
        response: HTTPResponse | addinfourl, destination: Path, verbose: bool = True,
) -> None:
    """Stream a download response to its destination.

    The response is streamed into ``<destination>.part`` and moved to
    ``destination`` only after the transfer has completed, so
    a failed download never leaves a file at ``destination``.

    Parameters
    ----------
    response : HTTPResponse | addinfourl
        Open response for the download.
    destination : Path
        Destination path of downloaded file.
    verbose : bool
        If True, show progressbar.

    Raises
    ------
    ContentTooShortError
        If the server announced a content length and the response ended before reaching it.
    OSError
        If writing the temporary file or moving it into place fails.
    """
    part_path = destination.with_name(f'{destination.name}.part')
    completed = False
    try:
        content_length = response.headers.get('Content-Length')
        try:
            expected_size = int(content_length) if content_length is not None else None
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
