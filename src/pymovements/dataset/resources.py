# Copyright (c) 2025-2026 The pymovements Project Authors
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
"""ResourceDefinitions and ResourceDefinition module."""
from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Sequence
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import KW_ONLY
from dataclasses import replace
from typing import Any

from deprecated.sphinx import deprecated

from pymovements._utils.checks import check_is_mutual_exclusive
from pymovements._utils.html import repr_html
from pymovements._utils.strings import curly_to_regex
from pymovements.dataset.websource import WebSource


@repr_html()
@dataclass
class ResourceDefinition:
    """ResourceDefinition definition.

    Attributes
    ----------
    content: str
        The content type of the resource.
    source: str | WebSource | None
        The source of the downloadable resource, either an inline :py:class:`~.WebSource` or a
        string referencing a key of
        :py:attr:`~pymovements.DatasetDefinition.sources`. (default: None)
    filename_pattern: str | None
        The filename pattern of the resource files. Named groups will
        be parsed as metadata will appear in the `fileinfo` dataframe. (default: None)
    filename_pattern_schema_overrides: dict[str, type] | None
        If named groups are present in the `filename_pattern`, this specifies their particular
        datatypes. Keys must match named groups in the `filename_pattern`. (default: None)
    load_function: str | None
        The name of the function used to load the data files. If None, the function is determined
        by the file extension. Refer to :ref:`gaze-io` for available function names. (default: None)
    load_kwargs: dict[str, Any]
        A dictionary of additional keyword arguments that are passed to the ``load_function``.
    url: str | None
        The URL to the downloadable resource. (default: None)

        .. deprecated:: v0.26.2
            Please use ``source`` instead.
            This property will be removed in v0.31.0.
    filename: str | None
        The target filename of the downloadable resource. (default: None)

        .. deprecated:: v0.26.2
            Please use ``source`` instead.
            This property will be removed in v0.31.0.
    md5: str | None
        The MD5 checksum of the downloadable resource. (default: None)

        .. deprecated:: v0.26.2
            Please use ``source`` instead.
            This property will be removed in v0.31.0.
    mirrors: list[str] | None
        A list of additional mirror URLs to download the resource. (default: None)

        .. deprecated:: v0.26.2
            Please use ``source`` instead.
            This property will be removed in v0.31.0.

    Parameters
    ----------
    content: str
        The content type of the resource.
    source: str | WebSource | None
        The source of the downloadable resource, either an inline :py:class:`~.WebSource` or a
        string referencing a key of
        :py:attr:`~pymovements.DatasetDefinition.sources`. (default: None)
    url: str | None
        The URL to the downloadable resource. (default: None)
    filename: str | None
        The target filename of the downloadable resource. This may be an archive. (default: None)
    mirrors: list[str] | None
        An optional list of additional mirror URLs to download the resource. If downloading the
        resource from :py:attr:`~pymovements.ResourceDefinition.url` fails, these mirror URLs are
        used in order of appearance. (default: None)
    md5: str | None
        The MD5 checksum of the downloadable resource. (default: None)
    filename_pattern: str | None
        The filename pattern of the resource files. Named groups will
        be parsed as metadata will appear in the `fileinfo` dataframe. (default: None)
    filename_pattern_schema_overrides: dict[str, type] | None
        If named groups are present in the `filename_pattern`, this specifies their particular
        datatypes. Keys must match named groups in the `filename_pattern`. (default: None)
    load_function: str | None
        The name of the function used to load the data files. If None, the function is determined
        by the file extension. Refer to :ref:`gaze-io` for available function names. (default: None)
    load_kwargs: dict[str, Any] | None
        A dictionary of additional keyword arguments that are passed to the ``load_function``.
        (default: None)
    """

    content: str

    _: KW_ONLY

    source: str | WebSource | None = None

    filename_pattern: str | None = None
    filename_pattern_schema_overrides: dict[str, type] | None = None

    load_function: str | None = None
    load_kwargs: dict[str, Any]

    def __init__(
            self,
            content: str,
            *,
            source: str | WebSource | None = None,
            url: str | None = None,
            filename: str | None = None,
            mirrors: list[str] | None = None,
            md5: str | None = None,
            filename_pattern: str | None = None,
            filename_pattern_schema_overrides: dict[str, type] | None = None,
            load_function: str | None = None,
            load_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.content = content

        self.source = source
        # The assignments in the following block will raise deprecation warnings if not None.
        if url is not None:
            check_is_mutual_exclusive(source=source, url=url)
            self.url = url
        if filename is not None:
            check_is_mutual_exclusive(source=source, filename=filename)
            self.filename = filename
        if md5 is not None:
            check_is_mutual_exclusive(source=source, md5=md5)
            self.md5 = md5
        if mirrors is not None:
            check_is_mutual_exclusive(source=source, mirrors=mirrors)
            self.mirrors = mirrors

        self.filename_pattern = filename_pattern
        self.filename_pattern_schema_overrides = filename_pattern_schema_overrides
        self.load_function = load_function

        if load_kwargs is None:
            load_kwargs = {}
        self.load_kwargs = load_kwargs

        self._validate_filename_pattern_schema_overrides()

    def _validate_filename_pattern_schema_overrides(self) -> None:
        """Validate schema override keys against the named groups of the filename pattern."""
        if not self.filename_pattern_schema_overrides:
            return

        named_groups = (
            {} if self.filename_pattern is None
            else curly_to_regex(self.filename_pattern).groupindex
        )
        unknown_keys = sorted(
            key for key in self.filename_pattern_schema_overrides if key not in named_groups
        )
        if unknown_keys:
            available = ', '.join(named_groups) or 'none'
            raise ValueError(
                'filename_pattern_schema_overrides contains keys that are not named groups '
                f'in filename_pattern {self.filename_pattern!r}: '
                f"{', '.join(repr(key) for key in unknown_keys)}. "
                f'Available named groups: {available}.',
            )

    def _inline_websource(self, attr: str) -> WebSource | None:
        """Return the inline ``WebSource``, raising if the source is a named reference."""
        if isinstance(self.source, str):
            raise AttributeError(
                f"ResourceDefinition.{attr} is not available because this resource's source "
                f"is a named reference ('{self.source}'). "
                'Look it up in DatasetDefinition.sources instead.',
            )
        return self.source

    def _get_websource_attribute(self, attr: str) -> Any:
        """Return an attribute of the inline ``WebSource``, or ``None`` without a source."""
        source = self._inline_websource(attr)
        return getattr(source, attr) if source else None

    @property
    @deprecated(
        reason='Please use ResourceDefinition.source instead. '
               'This property will be removed in v0.31.0.',
        version='v0.26.2',
    )
    def url(self) -> str | None:
        """The URL to the downloadable resource.

        .. deprecated:: v0.26.2
           Please use ResourceDefinition.source instead.
           This property will be removed in v0.31.0.

        Returns
        -------
        str | None
            The URL to the downloadable resource.
        """
        return self._get_websource_attribute('url')

    @url.setter
    @deprecated(
        reason='Please use ResourceDefinition.source instead. '
               'This property will be removed in v0.31.0.',
        version='v0.26.2',
    )
    def url(self, data: str) -> None:
        source = self._inline_websource('url')
        if source is None:
            self.source = WebSource(url=data)
        else:
            self.source = replace(source, url=data)

    @property
    @deprecated(
        reason='Please use ResourceDefinition.source instead. '
               'This property will be removed in v0.31.0.',
        version='v0.26.2',
    )
    def filename(self) -> str | None:
        """The target filename of the downloadable resource. This may be an archive.

        .. deprecated:: v0.26.2
           Please use ResourceDefinition.source instead.
           This property will be removed in v0.31.0.

        Returns
        -------
        str | None
            The target filename of the downloadable resource. This may be an archive.
        """
        return self._get_websource_attribute('filename')

    @filename.setter
    @deprecated(
        reason='Please use ResourceDefinition.source instead. '
               'This property will be removed in v0.31.0.',
        version='v0.26.2',
    )
    def filename(self, data: str) -> None:
        source = self._inline_websource('filename')
        if source is None:
            self.source = WebSource(url=None, filename=data)  # type: ignore[arg-type]
        else:
            self.source = replace(source, filename=data)

    @property
    @deprecated(
        reason='Please use ResourceDefinition.source instead. '
               'This property will be removed in v0.31.0.',
        version='v0.26.2',
    )
    def md5(self) -> str | None:
        """The MD5 checksum of the downloadable resource.

        .. deprecated:: v0.26.2
           Please use ResourceDefinition.source instead.
           This property will be removed in v0.31.0.

        Returns
        -------
        str | None
            The MD5 checksum of the downloadable resource.
        """
        return self._get_websource_attribute('md5')

    @md5.setter
    @deprecated(
        reason='Please use ResourceDefinition.source instead. '
               'This property will be removed in v0.31.0.',
        version='v0.26.2',
    )
    def md5(self, data: str) -> None:
        source = self._inline_websource('md5')
        if source is None:
            self.source = WebSource(url=None, md5=data)  # type: ignore[arg-type]
        else:
            self.source = replace(source, md5=data)

    @property
    @deprecated(
        reason='Please use ResourceDefinition.source instead. '
               'This property will be removed in v0.31.0.',
        version='v0.26.2',
    )
    def mirrors(self) -> list[str] | None:
        """A list of additional mirror URLs to download the resource.

        .. deprecated:: v0.26.2
           Please use ResourceDefinition.source instead.
           This property will be removed in v0.31.0.

        Returns
        -------
        list[str] | None
            A list of additional mirror URLs to download the resource.
        """
        return self._get_websource_attribute('mirrors')

    @mirrors.setter
    @deprecated(
        reason='Please use ResourceDefinition.source instead. '
               'This property will be removed in v0.31.0.',
        version='v0.26.2',
    )
    def mirrors(self, data: list[str]) -> None:
        source = self._inline_websource('mirrors')
        if source is None:
            self.source = WebSource(url=None, mirrors=data)  # type: ignore[arg-type]
        else:
            self.source = replace(source, mirrors=data)

    @staticmethod
    def from_dict(dictionary: dict[str, Any]) -> ResourceDefinition:
        """Create a ``Resource`` instance from a dictionary.

        Parameters
        ----------
        dictionary : dict[str, Any]
            A dictionary containing Resource parameters.

        Returns
        -------
        ResourceDefinition
            An initialized ``Resource`` instance.
        """
        if 'source' in dictionary and dictionary['source'] is not None:
            if isinstance(dictionary['source'], dict):
                dictionary['source'] = WebSource.from_dict(dictionary['source'])
            elif not isinstance(dictionary['source'], (str, WebSource)):
                raise TypeError(
                    'source must be str, WebSource or dict, '
                    f"but is {type(dictionary['source']).__name__}",
                )

        return ResourceDefinition(**dictionary)

    def to_dict(self, *, exclude_none: bool = True) -> dict[str, Any]:
        """Convert the ``ResourceDefinition`` instance into a dictionary.

        Parameters
        ----------
        exclude_none: bool
            Exclude attributes that are either ``None`` or that are objects that evaluate to
            ``False`` (e.g., ``[]``, ``{}``). Attributes of type ``bool``, ``int``, and ``float``
            are not excluded.

        Returns
        -------
        dict[str, Any]
            ``dict`` representation of ``ResourceDefinition``.
        """
        data = asdict(self)

        # Exclude fields that evaluate to False (False, None, [], {})
        if exclude_none:
            for key, value in list(data.items()):
                if not isinstance(value, (bool, int, float)) and not value:
                    del data[key]

        # Convert source object field to dictionary.
        if 'source' in data and isinstance(self.source, WebSource):
            data['source'] = self.source.to_dict(exclude_none=exclude_none)

        return data


class ResourceDefinitions(list):
    """List of :py:class:`~pymovements.ResourceDefinition` instances.

    Parameters
    ----------
    resources: Iterable[ResourceDefinition | dict[str, Any]] | None
        An iterable of :py:class:`~.ResourceDefinition` instances or dictionaries containing
        :py:class:`~.ResourceDefinition` parameters. In case an element is a dictionary, it will be
        converted using :py:meth:`~.ResourceDefinition.from_dict()`.
    """

    def __init__(
            self, resources: Iterable[ResourceDefinition | dict[str, Any]] | None = None,
    ) -> None:
        if resources is None:
            resources = []

        _resources: Iterable[ResourceDefinition] = [
            resource if isinstance(resource, ResourceDefinition)
            else ResourceDefinition.from_dict(resource)
            for resource in resources
        ]
        super().__init__(_resources)

    def filter(self, content: str | None = None) -> ResourceDefinitions:
        """Filter ``ResourceDefinitions`` for content type.

        Parameters
        ----------
        content: str | None
            The content type to filter for. If ``None``, then don't filter. (default: None)

        Returns
        -------
        ResourceDefinitions
            A new ``ResourceDefinitions`` instance that contains only resources of the specified
            content type.
        """
        if content is None:
            return self

        resources = [resource for resource in self if resource.content == content]
        return ResourceDefinitions(resources)

    @staticmethod
    def from_dicts(dictionaries: Sequence[dict[str, Any]] | None) -> ResourceDefinitions:
        """Create a ``ResourceDefinitions`` instance from a list of dictionaries.

        Parameters
        ----------
        dictionaries : Sequence[dict[str, Any]] | None
            A list of dictionaries containing ``ResourceDefinition`` parameters.

        Returns
        -------
        ResourceDefinitions
            An initialized ``ResourceDefinitions`` instance.
        """
        if dictionaries is None:
            return ResourceDefinitions()

        resources = [ResourceDefinition.from_dict(dictionary) for dictionary in dictionaries]

        return ResourceDefinitions(resources)

    def to_dicts(self, *, exclude_none: bool = True) -> list[dict[str, Any]]:
        """Convert the ``ResourceDefinitions`` instance into a list of dictionaries.

        Parameters
        ----------
        exclude_none: bool
            Exclude attributes that are either ``None`` or that are objects that evaluate to
            ``False`` (e.g., ``[]``, ``{}``). Attributes of type ``bool``, ``int``, and ``float``
            are not excluded.

        Returns
        -------
        list[dict[str, Any]]
            ``ResourceDefinition`` as a list of dictionaries.
        """
        return [resource.to_dict(exclude_none=exclude_none) for resource in self]

    def has_content(self, content: str) -> bool:
        """Check if any ``ResourceDefinition`` has specific content.

        Parameters
        ----------
        content: str
            content type

        Returns
        -------
        bool
            ``True`` if contains ``ResourceDefinition`` of specific content type.
        """
        return any(resource.content == content for resource in self)

    def __getitem__(self, index: int) -> ResourceDefinition:
        """Get ``ResourceDefinition`` at index."""
        return super().__getitem__(index)
