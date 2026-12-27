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
"""DatasetDefinition module."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
from dataclasses import KW_ONLY
from pathlib import Path
from typing import Any
from warnings import warn

import yaml

from pymovements._utils.html import repr_html
from pymovements.dataset._utils.yaml import FastSafeLoader
from pymovements.dataset._utils.yaml import reverse_substitute_types
from pymovements.dataset._utils.yaml import substitute_types
from pymovements.dataset._utils.yaml import type_constructor
from pymovements.dataset.resources import ResourceDefinition
from pymovements.dataset.resources import ResourceDefinitions
from pymovements.dataset.websource import WebSource
from pymovements.gaze.experiment import Experiment


# SafeLoader keeps the tags for callers of yaml.safe_load, such as tests and
# _scripts/write_datasets_yaml.py. Without libyaml, FastSafeLoader is SafeLoader.
yaml.add_multi_constructor('!', type_constructor, Loader=yaml.SafeLoader)
yaml.add_multi_constructor('!', type_constructor, Loader=FastSafeLoader)


@repr_html(['name', 'long_name', 'description', 'citations', 'experiment', 'sources', 'resources'])
@dataclass
class DatasetDefinition:
    """Definition to initialize a :py:class:`~Dataset`.

    Attributes
    ----------
    name: str
        The name of the dataset. (default: '.')
    long_name: str | None
        The entire name of the dataset. (default: None)
    description: str | None
        A fulltext description of the dataset.
        (default: None)
    citations: list[str] | None
        BibTeX entries for citing the dataset. Each item is one complete BibTeX entry.
        (default: None)
    sources: dict[str, WebSource]
        A mapping of names to dataset sources. Entries can be referenced from
        :py:attr:`~pymovements.ResourceDefinition.source` by passing the name as a string.
        (default: {})
    resources: ResourceDefinitions
        A list of dataset resources. Each :py:class:`~pymovements.ResourceDefinition` specifies a
        ``content`` type and a ``source``, which is either the name of an entry in
        :py:attr:`~pymovements.DatasetDefinition.sources` or an inline
        :py:class:`~pymovements.WebSource`. See :py:class:`~pymovements.ResourceDefinition` for
        details on the available fields. (default: ResourceDefinitions())
    experiment: Experiment | None
        The experiment definition. (default: None)
    custom_read_kwargs: dict[str, dict[str, Any]] | None
        If specified, these keyword arguments will be passed to the file reading function. The
        behavior of this argument depends on the file extension of the dataset files.
        If the file extension is `.csv`, the keyword arguments will be passed
        to :py:func:`polars.read_csv`. If the file extension is `.asc`, the keyword arguments
        will be passed to :py:func:`pymovements.gaze.from_asc`.
        See Notes for more details on how to use this argument.
        (default: field(default_factory=dict))

        .. deprecated:: v0.25.0
           Please use :py:attr:`~pymovements.ResourceDefinition.load_kwargs` instead.
           This field will be removed in v0.30.0.
    column_map : dict[str, str] | None
        The keys are the columns to read, the values are the names to which they should be renamed.
        (default: None)

        .. deprecated:: v0.25.0
           Please use :py:attr:`~pymovements.ResourceDefinition.load_kwargs` instead.
           This field will be removed in v0.30.0.
    trial_columns: list[str] | None
        The name of the trial columns in the input data frame. If the list is empty or None,
        the input data frame is assumed to contain only one trial. If the list is not empty,
        the input data frame is assumed to contain multiple trials, and the transformation
        methods will be applied to each trial separately. (default: None)

        .. deprecated:: v0.25.0
           Please use :py:attr:`~pymovements.ResourceDefinition.load_kwargs` instead.
           This field will be removed in v0.30.0.
    time_column: str | None
        The name of the timestamp column in the input data frame. This column will be renamed to
        ``time``. (default: None)

        .. deprecated:: v0.25.0
           Please use :py:attr:`~pymovements.ResourceDefinition.load_kwargs` instead.
           This field will be removed in v0.30.0.
    time_unit: str | None
        The unit of the timestamps in the timestamp column in the input data frame. Supported
        units are 's' for seconds, 'ms' for milliseconds and 'step' for steps. If the unit is
        'step' the experiment definition must be specified. All timestamps will be converted to
        milliseconds. (default: 'ms')

        .. deprecated:: v0.25.0
           Please use :py:attr:`~pymovements.ResourceDefinition.load_kwargs` instead.
           This field will be removed in v0.30.0.
    pixel_columns: list[str] | None
        The name of the pixel position columns in the input data frame. These columns will be
        nested into the column ``pixel``. If the list is empty or None, the nested ``pixel``
        column will not be created. (default: None)

        .. deprecated:: v0.25.0
           Please use :py:attr:`~pymovements.ResourceDefinition.load_kwargs` instead.
           This field will be removed in v0.30.0.
    position_columns: list[str] | None
        The name of the dva position columns in the input data frame. These columns will be
        nested into the column ``position``. If the list is empty or None, the nested
        ``position`` column will not be created. (default: None)

        .. deprecated:: v0.25.0
           Please use :py:attr:`~pymovements.ResourceDefinition.load_kwargs` instead.
           This field will be removed in v0.30.0.
    velocity_columns: list[str] | None
        The name of the velocity columns in the input data frame. These columns will be nested
        into the column ``velocity``. If the list is empty or None, the nested ``velocity``
        column will not be created. (default: None)

        .. deprecated:: v0.25.0
           Please use :py:attr:`~pymovements.ResourceDefinition.load_kwargs` instead.
           This field will be removed in v0.30.0.
    acceleration_columns: list[str] | None
        The name of the acceleration columns in the input data frame. These columns will be
        nested into the column ``acceleration``. If the list is empty or None, the nested
        ``acceleration`` column will not be created. (default: None)

        .. deprecated:: v0.25.0
           Please use :py:attr:`~pymovements.ResourceDefinition.load_kwargs` instead.
           This field will be removed in v0.30.0.
    distance_column : str | None
        The name of the column containing eye-to-screen distance in millimeters for each sample
        in the input data frame. If specified, the column will be used for pixel to dva
        transformations. If not specified, the constant eye-to-screen distance will be taken from
        the experiment definition. This column will be renamed to ``distance``. (default: None)

        .. deprecated:: v0.25.0
           Please use :py:attr:`~pymovements.ResourceDefinition.load_kwargs` instead.
           This field will be removed in v0.30.0.

    Parameters
    ----------
    name: str
        The name of the dataset. (default: '.')
    long_name: str | None
        The entire name of the dataset. (default: None)
    description: str | None
        A fulltext description of the dataset.
        (default: None)
    citations: str | list[str] | None
        BibTeX entry or list of BibTeX entries for citing the dataset. A single string is
        normalized to a one-element list. Each item is one complete BibTeX entry. (default: None)
    sources: dict[str, WebSource | dict[str, Any]] | None
        A mapping of names to dataset sources. Entries can be referenced from
        :py:attr:`~pymovements.ResourceDefinition.source` by passing the name as a string.
        (default: None)
    resources: ResourceDefinitions | Sequence[dict[str, Any]] | None
        A list of dataset resources. Each list entry is a
        :py:class:`~pymovements.ResourceDefinition` or a dictionary of its fields, specifying a
        ``content`` type and a ``source`` that is either the name of an entry in ``sources`` or
        an inline web source mapping. See :py:class:`~pymovements.ResourceDefinition` for details
        on the available fields. (default: None)
    experiment: Experiment | None
        The experiment definition. (default: None)
    custom_read_kwargs: dict[str, dict[str, Any]] | None
        If specified, these keyword arguments will be passed to the file reading function. The
        behavior of this argument depends on the file extension of the dataset files.
        If the file extension is `.csv`, the keyword arguments will be passed
        to :py:func:`polars.read_csv`. If the file extension is `.asc`, the keyword arguments
        will be passed to :py:func:`pymovements.gaze.from_asc`.
        See Notes for more details on how to use this argument.
        (default: None)

        .. deprecated:: v0.25.0
           Please use :py:attr:`~pymovements.ResourceDefinition.load_kwargs` instead.
           This field will be removed in v0.30.0.
    column_map : dict[str, str] | None
        The keys are the columns to read, the values are the names to which they should be renamed.
        (default: None)
    trial_columns: list[str] | None
        The name of the trial columns in the input data frame. If the list is empty or None,
        the input data frame is assumed to contain only one trial. If the list is not empty,
        the input data frame is assumed to contain multiple trials, and the transformation
        methods will be applied to each trial separately. (default: None)
    time_column: str | None
        The name of the timestamp column in the input data frame. This column will be renamed to
        ``time``. (default: None)
    time_unit: str | None
        The unit of the timestamps in the timestamp column in the input data frame. Supported
        units are 's' for seconds, 'ms' for milliseconds and 'step' for steps. If the unit is
        'step,' the experiment definition must be specified. All timestamps will be converted to
        milliseconds. (default: 'ms')
    pixel_columns: list[str] | None
        The name of the pixel position columns in the input data frame. These columns will be
        nested into the column ``pixel``. If the list is empty or None, the nested ``pixel``
        column will not be created. (default: None)
    position_columns: list[str] | None
        The name of the dva position columns in the input data frame. These columns will be
        nested into the column ``position``. If the list is empty or None, the nested
        ``position`` column will not be created. (default: None)
    velocity_columns: list[str] | None
        The name of the velocity columns in the input data frame. These columns will be nested
        into the column ``velocity``. If the list is empty or None, the nested ``velocity``
        column will not be created. (default: None)
    acceleration_columns: list[str] | None
        The name of the acceleration columns in the input data frame. These columns will be
        nested into the column ``acceleration``. If the list is empty or None, the nested
        ``acceleration`` column will not be created. (default: None)
    distance_column : str | None
        The name of the column containing eye-to-screen distance in millimeters for each sample
        in the input data frame. If specified, the column will be used for pixel to dva
        transformations. If not specified, the constant eye-to-screen distance will be taken from
        the experiment definition. This column will be renamed to ``distance``. (default: None)

        .. deprecated:: v0.25.0
           Please use :py:attr:`~pymovements.ResourceDefinition.load_kwargs` instead.
           This field will be removed in v0.30.0.

    Raises
    ------
    ValueError
        If a named source has no ``url``, if two named sources share the same target
        ``filename`` but have different ``url`` values, if a resource references a source name
        that is missing from ``sources`` (dangling source reference), or if the resolved
        sources of the resources conflict (see
        :py:meth:`~pymovements.DatasetDefinition.resolved_sources`).
    TypeError
        If ``citations`` is neither ``None``, a string, nor a list of strings, if ``sources``
        contains a value that is neither a :py:class:`~pymovements.WebSource` nor a dictionary, or
        if ``resources`` is neither a :py:class:`~pymovements.ResourceDefinitions` instance nor a
        list of dictionaries.

    Notes
    -----
    .. deprecated:: v0.25.0
       The ``custom_read_kwargs`` attribute is deprecated.
       Please specify :py:attr:`~pymovements.ResourceDefinition.load_kwargs` instead.
       This field will be removed in v0.30.0.

    When working with the ``custom_read_kwargs`` attribute, there are specific use cases and
    considerations to keep in mind, especially for reading csv files:

    1. Custom separator:
       To read a csv file with a custom separator, you can pass the `separator` keyword argument to
       ``custom_read_kwargs``. For example pass ``custom_read_kwargs={'separator': ';'}`` to
       read a semicolon-separated csv file.

    2. Reading subset of columns:
       To read only specific columns, specify them in ``custom_read_kwargs``. For example:
       ``custom_read_kwargs={'columns': ['col1', 'col2']}``

    3. Specifying column datatypes:
       :py:func:`polars.read_csv` infers data types from a fixed number of rows,
       which might not be accurate for the entire dataset.
       To ensure correct data types, you can pass a dictionary to the
       ``schema_overrides`` keyword argument in ``custom_read_kwargs``.
       Use data types from the :py:mod:`polars` library.
       For instance:
       ``custom_read_kwargs={'schema_overrides': {'col1': polars.Int64, 'col2': polars.Float64}}``
    """

    # pylint: disable=too-many-instance-attributes
    name: str = '.'

    _: KW_ONLY  # all fields below can only be passed as a positional argument.

    long_name: str | None = None

    description: str | None = None

    citations: list[str] | None = None

    sources: dict[str, WebSource] = field(default_factory=dict)

    resources: ResourceDefinitions = field(default_factory=ResourceDefinitions)

    experiment: Experiment | None = field(default_factory=Experiment)

    custom_read_kwargs: dict[str, dict[str, Any]] | None = None

    column_map: dict[str, str] | None = None

    trial_columns: list[str] | None = None
    time_column: str | None = None
    time_unit: str | None = None
    pixel_columns: list[str] | None = None
    position_columns: list[str] | None = None
    velocity_columns: list[str] | None = None
    acceleration_columns: list[str] | None = None
    distance_column: str | None = None

    def __init__(
            self,
            name: str = '.',
            *,
            long_name: str | None = None,
            description: str | None = None,
            citations: str | list[str] | None = None,
            sources: dict[str, WebSource | dict[str, Any]] | None = None,
            resources: ResourceDefinitions | Sequence[dict[str, Any]] | None = None,
            experiment: Experiment | None = None,
            custom_read_kwargs: dict[str, dict[str, Any]] | None = None,
            column_map: dict[str, str] | None = None,
            trial_columns: list[str] | None = None,
            time_column: str | None = None,
            time_unit: str | None = None,
            pixel_columns: list[str] | None = None,
            position_columns: list[str] | None = None,
            velocity_columns: list[str] | None = None,
            acceleration_columns: list[str] | None = None,
            distance_column: str | None = None,
    ) -> None:
        self.name = name
        self.long_name = long_name
        self.description = description
        self.citations = self._initialize_citations(citations=citations)

        self.experiment = experiment

        self.sources = self._initialize_sources(sources=sources)
        self.resources = self._initialize_resources(resources=resources)

        self._validate_sources(self.sources)
        self._validate_resource_sources(self.resources, self.sources)
        self._validate_resolved_sources()

        if trial_columns is not None:
            warn(
                DeprecationWarning(
                    'DatasetDefinition.trial_columns is deprecated since version v0.25.0. '
                    'Please specify ResourceDefinition.load_kwargs instead. '
                    'This field will be removed in v0.30.0.',
                ),
            )
            self.trial_columns = trial_columns

        if time_column is not None:
            warn(
                DeprecationWarning(
                    'DatasetDefinition.time_column is deprecated since version v0.25.0. '
                    'Please specify ResourceDefinition.load_kwargs instead. '
                    'This field will be removed in v0.30.0.',
                ),
            )
            self.time_column = time_column

        if time_unit is not None:
            warn(
                DeprecationWarning(
                    'DatasetDefinition.time_unit is deprecated since version v0.25.0. '
                    'Please specify ResourceDefinition.load_kwargs instead. '
                    'This field will be removed in v0.30.0.',
                ),
            )
            self.time_unit = time_unit

        if pixel_columns is not None:
            warn(
                DeprecationWarning(
                    'DatasetDefinition.pixel_columns is deprecated since version v0.25.0. '
                    'Please specify ResourceDefinition.load_kwargs instead. '
                    'This field will be removed in v0.30.0.',
                ),
            )
            self.pixel_columns = pixel_columns

        if position_columns is not None:
            warn(
                DeprecationWarning(
                    'DatasetDefinition.position_columns is deprecated since version v0.25.0. '
                    'Please specify ResourceDefinition.load_kwargs instead. '
                    'This field will be removed in v0.30.0.',
                ),
            )
            self.position_columns = position_columns

        if velocity_columns is not None:
            warn(
                DeprecationWarning(
                    'DatasetDefinition.velocity_columns is deprecated since version v0.25.0. '
                    'Please specify ResourceDefinition.load_kwargs instead. '
                    'This field will be removed in v0.30.0.',
                ),
            )
            self.velocity_columns = velocity_columns

        if acceleration_columns is not None:
            warn(
                DeprecationWarning(
                    'DatasetDefinition.acceleration_columns is deprecated since version v0.25.0. '
                    'Please specify ResourceDefinition.load_kwargs instead. '
                    'This field will be removed in v0.30.0.',
                ),
            )
            self.acceleration_columns = acceleration_columns

        if distance_column is not None:
            warn(
                DeprecationWarning(
                    'DatasetDefinition.distance_column is deprecated since version v0.25.0. '
                    'Please specify ResourceDefinition.load_kwargs instead. '
                    'This field will be removed in v0.30.0.',
                ),
            )
            self.distance_column = distance_column

        if column_map is not None:
            warn(
                DeprecationWarning(
                    'DatasetDefinition.column_map is deprecated since version v0.25.0. '
                    'Please specify ResourceDefinition.load_kwargs instead. '
                    'This field will be removed in v0.30.0.',
                ),
            )
            self.column_map = column_map

        if custom_read_kwargs is not None:
            warn(
                DeprecationWarning(
                    'DatasetDefinition.custom_read_kwargs is deprecated since version v0.25.0. '
                    'Please specify ResourceDefinition.load_kwargs instead. '
                    'This field will be removed in v0.30.0.',
                ),
            )
            self.custom_read_kwargs = custom_read_kwargs

    @staticmethod
    def _validate_sources(
            sources: dict[str, WebSource],
    ) -> None:
        """Validate that named sources do not conflict.

        Fully identical sources declared under different names are legal, matching the silent
        deduplication of identical inline sources. A named source does not need to be
        referenced by a resource, so it can be pre-declared for later selection.

        Parameters
        ----------
        sources: dict[str, WebSource]
            Mapping of source names to sources to validate.

        Raises
        ------
        ValueError
            If a named source has no ``url``, or if two named sources share the same
            ``filename`` but have different ``url`` values.
        """
        filename_urls: dict[str, str] = {}
        for name, source in sources.items():
            if source.url is None:
                raise ValueError(
                    f"Source '{name}' has no url. A named source must define a url.",
                )
            if source.filename is None:
                continue
            existing_url = filename_urls.get(source.filename)
            if existing_url is not None and existing_url != source.url:
                raise ValueError(
                    f"Conflicting sources for filename '{source.filename}': the same "
                    f"filename is claimed by different urls "
                    f"('{existing_url}' != '{source.url}').",
                )
            filename_urls[source.filename] = source.url

    @staticmethod
    def _validate_resource_sources(
            resources: ResourceDefinitions,
            sources: dict[str, WebSource],
    ) -> None:
        """Validate resource source references.

        Parameters
        ----------
        resources: ResourceDefinitions
            Resource definitions to validate source references against.
        sources: dict[str, WebSource]
            Mapping of source names to sources to validate against.
        """
        for resource in resources:
            # A string source is a reference to a named entry in ``sources``.
            if isinstance(resource.source, str):
                if resource.source not in sources:
                    raise ValueError(
                        f"Dangling source reference: '{resource.source}' "
                        f"in resource '{resource.content}'",
                    )

    @staticmethod
    def _initialize_citations(
            citations: str | list[str] | None,
    ) -> list[str] | None:
        """Initialize citations list, wrapping a single entry string if necessary."""
        if citations is None:
            return None

        if isinstance(citations, str):
            return [citations]

        if isinstance(citations, list):
            if not all(isinstance(entry, str) for entry in citations):
                raise TypeError('citations list entries must be of type str.')
            return list(citations)

        raise TypeError(
            f'citations is of type {type(citations).__name__} but must be of type'
            ' str, list of str, or None.',
        )

    @staticmethod
    def _initialize_sources(
            sources: dict[str, WebSource | dict[str, Any]] | None,
    ) -> dict[str, WebSource]:
        """Initialize sources mapping, converting dict values to ``WebSource`` if necessary."""
        if sources is None:
            return {}

        initialized_sources: dict[str, WebSource] = {}
        for name, source in sources.items():
            if isinstance(source, WebSource):
                initialized_sources[name] = source
            elif isinstance(source, dict):
                initialized_sources[name] = WebSource.from_dict(source)
            else:
                raise TypeError(
                    f"source '{name}' must be WebSource or dict, "
                    f'but is {type(source).__name__}',
                )
        return initialized_sources

    @staticmethod
    def _initialize_resources(
            resources: ResourceDefinitions | Sequence[dict[str, Any]] | None,
    ) -> ResourceDefinitions:
        """Initialize ``ResourceDefinitions`` instance if necessary."""
        if isinstance(resources, ResourceDefinitions):
            return resources

        if resources is None:
            return ResourceDefinitions()

        if isinstance(resources, Sequence):
            return ResourceDefinitions(resources)

        raise TypeError(
            f'resources is of type {type(resources).__name__} but must be of type'
            ' ResourceDefinitions or a list of dicts.',
        )

    def resolve_source(self, resource: ResourceDefinition) -> WebSource | None:
        """Resolve a resource's source reference to a ``WebSource``.

        A resource ``source`` may be a ``WebSource`` (inline) or a string that references a key
        of :py:attr:`~pymovements.DatasetDefinition.sources`.

        Parameters
        ----------
        resource: ResourceDefinition
            The resource whose source should be resolved.

        Returns
        -------
        WebSource | None
            The resolved source, or ``None`` if the resource has no source.

        Raises
        ------
        ValueError
            If the resource references a source name that is missing from
            :py:attr:`~pymovements.DatasetDefinition.sources`.
        """
        source = resource.source
        if isinstance(source, str):
            # Guard against dangling references introduced by post-init mutation.
            if source not in self.sources:
                raise ValueError(
                    f"Dangling source reference: '{source}' in resource '{resource.content}'",
                )
            return self.sources[source]
        return source

    def _validate_resolved_sources(self) -> None:
        """Validate that the resolved sources of all resources do not conflict.

        Raises
        ------
        ValueError
            If two sources share the same ``url`` and ``filename`` but disagree on any other
            field, if two sources share the same ``filename`` but have different ``url``
            values, or if a resource references a source name that is missing from
            :py:attr:`~pymovements.DatasetDefinition.sources`.
        """
        seen: dict[tuple[str | None, str | None], WebSource] = {}
        filename_urls: dict[str, str | None] = {}
        for resource in self.resources:
            source = self.resolve_source(resource)
            if source is None:
                continue
            key = (source.url, source.filename)
            existing = seen.get(key)
            if existing is not None:
                if existing == source:
                    continue
                if existing.md5 != source.md5:
                    raise ValueError(
                        f"Conflicting sources for url '{source.url}' and filename "
                        f"'{source.filename}': md5 differs between resources "
                        f"('{existing.md5}' != '{source.md5}').",
                    )
                if existing.mirrors != source.mirrors:
                    raise ValueError(
                        f"Conflicting sources for url '{source.url}' and filename "
                        f"'{source.filename}': mirrors differ between resources "
                        f"({existing.mirrors} != {source.mirrors}).",
                    )
                raise ValueError(
                    f"Conflicting sources for url '{source.url}' and filename "
                    f"'{source.filename}': sources differ between resources "
                    f'({existing} != {source}).',
                )
            # A repeated filename with a different url would silently overwrite the first
            # download.
            if source.filename is not None:
                if source.filename in filename_urls:
                    raise ValueError(
                        f"Conflicting sources for filename '{source.filename}': the same "
                        f"filename is claimed by different urls "
                        f"('{filename_urls[source.filename]}' != '{source.url}').",
                    )
                filename_urls[source.filename] = source.url
            seen[key] = source

    def resolved_sources(self) -> list[WebSource]:
        """Return the unique resolved sources referenced by the resources.

        A single source may be shared by multiple resources, so sources are deduplicated by
        ``(url, filename)`` to download each file only once.

        Returns
        -------
        list[WebSource]
            The unique resolved sources of all resources with a source.

        Raises
        ------
        ValueError
            If two sources share the same ``url`` and ``filename`` but disagree on any other
            field, if two sources share the same ``filename`` but have different ``url``
            values, or if a resource references a source name that is missing from
            :py:attr:`~pymovements.DatasetDefinition.sources`.
        """
        self._validate_resolved_sources()

        sources: list[WebSource] = []
        seen: set[tuple[str | None, str | None]] = set()
        for resource in self.resources:
            source = self.resolve_source(resource)
            if source is None:
                continue
            key = (source.url, source.filename)
            if key in seen:
                continue
            seen.add(key)
            sources.append(source)
        return sources

    @staticmethod
    def from_yaml(path: str | Path) -> DatasetDefinition:
        """Load a dataset definition from a YAML file.

        Parameters
        ----------
        path: str | Path
            Path to the YAML definition file

        Returns
        -------
        DatasetDefinition
            Initialized dataset definition
        """
        with open(path, encoding='utf-8') as f:
            data = yaml.load(f, Loader=FastSafeLoader)

        # Convert experiment dict to Experiment object if present
        if 'experiment' in data:
            data['experiment'] = Experiment.from_dict(data['experiment'])

        data = reverse_substitute_types(data)

        # Initialize DatasetDefinition with YAML data
        return DatasetDefinition(**data)

    def to_dict(
        self,
        *,
        exclude_private: bool = True,
        exclude_none: bool = True,
    ) -> dict[str, Any]:
        """Return dictionary representation.

        Parameters
        ----------
        exclude_private: bool
            Exclude attributes that start with ``_``.
        exclude_none: bool
            Exclude attributes that are either ``None`` or that are objects that evaluate to
            ``False`` (e.g., ``[]``, ``{}``, ``EyeTracker()``). Attributes of type ``bool``,
            ``int``, and ``float`` are not excluded.

        Returns
        -------
        dict[str, Any]
            Dictionary representation of dataset definition.
        """
        data = asdict(self)

        # Delete private fields from dictionary.
        if exclude_private:
            # we need a separate list of keys here or else we get a
            # RuntimeError: dictionary changed size during iteration
            for key in list(data.keys()):
                if key.startswith('_'):
                    del data[key]

        # Delete fields that evaluate to False (False, None, [], {})
        if exclude_none:
            for key, value in list(data.items()):
                if not isinstance(value, (bool, int, float)) and not value:
                    del data[key]

        # Convert those object fields to dictionaries.
        if 'sources' in data and data['sources'] is not None:
            data['sources'] = {
                name: source.to_dict(exclude_none=exclude_none)
                for name, source in self.sources.items()
            }

        if 'experiment' in data and data['experiment'] is not None:
            data['experiment'] = data['experiment'].to_dict(exclude_none=exclude_none)
        if 'resources' in data and data['resources'] is not None:
            data['resources'] = self.resources.to_dicts(exclude_none=exclude_none)

        return data

    def to_yaml(
        self,
        path: str | Path,
        *,
        exclude_private: bool = True,
        exclude_none: bool = True,
    ) -> None:
        """Save a dataset definition to a YAML file.

        Parameters
        ----------
        path: str | Path
            Path where to save the YAML file to.
        exclude_private: bool
            Exclude attributes that start with ``_``.
        exclude_none: bool
            Exclude attributes that are either ``None`` or that are objects that evaluate to
            ``False`` (e.g., ``[]``, ``{}``, ``EyeTracker()``). Attributes of type ``bool``,
            ``int``, and ``float`` are not excluded.
        """
        data = self.to_dict(exclude_private=exclude_private, exclude_none=exclude_none)

        data = substitute_types(data)

        with open(path, 'w', encoding='utf-8') as f:
            yaml.dump(data, f, sort_keys=False)
