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
"""Provides the Dataset class."""
# pylint: disable=too-many-lines
from __future__ import annotations

import logging
import warnings
from collections.abc import Callable
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any
from typing import Literal
from warnings import warn

import numpy as np
import polars as pl
from tqdm.auto import tqdm

from pymovements._utils.html import repr_html
from pymovements._utils.sources import merge_sources
from pymovements._utils.sources import relativize_sources
from pymovements._version import __version__
from pymovements.dataset import dataset_download
from pymovements.dataset import dataset_files
from pymovements.dataset.dataset_definition import DatasetDefinition
from pymovements.dataset.dataset_files import DatasetFile
from pymovements.dataset.dataset_library import DatasetLibrary
from pymovements.dataset.dataset_paths import DatasetPaths
from pymovements.dataset.participants import Participants
from pymovements.events import Events
from pymovements.events import events2segmentation
from pymovements.events.precomputed import PrecomputedEventDataFrame
from pymovements.gaze import Gaze
from pymovements.gaze.quality import compute_measures
from pymovements.gaze.quality import DataQualityReport
from pymovements.gaze.quality import ValidationError
from pymovements.gaze.validation import _ALL_CHECKS
from pymovements.measure.reading import compute_reading_measures
from pymovements.measure.reading import ReadingMeasures
from pymovements.stimulus import text
from pymovements.stimulus.image import ImageStimulus
from pymovements.stimulus.text import TextStimulus
from pymovements.warnings import ExperimentalWarning


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@repr_html()
class Dataset:
    """Dataset base class.

    Initialize the dataset object.

    Attributes
    ----------
    participants: Participants
        Participant data.
    fileinfo: dict[str, pl.DataFrame]
        Parsed file information, keyed by content type (e.g. ``'gaze'``).
    gaze: list[Gaze]
        Gaze objects containing loaded samples.
    events: tuple[Events, ...]
        Event dataframes for all gaze objects.
    path: Path
        Path to the dataset directory.

    Parameters
    ----------
    definition: str | Path | DatasetDefinition | type[DatasetDefinition]
        Dataset definition to initialize dataset with.
    path : str | Path | DatasetPaths
        Path to the dataset directory. You can set up a custom directory structure by passing a
        :py:class:`~pymovements.DatasetPaths` instance.
    """

    participants: Participants
    fileinfo: dict[str, pl.DataFrame]
    gaze: list[Gaze]

    def __init__(
            self,
            definition: str | Path | DatasetDefinition | type[DatasetDefinition],
            path: str | Path | DatasetPaths,
    ):
        self.fileinfo = {}
        self._files: list[DatasetFile] = []
        self.participants = Participants()
        self.gaze: list[Gaze] = []
        self.precomputed_events: list[PrecomputedEventDataFrame] = []
        self.precomputed_reading_measures: list[ReadingMeasures] = []
        self.stimuli: list[ImageStimulus | TextStimulus] = []

        # Handle different definition input types
        if isinstance(definition, (str, Path)):
            # Check if it's a path to a YAML file
            if isinstance(definition, Path) or str(definition).endswith('.yaml'):
                self.definition = DatasetDefinition.from_yaml(definition)
            else:
                # Try to load from registered datasets
                self.definition = DatasetLibrary.get(definition)

        elif isinstance(definition, type):
            self.definition = definition()
        else:
            self.definition = deepcopy(definition)

        # Handle path setup
        if isinstance(path, (str, Path)):
            self.paths = DatasetPaths(root=path, dataset='.')
        else:
            self.paths = deepcopy(path)

        # Fill dataset directory name with dataset definition name if specified
        self.paths.fill_name(self.definition.name)

    def load(
            self,
            *,
            participants: bool | None = None,
            events: bool | None = None,
            preprocessed: bool = False,
            stimuli: bool | None = None,
            subset: dict[str, float | int | str | list[float | int | str]] | None = None,
            events_dirname: str | None = None,
            preprocessed_dirname: str | None = None,
            extension: str = 'feather',
            offsets_inclusive: bool | None = None,
            durations_from_offsets: bool = False,
            validate: bool = True,
    ) -> Dataset:
        """Parse file information and load all gaze files.

        The parsed file information is assigned to the :py:attr:`~pymovements.Dataset.fileinfo`
        attribute. All gaze files will be loaded as dataframes and assigned to the
        :py:attr:`~pymovements.Dataset.gaze` attribute.

        Every loaded object records the file it was read from in the ``Sources`` entry of its
        ``metadata``, as a POSIX path relative to the dataset root. Reloading files saved by
        this dataset records the reloaded files, not the sources of the original data.

        Parameters
        ----------
        participants: bool | None
            If ``True``, load participants data. If ``None``, load participants data only if
            available.
            (default: None)
        events: bool | None
            If ``True``, load previously saved event data through
            :py:meth:`~pymovements.Dataset.load_event_files`. (default: None)
        preprocessed: bool
            If ``True``, load previously saved preprocessed data, otherwise load raw data.
            (default: False)
        stimuli: bool | None
            If ``True``, load stimulus data. If ``None``, load stimulus data only if available.
            (default: None)
        subset:  dict[str, float | int | str | list[float | int | str]] | None
            If specified, load only a subset of the dataset. All keys in the dictionary must be
            present in the fileinfo dataframe inferred by `scan()`. Values can be either
            float, int , str or a list of these. (default: None)
        events_dirname: str | None
            One-time usage of an alternative directory name to load data relative to
            :py:attr:`~pymovements.Dataset.path`. (default: None)
        preprocessed_dirname: str | None
            One-time usage of an alternative directory name to load data relative to
            :py:attr:`~pymovements.Dataset.path`. (default: None)
        extension: str
            Specifies the file format for loading data. Valid options are: `csv`, `feather`,
            `tsv`, `txt`, `asc`.
            (default: 'feather')
        offsets_inclusive: bool | None
            Convention of the ``offset`` column of the saved files, forwarded to
            :py:class:`~pymovements.Events` per file: ``True`` if the offset is the last sample
            of the event, ``False`` if it is the first sample after it. ``None`` leaves the
            convention to the ``offset`` entry of the metadata. A saved ``offset`` column without
            an entry raises. (default: None)
        durations_from_offsets: bool
            If ``True``, replace the saved durations by the ones derived from the offsets under
            the declared convention, forwarded to :py:class:`~pymovements.Events` per file.
            Migrates files saved before v0.29.0 together with ``offsets_inclusive=True``.
            (default: False)
        validate: bool
            If ``True``, check the saved durations against the declared offsets, forwarded to
            :py:class:`~pymovements.Events` per file. (default: True)

        Returns
        -------
        Dataset
            Returns self, useful for method cascading.
        """
        self.scan()
        self.fileinfo, self._files = dataset_files.take_subset(
            fileinfo=self.fileinfo,
            files=self._files,
            subset=subset,
        )

        # Load participants data if desired and if present.
        if participants is not False:
            participant_files = any(
                file.definition is not None and file.definition.content == 'participants'
                for file in self._files
            )
            if participant_files:
                self.load_participants()

        if self.definition.resources.has_content('gaze'):
            self.load_gaze_files(
                preprocessed=preprocessed,
                preprocessed_dirname=preprocessed_dirname,
                extension=extension,
            )

        # Event files precomputed by authors of the dataset
        if self.definition.resources.has_content('precomputed_events'):
            self.load_precomputed_events()

        # Reading measures files precomputed by authors of the dataset
        if self.definition.resources.has_content('precomputed_reading_measures'):
            self.load_precomputed_reading_measures()

        # Events detected previously by pymovements
        if events:
            self.load_event_files(
                events_dirname=events_dirname,
                extension=extension,
                offsets_inclusive=offsets_inclusive,
                durations_from_offsets=durations_from_offsets,
                validate=validate,
            )

        # Load stimulus files if desired and if present
        if stimuli is not False:
            has_stimuli = any(
                'stimulus' in file.content.lower() for file in self.definition.resources
            )
            if stimuli is True or has_stimuli:
                self.load_stimuli()

        return self

    @property
    def events(self) -> tuple[Events, ...]:
        """Return ``Events`` for all ``Gaze`` objects in the ``Dataset``.

        Each element in the returned tuple references :py:attr:`~pymovements.Gaze.events` of the
        corresponding :py:class:`~pymovements.Gaze` in :py:attr:`~pymovements.Dataset.gaze`.

        Returns
        -------
        tuple[Events, ...]
            Tuple mapping ``Dataset.events[i]`` to ``Dataset.gaze[i].events``.

        Notes
        -----
        Changes to ``Dataset.events[i]`` are also reflected in ``Dataset.gaze[i].events`` and vice
        versa as they both reference the same :py:class:`~pymovements.Events` object.
        """
        return tuple(gaze.events for gaze in self.gaze)

    @events.setter
    def events(self, data: Sequence[Events]) -> None:
        """Assign ``Events`` to each ``Gaze`` object in the ``Dataset``.

        Each :py:class:`~pymovements.Gaze` in :py:attr:`~pymovements.Dataset.gaze` is updated with
        the corresponding :py:class:`~pymovements.Events` of the input.

        Parameters
        ----------
        data: Sequence[Events]
            Must have the same length as :py:attr:`~pymovements.Dataset.gaze`.

        Raises
        ------
        ValueError
            If the lengths of ``data`` and :py:attr:`~pymovements.Dataset.gaze` do not match.

        Notes
        -----
        Assigning to a single element of :py:attr:`~pymovements.Dataset.events` raises a
        ``TypeError`` as :py:attr:`~pymovements.Dataset.events` returns an immutable tuple.

        To assign to a single element, assign directly via ``Dataset.gaze[i].events = new_events``
        instead.
        """
        if len(data) != len(self.gaze):
            raise ValueError(
                f'Number of events ({len(data)}) does not match '
                f'number of gazes ({len(self.gaze)}).',
            )
        for gaze, ev in zip(self.gaze, data):
            gaze.events = ev

    def scan(
            self,
            *,
            participant_key: str = 'participant_id',
    ) -> Dataset:
        """Infer information from filepaths and filenames.

        Sets :py:attr:`~pymovements.Dataset.fileinfo` and
        :py:attr:`~pymovements.Dataset.participants`.

        Parameters
        ----------
        participant_key: str
            The participant key used for identifying a participant. See
            :py:meth:`~pymovements.Dataset.scan_participants` for more details.
            (default: `'participant_id'`)

        Returns
        -------
        Dataset
            Returns self, useful for method cascading.

        Raises
        ------
        AttributeError
            If no regular expression for parsing filenames is defined.
        RuntimeError
            If an error occurred during matching filenames or no files have been found.
        """
        self.fileinfo, self._files = dataset_files.scan_dataset(
            definition=self.definition, paths=self.paths,
        )
        self.scan_participants(participant_key=participant_key)
        return self

    def scan_participants(
            self,
            *,
            participant_key: str = 'participant_id',
    ) -> None:
        """Scan files for participant metadata.

        Currently only scans file metadata for participant id.

        Parameters
        ----------
        participant_key: str
            The participant key used for identifying a participant. This corresponds to the group
            name specified in :py:attr:`~pymovements.ResourceDefinition.filename_pattern`. Usually
            this is `'participant_id'` or `'subject_id'`. Values will be used to fill the
            `participant_id` column of :py:attr:`~pymovements.Dataset.participants`.
            (default: `'participant_id'`)
        """
        participant_ids = set()
        for file in self._files:
            if participant_key in file.metadata:
                participant_ids.add(file.metadata[participant_key])

        participant_data = pl.from_dict(
            {'participant_id': list(participant_ids)},
        ).sort('participant_id')

        if len(participant_data):
            self.participants.update(participant_data)

    def load_participants(
            self,
            *,
            replace: bool = False,
    ) -> None:
        """Load participants file from resources.

        Parameters
        ----------
        replace: bool
            If `True` this will replace :py:attr:`~pymovements.Dataset.participants` with the loaded
            data. If `False` this will update the existing data in
            :py:attr:`~pymovements.Dataset.participants` with the loaded data.
        """
        participants_files = [
            file
            for file in self._files
            if file.definition and file.definition.content == 'participants'
        ]

        if len(participants_files) > 1:
            raise AttributeError('there may be only a single participants resource per dataset')
        if not participants_files:
            raise AttributeError('no participant file defined in dataset resources')
        participants_file = participants_files[0]
        participants_definition = participants_file.definition

        loaded_participants = Participants.load(
            path=participants_file.path,
            **participants_definition.load_kwargs,
        )

        if replace:
            self.participants = loaded_participants
        else:
            self.participants.update(
                data=loaded_participants.data,
                metadata=loaded_participants.metadata,
            )

    def load_gaze_files(
            self,
            preprocessed: bool = False,
            preprocessed_dirname: str | None = None,
            extension: str = 'feather',
    ) -> Dataset:
        """Load all available gaze data files.

        Parameters
        ----------
        preprocessed: bool
            If ``True``, saved preprocessed data will be loaded, otherwise raw data will be loaded.
            (default: False)
        preprocessed_dirname: str | None
            One-time usage of an alternative directory name to save data relative to
            :py:attr:`~pymovements.Dataset.path`. (default: None)
        extension: str
            Specifies the file format for loading data. Valid options are: `csv`, `feather`,
            `tsv`, `txt`, `asc`.
            (default: 'feather')

        Returns
        -------
        Dataset
            Returns self, useful for method cascading.

        Raises
        ------
        AttributeError
            If `fileinfo` is None or the `fileinfo` dataframe is empty.
        RuntimeError
            If file type of gaze file is not supported.
        """
        self._check_fileinfo()
        self.gaze = dataset_files.load_gaze_files(
            definition=self.definition,
            files=[file for file in self._files if file.definition.content == 'gaze'],
            paths=self.paths,
            preprocessed=preprocessed,
            preprocessed_dirname=preprocessed_dirname,
            extension=extension,
        )

        return self

    def load_precomputed_events(self) -> None:
        """Load precomputed events.

        This method checks that the file information for precomputed events is available,
        then loads each event file listed in `self.fileinfo['precomputed_events']` using
        the dataset definition and path settings. The resulting list of
        `PrecomputedEventDataFrame` objects is assigned to `self.precomputed_events`.

        Supported file extensions:
        - CSV-like: .csv, .tsv, .txt
        - JSON like: .jsonl, .ndjson
        - RDA like: .rda

        Raises
        ------
        ValueError
            If the file info is missing or improperly formatted.
        """
        self._check_fileinfo()
        precomputed_event_files = [
            file for file in self._files
            if file.definition.content == 'precomputed_events'
        ]
        self.precomputed_events = dataset_files.load_precomputed_event_files(
            definition=self.definition,
            files=precomputed_event_files,
            paths=self.paths,
        )

    def load_precomputed_reading_measures(self) -> None:
        """Load precomputed reading measures.

        This method checks that the file information for precomputed reading measures is
        available, then loads each event file listed in
        `self.fileinfo['precomputed_reading_measures']` using the dataset definition and
        path settings. The resulting list of `ReadingMeasures` objects is assigned to
        `self.reading_measures`.

        Supported file extensions:
        - CSV-like: .csv, .tsv, .txt
        - Excel-like: .xlsx
        - RDA like: .rda

        Raises
        ------
        ValueError
            If the file info is missing or improperly formatted.
        """
        self._check_fileinfo()
        reading_measure_files = [
            file for file in self._files
            if file.definition.content == 'precomputed_reading_measures'
        ]
        self.precomputed_reading_measures = dataset_files.load_precomputed_reading_measures(
            definition=self.definition,
            files=reading_measure_files,
            paths=self.paths,
        )

    def split_gaze_data(
            self,
            by: Sequence[str],
    ) -> None:
        """Split gaze data into separated Gaze objects.

        Parameters
        ----------
        by: Sequence[str]
            Column(s) to split dataframe by.
        """
        fileinfo_dicts = self.fileinfo['gaze'].to_dicts()

        all_gaze_frames = []
        all_fileinfo_rows = []

        for frame, fileinfo_row in zip(self.gaze, fileinfo_dicts):
            split_frames = frame.split(by=by, as_dict=False)
            all_gaze_frames.extend(split_frames)
            all_fileinfo_rows.extend([fileinfo_row] * len(split_frames))

        self.gaze = all_gaze_frames
        self.fileinfo['gaze'] = pl.concat([pl.from_dict(row) for row in all_fileinfo_rows])

    def split_precomputed_events(
            self,
            by: list[str] | str,
    ) -> None:
        """Split precomputed event data into separated ``PrecomputedEventDataFrame``.

        Parameters
        ----------
        by: list[str] | str
            Column's to split dataframe by.
        """
        if isinstance(by, str):
            by = [by]
        self.precomputed_events = [
            PrecomputedEventDataFrame(new_frame, metadata=deepcopy(_frame.metadata))
            for _frame in self.precomputed_events
            for new_frame in _frame.frame.partition_by(by=by)
        ]

    def load_event_files(
            self,
            events_dirname: str | None = None,
            extension: str = 'feather',
            *,
            offsets_inclusive: bool | None = None,
            durations_from_offsets: bool = False,
            validate: bool = True,
    ) -> Dataset:
        """Load all available event files.

        Each file is loaded as one :py:class:`~pymovements.Events`. The sampling rate of the
        definition's experiment is written to its ``metadata`` as the sampling-rate entry. A
        definition without an experiment, or an experiment without a sampling rate, writes no
        entry.

        Parameters
        ----------
        events_dirname: str | None
            One-time usage of an alternative directory name to save data relative to
            :py:attr:`~pymovements.Dataset.path`. (default: None)
        extension: str
            Specifies the file format for loading data. Valid options are: `csv`, `feather`.
            (default: 'feather')
        offsets_inclusive: bool | None
            Convention of the ``offset`` column of the saved files, forwarded to
            :py:class:`~pymovements.Events` per file: ``True`` if the offset is the last sample
            of the event, ``False`` if it is the first sample after it. ``None`` leaves the
            convention to the ``offset`` entry of the metadata. A saved ``offset`` column without
            an entry raises. (default: None)
        durations_from_offsets: bool
            If ``True``, replace the saved durations by the ones derived from the offsets under
            the declared convention, forwarded to :py:class:`~pymovements.Events` per file.
            Migrates files saved before v0.29.0 together with ``offsets_inclusive=True``.
            (default: False)
        validate: bool
            If ``True``, check the saved durations against the declared offsets, forwarded to
            :py:class:`~pymovements.Events` per file. (default: True)

        Returns
        -------
        Dataset
            List of event dataframes.

        Raises
        ------
        AttributeError
            If `fileinfo` is None or the `fileinfo` dataframe is empty.
        ValueError
            If extension is not in list of valid extensions, if durations are derived from
            inclusive offsets and the definition's experiment has no sampling rate, or if every
            row of a file contradicts the declared offset convention.
        """
        self._check_fileinfo()
        events = dataset_files.load_event_files(
            definition=self.definition,
            files=[file for file in self._files if file.definition.content == 'gaze'],
            paths=self.paths,
            events_dirname=events_dirname,
            extension=extension,
            offsets_inclusive=offsets_inclusive,
            durations_from_offsets=durations_from_offsets,
            validate=validate,
        )
        self.events = events
        return self

    def load_stimuli(self) -> None:
        """Load text stimuli.

        This method checks that the file information for stimuli is available,
        then loads each text stimulus file listed in ``Dataset.fileinfo['stimuli']`` using
        the dataset definition and path settings. The resulting list of
        stimulus objects is assigned to ``Dataset.stimuli``.

        Supported file extensions:

        - CSV-like: .csv, .tsv, .txt, .ias

        Raises
        ------
        ValueError
            If the file info is missing or improperly formatted.
        """
        warn(
            'Stimulus support is experimental. '
            'Names and behavior may change without being considered a breaking change. '
            'Please set the used pymovements version explicitly to prevent unexptected changes. '
            f'The used pymovements version is v{__version__}.',
            ExperimentalWarning,
        )

        self._check_fileinfo()
        self.stimuli = dataset_files.load_stimuli_files(
            files=[file for file in self._files if 'stimulus' in file.definition.content.lower()],
            paths=self.paths,
        )

    def apply(
            self,
            function: str,
            *,
            verbose: bool = True,
            **kwargs: Any,
    ) -> Dataset:
        """Apply preprocessing method to all Gazes in Dataset.

        Parameters
        ----------
        function: str
            Name of the preprocessing function to apply.
        verbose : bool
            If True, show a progress bar of computation. (default: True)
        **kwargs: Any
            kwargs that will be forwarded when calling the preprocessing method.

        Returns
        -------
        Dataset
            Returns preprocessed dataset.

        Examples
        --------
        .. testsetup::

            >>> getfixture('doctest_tmp_cwd')

        Let's load in our dataset first,

        >>> import pymovements as pm
        >>>
        >>> dataset = pm.Dataset("ToyDataset", path='data/toy_dataset')
        >>> dataset.download()# doctest:+ELLIPSIS,+REMOTE_DATA
        Downloading https://... to data...toy_dataset...downloads...
        Checking integrity of ...
        Extracting ... to data...toy_dataset...raw
        Dataset(name='ToyDataset', path='data...toy_dataset')
          experiment: Experiment(...)
          resources: 1 defined
          gaze: 0 recordings
          events: 0 recordings
        >>> dataset.load()# doctest:+ELLIPSIS
        Dataset(name='ToyDataset', path='data...toy_dataset')
          experiment: Experiment(...)
          resources: 1 defined
          gaze: 20 recordings
          events: 20 recordings

        Each call returns the dataset itself:

        Use apply for your gaze transformations:

        >>> dataset.apply('pix2deg')# doctest:+ELLIPSIS
        Dataset(name='ToyDataset', path='data...toy_dataset')...

        >>> dataset.apply('pos2vel', method='neighbors')# doctest:+ELLIPSIS
        Dataset(name='ToyDataset', path='data...toy_dataset')...

        Use apply for your event detection:

        >>> dataset.apply('ivt')# doctest:+ELLIPSIS
        Dataset(name='ToyDataset', path='data...toy_dataset')...

        >>> dataset.apply('microsaccades', minimum_duration=8)# doctest:+ELLIPSIS
        Dataset(name='ToyDataset', path='data...toy_dataset')...

        Use apply for upsampling, downsampling or making the sampling rate constant
        using resample:

        >>> dataset.apply('resample', resampling_rate=2000)# doctest:+ELLIPSIS
        Dataset(name='ToyDataset', path='data...toy_dataset')...
        """
        self._check_gaze()

        disable_progressbar = not verbose
        for gaze in tqdm(
                self.gaze,
                total=len(self.gaze),
                desc=f'Applying {function}',
                unit='file',
                disable=disable_progressbar,
        ):
            gaze.apply(function, **kwargs)

        return self

    def clip(
            self,
            lower_bound: int | float | None,
            upper_bound: int | float | None,
            *,
            input_column: str,
            output_column: str,
            verbose: bool = True,
            **kwargs: Any,
    ) -> Dataset:
        """Clip gaze signal values.

        This method requires a properly initialized ``experiment`` attribute.

        After success, the gaze dataframe is clipped.

        Parameters
        ----------
        lower_bound : int | float | None
            Lower bound of the clipped column, in the same unit as ``input_column``.
        upper_bound : int | float | None
            Upper bound of the clipped column, in the same unit as ``input_column``.
        input_column : str
            Name of the input column.
        output_column : str
            Name of the output column.
        verbose : bool
            If True, show a progress of computation. (default: True)
        **kwargs: Any
            Additional keyword arguments to be passed to the
            :func:`~pymovements.transforms.clip()` method.

        Returns
        -------
        Dataset
            Returns self, useful for method cascading.

        Raises
        ------
        AttributeError
            If :py:attr:`~pymovements.Dataset.gaze` is ``None`` or there are no gaze dataframes
            present in the :py:attr:`~pymovements.Dataset.gaze` attribute, or if the
            ``experiment`` is ``None``.
        """
        return self.apply(
            'clip',
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            input_column=input_column,
            output_column=output_column,
            verbose=verbose,
            **kwargs,
        )

    def resample(
            self,
            resampling_rate: float,
            columns: str | list[str] = 'all',
            fill_null_strategy: str | None = 'interpolate_linear',
            verbose: bool = True,
    ) -> Dataset:
        """Resample a DataFrame to a new sampling rate by timestamps in the time column.

        The DataFrame is resampled by upsampling or downsampling the data to the new sampling rate.
        Can also be used to achieve a constant sampling rate for inconsistent data.

        Parameters
        ----------
        resampling_rate: float
            The new sampling rate in Hz.
        columns: str | list[str]
            The columns to apply the fill null strategy. Specify a single column name or a list of
            column names. If 'all' is specified, the fill null strategy is applied to all columns.
            (default: 'all')
        fill_null_strategy: str | None
            The strategy to fill null values of the resampled DataFrame. Supported strategies
            are: 'forward', 'backward', 'interpolate_linear', 'interpolate_nearest'. If None, no
            values are filled: rows added by resampling and pre-existing missing samples stay
            null.
            (default: 'interpolate_linear')
        verbose: bool
            If True, show a progress of computation. (default: True)

        Returns
        -------
        Dataset
        """
        return self.apply(
            'resample',
            resampling_rate=resampling_rate,
            fill_null_strategy=fill_null_strategy,
            columns=columns,
            verbose=verbose,
        )

    def pix2deg(self, verbose: bool = True) -> Dataset:
        """Compute gaze positions in degrees of visual angle from pixel coordinates.

        This method requires a properly initialized ``experiment`` attribute.

        After success, the gaze dataframe is extended by the resulting dva columns.

        Parameters
        ----------
        verbose : bool
            If True, show progress of computation. (default: True)

        Returns
        -------
        Dataset
            Returns self, useful for method cascading.

        Raises
        ------
        AttributeError
            If :py:attr:`~.Dataset.gaze` is None or there are no gaze dataframes present in the
            :py:attr:`~.Dataset.gaze` attribute, or if ``experiment`` is None.
        """
        return self.apply('pix2deg', verbose=verbose)

    def deg2pix(
            self,
            pixel_origin: str = 'upper left',
            position_column: str = 'position',
            pixel_column: str = 'pixel',
            verbose: bool = True,
    ) -> Dataset:
        """Compute gaze positions in pixel coordinates from degrees of visual angle.

        This method requires a properly initialized ``experiment`` attribute.

        After success, the gaze dataframe is extended by the resulting pixel position columns.

        Parameters
        ----------
        pixel_origin: str
            The desired location of the pixel origin. (default: 'upper left')
            Supported values: ``center``, ``upper left``.
        position_column: str
            The input position column name. (default: 'position')
        pixel_column: str
            The output pixel column name. (default: 'pixel')
        verbose : bool
            If True, show progress of computation. (default: True)

        Returns
        -------
        Dataset
            Returns self, useful for method cascading.

        Raises
        ------
        AttributeError
            If :py:attr:`~.Dataset.gaze` is None or there are no gaze dataframes present in the
            :py:attr:`~.Dataset.gaze` attribute, or if ``experiment`` is None.
        """
        return self.apply(
            'deg2pix',
            pixel_origin=pixel_origin,
            position_column=position_column,
            pixel_column=pixel_column,
            verbose=verbose,
        )

    def pos2acc(
            self,
            *,
            degree: int = 2,
            window_length: int = 7,
            padding: str | float | int | None = 'nearest',
            verbose: bool = True,
    ) -> Dataset:
        """Compute gaze accelerations in dva/s^2 from dva coordinates.

        This method requires a properly initialized ``experiment`` attribute.

        After success, the gaze dataframe is extended by the resulting acceleration columns.

        Parameters
        ----------
        degree: int
            The degree of the polynomial to use. (default: 2)
        window_length: int
            The window size to use in number of samples. (default: 7)
        padding: str | float | int | None
            The padding method to use. See ``savitzky_golay`` for details. (default: 'nearest')
        verbose: bool
            If True, show progress of computation. (default: True)

        Returns
        -------
        Dataset
            Returns self, useful for method cascading.

        Raises
        ------
        AttributeError
            If :py:attr:`~.Dataset.gaze` is None or there are no gaze dataframes present in the
            :py:attr:`~.Dataset.gaze` attribute, or if ``experiment`` is None.
        """
        return self.apply(
            'pos2acc',
            window_length=window_length,
            degree=degree,
            padding=padding,
            verbose=verbose,
        )

    def pos2vel(
            self,
            method: str = 'fivepoint',
            *,
            verbose: bool = True,
            **kwargs: Any,
    ) -> Dataset:
        """Compute gaze velocities in dva/s from dva coordinates.

        This method requires a properly initialized ``experiment`` attribute.

        After success, the gaze dataframe is extended by the resulting velocity columns.

        Parameters
        ----------
        method: str
            Computation method. See :func:`~pymovements.transforms.pos2vel()` for details.
            (default: 'fivepoint')
        verbose: bool
            If True, show progress of computation. (default: True)
        **kwargs: Any
            Additional keyword arguments to be passed to the
            :func:`~pymovements.transforms.pos2vel()` method.

        Returns
        -------
        Dataset
            Returns self, useful for method cascading.

        Raises
        ------
        AttributeError
            If :py:attr:`~.Dataset.gaze` is None or there are no gaze dataframes present in the
            :py:attr:`~.Dataset.gaze` attribute, or if ``experiment`` is None.
        """
        return self.apply('pos2vel', method=method, verbose=verbose, **kwargs)

    def detect_events(
            self,
            method: Callable[..., Events] | str,
            *,
            eye: str = 'auto',
            clear: bool = False,
            verbose: bool = True,
            **kwargs: Any,
    ) -> Dataset:
        """Detect events by applying a specific event detection method.

        Parameters
        ----------
        method : Callable[..., Events] | str
            The event detection method to be applied.
        eye: str
            Select which eye to choose. Valid options are ``auto``, ``left``, ``right`` or ``None``.
            If ``auto`` is passed, eye is inferred in the order ``['right', 'left', 'eye']`` from
            the available :py:attr:`~pymovements.Dataset.gaze` dataframe columns. (default: 'auto')
        clear: bool
            If ``True``, event DataFrame will be overwritten with a new DataFrame instead of being
             merged into the existing one. (default: False)
        verbose: bool
            If ``True``, show a progress bar. (default: True)
        **kwargs: Any
            Additional keyword arguments to be passed to the event detection method.

        Returns
        -------
        Dataset
            Returns self, useful for method cascading.

        Raises
        ------
        AttributeError
            If gaze files have not been loaded yet or gaze files do not contain the right columns.
        """
        return self.detect(
            method=method,
            eye=eye,
            clear=clear,
            verbose=verbose,
            **kwargs,
        )

    def filter_samples(
            self,
            min_velocity: float | None = None,
            max_velocity: float | None = None,
            min_duration: float | None = None,
            max_duration: float | None = None,
            target_event: str | None = None,
    ) -> Dataset:
        """Filter sample rows in each gaze dataframe by velocity and/or duration.

        Filtering is applied in-place to each :py:attr:`~pymovements.Gaze.samples` dataframe.
        If velocity thresholds are provided, the ``velocity`` column is required and interpreted as
        either scalar velocity values or vector-like values (e.g., list components). For vector
        values, the Euclidean norm is used.

        Parameters
        ----------
        min_velocity: float | None
            Keep samples with velocity greater than or equal to this value. (default: None)
        max_velocity: float | None
            Keep samples with velocity less than or equal to this value. (default: None)
        min_duration: float | None
            Keep samples with duration greater than or equal to this value.
            Requires a ``duration`` column. (default: None)
        max_duration: float | None
            Keep samples with duration less than or equal to this value.
            Requires a ``duration`` column. (default: None)
        target_event: str | None
            If provided, keep only samples that belong to the specified event name based on
            :py:attr:`~pymovements.Gaze.events`. (default: None)

        Returns
        -------
        Dataset
            Returns self, useful for method cascading.

        Raises
        ------
        AttributeError
            If gaze files have not been loaded yet.
        ValueError
            If a minimum threshold is greater than the corresponding maximum threshold, or if
            required columns are missing.
        """
        if min_velocity is not None and max_velocity is not None and min_velocity > max_velocity:
            raise ValueError('min_velocity must be less than or equal to max_velocity')
        if min_duration is not None and max_duration is not None and min_duration > max_duration:
            raise ValueError('min_duration must be less than or equal to max_duration')

        self._check_gaze()

        n_removed_invalid_velocity_norm = 0
        n_removed_invalid_duration = 0
        n_filtered_samples = 0

        for gaze in self.gaze:
            filter_expressions: list[pl.Expr] = []
            samples = gaze.samples
            has_velocity_filter = min_velocity is not None or max_velocity is not None
            has_duration_filter = min_duration is not None or max_duration is not None
            has_target_event_filter = target_event is not None and len(target_event) > 0
            invalid_velocity_norm_condition = None
            invalid_duration_condition = None

            if has_velocity_filter:
                if 'velocity' not in samples.columns:
                    raise ValueError(
                        "Cannot filter by velocity because column 'velocity' is missing.",
                    )

                samples = samples.with_columns(
                    pl.col('velocity').map_elements(
                        lambda value: float(np.linalg.norm(value)) if value is not None else None,
                        return_dtype=pl.Float64,
                    ).alias('__velocity_norm'),
                )
                invalid_velocity_norm_condition = (
                    pl.col('__velocity_norm').is_null() |
                    pl.col('__velocity_norm').is_nan()
                )
                filter_expressions.append(~invalid_velocity_norm_condition)

                if min_velocity is not None:
                    filter_expressions.append(pl.col('__velocity_norm') >= min_velocity)
                if max_velocity is not None:
                    filter_expressions.append(pl.col('__velocity_norm') <= max_velocity)

            if has_duration_filter:
                if 'duration' not in samples.columns:
                    raise ValueError(
                        "Cannot filter by duration because column 'duration' is missing.",
                    )

                invalid_duration_condition = (
                    pl.col('duration').is_null() |
                    pl.col('duration').cast(pl.Float64, strict=False).is_nan()
                )
                filter_expressions.append(~invalid_duration_condition)

                if min_duration is not None:
                    filter_expressions.append(pl.col('duration') >= min_duration)
                if max_duration is not None:
                    filter_expressions.append(pl.col('duration') <= max_duration)

            if has_target_event_filter:
                assert target_event is not None
                filter_expressions.append(
                    events2segmentation(
                        events=gaze.events.frame,
                        name=target_event,
                        time_column='time',
                        trial_columns=gaze.trial_columns,
                    ),
                )

            if filter_expressions:
                n_samples_before_filtering = samples.height
                condition = filter_expressions[0]
                for expr in filter_expressions[1:]:
                    condition = condition & expr
                condition_bool = condition.fill_null(False)

                if invalid_velocity_norm_condition is not None:
                    n_removed_invalid_velocity_norm += samples.filter(
                        invalid_velocity_norm_condition & ~condition_bool,
                    ).height
                if invalid_duration_condition is not None:
                    n_removed_invalid_duration += samples.filter(
                        invalid_duration_condition & ~condition_bool,
                    ).height

                samples = samples.filter(condition_bool)
                n_filtered_samples += n_samples_before_filtering - samples.height

            if '__velocity_norm' in samples.columns:
                samples = samples.drop('__velocity_norm')

            gaze.samples = samples

        # final summary of filtering results and warnings
        if n_removed_invalid_velocity_norm > 0:
            warn(
                f'{n_removed_invalid_velocity_norm} samples were removed because velocity norm '
                'was null or NaN during filtering.',
                UserWarning,
            )
        if n_removed_invalid_duration > 0:
            warn(
                f'{n_removed_invalid_duration} samples were removed because duration '
                'was null or NaN during filtering.',
                UserWarning,
            )

        if (
            min_velocity is not None or max_velocity is not None
            or min_duration is not None or max_duration is not None
            or target_event is not None
        ):
            logger.info('Filtered out %d samples.', n_filtered_samples)

        return self

    def detect(
            self,
            method: Callable[..., Events] | str,
            *,
            eye: str = 'auto',
            clear: bool = False,
            verbose: bool = True,
            **kwargs: Any,
    ) -> Dataset:
        """Detect events by applying a specific event detection method.

        Alias for :py:meth:`pymovements.Dataset.detect_events`

        Parameters
        ----------
        method: Callable[..., Events] | str
            The event detection method to be applied.
        eye: str
            Select which eye to choose. Valid options are ``auto``, ``left``, ``right`` or ``None``.
            If ``auto`` is passed, eye is inferred in the order ``['right', 'left', 'eye']`` from
            the available :py:attr:`~pymovements.Dataset.gaze` dataframe columns. (default: 'auto')
        clear: bool
            If ``True``, event DataFrame will be overwritten with a new DataFrame instead of being
             merged into the existing one. (default: False)
        verbose: bool
            If ``True``, show a progress bar. (default: True)
        **kwargs: Any
            Additional keyword arguments to be passed to the event detection method.

        Returns
        -------
        Dataset
            Returns self, useful for method cascading.

        Raises
        ------
        AttributeError
            If gaze files have not been loaded yet or gaze files do not contain the right columns.
        """
        self._check_gaze()

        disable_progressbar = not verbose
        for gaze in tqdm(
                self.gaze,
                total=len(self.gaze),
                desc='Detecting events',
                unit='file',
                disable=disable_progressbar,
        ):
            gaze.detect(method, eye=eye, clear=clear, **kwargs)
        return self

    def drop_event_properties(
            self,
            event_properties: str | list[str],
    ) -> Dataset:
        """Remove event properties from the event dataframe.

        Parameters
        ----------
        event_properties: str | list[str]
            The event properties to remove.

        Raises
        ------
        UnknownMeasure
            If ``event_properties`` does not exist in the event dataframe

        Returns
        -------
        Dataset
            Returns self, useful for method cascading.
        """
        for gaze in self.gaze:
            gaze.drop_event_properties(event_properties)
        return self

    def compute_event_properties(
            self,
            event_properties: str | tuple[str, dict[str, Any]]
            | list[str | tuple[str, dict[str, Any]]],
            name: str | None = None,
            verbose: bool = True,
    ) -> Dataset:
        """Calculate event properties and add them as columns to the event dataframes.

        Calls :py:meth:`~pymovements.Gaze.compute_event_properties` on every gaze object: each
        property is an event measure (:ref:`event-measures`) or a sample measure
        (:ref:`sample-measures`), a measure that accepts ``sampling_rate`` receives the rate of
        the events when none is given, and a column that already exists is overwritten with a
        warning.

        Parameters
        ----------
        event_properties: str | tuple[str, dict[str, Any]] | list[str | tuple[str, dict[str, Any]]]
            The event properties to compute, each a measure name or a tuple of a name and its
            keyword arguments.
        name: str | None
            Process only events that match the name. (default: None)
        verbose : bool
            If ``True``, show a progress bar. (default: True)

        Raises
        ------
        UnknownMeasure
            If ``event_properties`` includes an unknown measure. See :ref:`sample-measures` and
            :ref:`event-measures` for an overview of supported measures.
        RuntimeError
            If specified event name ``name`` is missing from ``events``.

        Returns
        -------
        Dataset
            Returns self, useful for method cascading.
        """
        for gaze in tqdm(
                self.gaze,
                total=len(self.gaze),
                desc='Computing event properties',
                unit='file',
                disable=not verbose,
        ):
            gaze.compute_event_properties(event_properties, name=name)
        return self

    def compute_properties(
            self,
            event_properties: str | tuple[str, dict[str, Any]]
            | list[str | tuple[str, dict[str, Any]]],
            name: str | None = None,
            verbose: bool = True,
    ) -> Dataset:
        """Calculate an event property for and add it as a column to the event dataframe.

        Alias for :py:meth:`pymovements.Dataset.compute_event_properties`

        Parameters
        ----------
        event_properties: str | tuple[str, dict[str, Any]] | list[str | tuple[str, dict[str, Any]]]
            The event properties to compute.
        name: str | None
            Process only events that match the name. (default: None)
        verbose: bool
            If ``True``, show a progress bar. (default: True)

        Returns
        -------
        Dataset
            Returns self, useful for method cascading.

        Raises
        ------
        UnknownMeasure
            If ``event_properties`` includes an unknown measure. See :ref:`sample-measures` and
            :ref:`event-measures` for an overview of supported measures.
        """
        return self.compute_event_properties(
            event_properties=event_properties,
            name=name,
            verbose=verbose,
        )

    def measure_reading(
            self,
            aoi_dict: dict[str, str | Path],
            *,
            save_path: str | Path | None = None,
            group_columns: list[str] | None = None,
            word_index_column: str = 'word_idx',
            word_column: str = 'word',
            event_name: str = 'fixation',
            annotate_events: bool | None = None,
    ) -> ReadingMeasures:
        """Map fixations to AOIs and compute reading measures for an entire dataset.

        The fixations of each recording are mapped to the AOIs of its text and word-level reading
        measures are computed from the mapping, see :py:meth:`~pymovements.Events.measure_reading`.
        With ``annotate_events=True`` the mapping happens on the events of the dataset and index
        columns of an earlier mapping are replaced there, otherwise on an internal copy.

        Parameters
        ----------
        aoi_dict : dict[str, str | Path]
            A dictionary mapping text IDs to their corresponding AOI file paths.
        save_path : str | Path | None
            The directory path where the computed reading measures CSV files will be saved.
            If ``None``, no files are saved to disk. (default: None)
        group_columns : list[str] | None
            Columns that partition each subject-text's fixations into independent reading
            sequences. If ``None``, the fixations of a subject-text are treated as a single
            sequence, matching the flat per-text AOI table. Pass e.g. ``['trial', 'page']`` to
            split them further. (default: None)
        word_index_column : str
            Shared column name in fixations and AOIs that corresponds to the word index of
            the text.
            (default: ``'word_idx'``)
        word_column : str
            Column in AOIs with the content within each AOI.
            (default: ``'word'``)
        event_name : str
            Name of the fixation events to compute measures from. Rows with a different ``name``
            are dropped. The name must start with ``fixation``, because the AOI mapping only maps
            fixation rows (see :py:meth:`~pymovements.Events.map_to_aois`).
            (default: ``'fixation'``)
        annotate_events : bool | None
            If ``True``, the events of the dataset are annotated with the AOI columns in place,
            see :py:meth:`~pymovements.Events.map_to_aois`. If ``False``, the events of the
            dataset stay untouched. ``None`` behaves like ``True`` and emits a
            :py:class:`DeprecationWarning`, the default changes to ``False`` in v0.34.0.
            (default: None)

        Returns
        -------
        ReadingMeasures
            Returns a ReadingMeasures object containing the computed reading measures.
            Its ``metadata['Sources']`` entry lists the event source files and AOI files
            the measures were derived from, with paths below the dataset root recorded
            relative to it.

        Warns
        -----
        DeprecationWarning
            If ``annotate_events`` is ``None``. Annotating the events of the dataset in place is
            the deprecated default since v0.29.0 and will be removed in v0.34.0.
        """
        if annotate_events is None:
            warn(
                'Dataset.measure_reading annotates the events of the dataset with AOI columns in '
                'place. This default is deprecated since version v0.29.0 and will be removed in '
                'v0.34.0. From then on the events of the dataset stay untouched. Pass '
                'annotate_events=True to keep the annotation without this warning, or '
                'annotate_events=False to opt in to the new behavior now.',
                DeprecationWarning,
                stacklevel=2,
            )
            annotate_events = True

        reading_measures_list = []
        reading_measures_metadata: dict[str, Any] = {}

        for events in tqdm(self.events):
            if events.frame.is_empty():
                print('+ skip due to empty DF')
                continue
            text_id = events.frame['text_id'][0]
            subject_id = int(events.frame['subject_id'][0])
            aoi_text_stimulus = text.from_file(
                aoi_dict[text_id],
                aoi_column='character',
                start_x_column='start_x',
                start_y_column='start_y',
                end_x_column='end_x',
                end_y_column='end_y',
                page_column='page',
                custom_read_kwargs={'separator': '\t'},
            )

            if annotate_events:
                # map_to_aois keeps columns the events already have, so a previous mapping
                # would be reused. The index columns the measures consume are dropped first,
                # like Events.measure_reading does on its working copy.
                events.frame = events.frame.drop(
                    [c for c in (word_index_column, 'char_idx') if c in events.frame.columns],
                )
                events.map_to_aois(aoi_text_stimulus)
                # The measures are computed from the in-place annotation, a second mapping on
                # an internal copy would only repeat it.
                reading_measures = ReadingMeasures(
                    compute_reading_measures(
                        events.frame,
                        aoi_text_stimulus.aois,
                        word_index_column=word_index_column,
                        word_column=word_column,
                        event_name=event_name,
                        group_columns=group_columns,
                    ),
                    metadata=merge_sources(deepcopy(events.metadata), aoi_text_stimulus.metadata),
                )
            else:
                reading_measures = events.measure_reading(
                    aoi_text_stimulus,
                    group_columns=group_columns,
                    word_index_column=word_index_column,
                    word_column=word_column,
                    event_name=event_name,
                )

            # The reading measures are derived from the events and their AOI stimulus files.
            # AOI files below the dataset root are recorded relative to it, like all other
            # dataset sources.
            reading_measures_metadata = merge_sources(
                reading_measures_metadata,
                relativize_sources(reading_measures.metadata, self.paths.dataset),
            )

            rm_df = reading_measures.frame.with_columns([
                pl.lit(subject_id).alias('subject_id'),
                pl.lit(text_id).alias('text_id'),
            ])

            # Append the computed reading measures DataFrame to the list
            reading_measures_list.append(rm_df)

            # Save to CSV if save_path is provided
            if save_path is not None:
                rm_filename = f'{subject_id}-{text_id}-reading_measures.csv'
                path_save_rm_file = Path(save_path) / rm_filename
                rm_df.write_csv(path_save_rm_file)

        if reading_measures_list:
            combined_df = pl.concat(reading_measures_list)
        else:
            combined_df = pl.DataFrame()

        return ReadingMeasures(combined_df, metadata=reading_measures_metadata)

    def correct_fixations(
            self,
            aois: TextStimulus,
            algorithm: str | list[str] = 'wisdom_of_the_crowd',
            *,
            directionality: str | None = None,
            word_locations: pl.Series | None = None,
            algorithm_kwargs: dict[str, Any] | None = None,
            fixation_name: str = 'fixation',
            character_level: bool = False,
            verbose: bool = True,
    ) -> Dataset:
        """Correct vertical drift of fixations for all events in the dataset.

        Fixations of each :py:class:`~pymovements.Events` object are corrected per trial
        using the specified drift correction algorithm. Fixation locations are replaced
        with their corrected values. Original locations are preserved in a
        ``location_original`` column and the applied algorithm is recorded in a
        ``correction_algorithm`` column. Trials with too few fixations for the requested
        algorithms are skipped with a UserWarning and stay uncorrected. See
        :py:meth:`~pymovements.Events.correct_fixations` for details.

        Parameters
        ----------
        aois: TextStimulus
            Text stimulus used for line position extraction. Its configured column names
            are mapped to the column names expected by the drift correction algorithms and
            its writing system provides the default reading direction.
        algorithm: str | list[str]
            Name of drift algorithm or list of algorithm names.
            (default: 'wisdom_of_the_crowd')
        directionality: str | None
            Reading direction of the text, either 'left-to-right' or 'right-to-left',
            mirroring the directionality of a text stimulus writing system.
            'top-to-bottom' is not supported and raises a ValueError. If None, the
            reading direction is inferred from the writing system of the text stimulus.
            (default: None)
        word_locations: pl.Series | None
            Series of [x, y] word center coordinates for the DTW-based algorithms
            'compare' and 'warp'. If None, word locations are derived from the aois
            dataframe. A user-supplied series is reused unchanged for every trial, so
            with per-trial AOIs leave it None to derive the word locations of each trial
            separately. (default: None)
        algorithm_kwargs: dict[str, Any] | None
            Additional tuning parameters passed to underlying drift correction algorithms.
            Warning: in ensemble mode an entry fans out to every candidate algorithm whose
            signature accepts the key, even where defaults and semantics differ. For
            example, ``{'x_thresh': 250.0}`` reconfigures 'chain', 'compare' and 'slice'
            at once. (default: None)
        fixation_name: str
            Name of the fixation events to correct. (default: 'fixation')
        character_level: bool
            Set to True when the stimulus AOIs are finer than words, e.g. one row per
            character. The AOIs are then aggregated to one location per word via the
            stimulus' ``word_column``, which must be configured. (default: False)
        verbose: bool
            If ``True``, show a progress bar. (default: True)

        Returns
        -------
        Dataset
            Returns self, useful for method cascading.

        Examples
        --------
        Let's create a dataset holding fixations that drift away from three lines of
        text with their centers at y = 100, 200 and 300:

        >>> import polars as pl
        >>> import pymovements as pm
        >>> events = pm.Events(
        ...     pl.DataFrame({
        ...         'name': ['fixation', 'fixation', 'fixation'],
        ...         'onset': [0, 200, 400],
        ...         'duration': [100, 100, 100],
        ...         'location': [[100.0, 105.0], [110.0, 195.0], [120.0, 302.0]],
        ...     }),
        ... )
        >>> dataset = pm.Dataset(pm.DatasetDefinition(), path='data')
        >>> dataset.gaze.append(pm.Gaze(events=events))
        >>> stimulus = pm.stimulus.TextStimulus(
        ...     aois=pl.DataFrame({
        ...         'word': ['first', 'second', 'third'],
        ...         'start_x': [90.0, 90.0, 90.0],
        ...         'start_y': [80.0, 180.0, 280.0],
        ...         'end_x': [200.0, 200.0, 200.0],
        ...         'end_y': [120.0, 220.0, 320.0],
        ...     }),
        ...     aoi_column='word',
        ...     start_x_column='start_x',
        ...     start_y_column='start_y',
        ...     end_x_column='end_x',
        ...     end_y_column='end_y',
        ... )

        Correcting the fixations snaps each y-coordinate onto its line center and
        preserves the original locations:

        >>> dataset.correct_fixations(stimulus, algorithm='attach', verbose=False)
        Dataset(name='.', path='data')
          gaze: 1 recordings
          events: 1 recordings
        >>> dataset.events[0].frame.select(['name', 'location', 'location_original'])
        shape: (3, 3)
        ┌──────────┬────────────────┬───────────────────┐
        │ name     ┆ location       ┆ location_original │
        │ ---      ┆ ---            ┆ ---               │
        │ str      ┆ list[f64]      ┆ list[f64]         │
        ╞══════════╪════════════════╪═══════════════════╡
        │ fixation ┆ [100.0, 100.0] ┆ [100.0, 105.0]    │
        │ fixation ┆ [110.0, 200.0] ┆ [110.0, 195.0]    │
        │ fixation ┆ [120.0, 300.0] ┆ [120.0, 302.0]    │
        └──────────┴────────────────┴───────────────────┘
        """
        disable_progressbar = not verbose
        for events in tqdm(self.events, disable=disable_progressbar):
            if events.frame.is_empty():
                continue
            events.correct_fixations(
                aois,
                algorithm=algorithm,
                directionality=directionality,
                word_locations=word_locations,
                algorithm_kwargs=algorithm_kwargs,
                fixation_name=fixation_name,
                character_level=character_level,
            )
        return self

    def clear_events(self) -> Dataset:
        """Clear event DataFrame.

        Clears the event DataFrame of each gaze object via :py:meth:`~.Gaze.clear_events`,
        which preserves trial columns in the emptied event DataFrames.

        Returns
        -------
        Dataset
            Returns self, useful for method cascading.
        """
        if len(self.events) == 0:
            return self

        for gaze in self.gaze:
            gaze.clear_events()

        return self

    def drop_nulls(
            self,
            subset: list[str] | None = None,
            how: Literal['all', 'any'] = 'any',
            samples: bool = True,
            events: bool = True,
    ) -> Dataset:
        """Drop samples and events with null values.

        Parameters
        ----------
        subset: list[str] | None
            List of column names to check for null values. If None, each frame is checked on its
            own columns: sample frames on all sample columns, event frames on all event columns.
            If a list is given, all named columns must exist in every targeted frame.
            (default: None)
        how: Literal['all', 'any']
            If 'any', drop rows where *any* of the specified columns are null. If 'all', drop rows
            where *all* of the specified columns are null. A nested list column like ``pixel`` or
            ``position`` counts as null if any of its components is null under 'any', and only if
            all of its components are null under 'all'. (default: 'any')
        samples: bool
            If True, drop samples with null values. (default: True)
        events: bool
            If True, drop events with null values. (default: True)

        Returns
        -------
        Dataset
            Returns self, useful for method cascading.

        Raises
        ------
        ValueError
            If `how` is neither 'any' nor 'all', or if `subset` contains columns that do not
            exist in a targeted frame.

        Examples
        --------
        Initialize your :py:class:`~pymovements.Dataset` object and load the data first:

        >>> import pymovements as pm
        >>>
        >>> dataset = pm.Dataset("ToyDataset", path='data/ToyDataset')# doctest: +SKIP
        >>> dataset.load()# doctest: +SKIP

        Drop all samples and events with null values:

        >>> dataset.drop_nulls()# doctest: +SKIP

        Drop only samples where any pixel component is null:

        >>> dataset.drop_nulls(subset=['pixel'], events=False)# doctest: +SKIP
        """
        if samples:
            for gaze in self.gaze:
                gaze.drop_nulls(subset, how=how, events=events)
        elif events:
            for events_ in self.events:
                events_.drop_nulls(subset, how=how)

        return self

    def save(
            self,
            events_dirname: str | None = None,
            preprocessed_dirname: str | None = None,
            verbose: int = 1,
            extension: str = 'feather',
    ) -> Dataset:
        """Save preprocessed gaze and event files.

        Data will be saved as feather/csv files to ``Dataset.preprocessed_roothpath`` or
        ``Dataset.events_roothpath`` with the same directory structure as the raw data.

        Returns
        -------
        Dataset
            Returns self, useful for method cascading.

        Parameters
        ----------
        events_dirname: str | None
            One-time usage of an alternative directory name to save data relative to
            dataset path. (default: None)
        preprocessed_dirname: str | None
            One-time usage of an alternative directory name to save data relative to
            dataset path. (default: None)
        verbose: int
            Verbosity level (0: no print output, 1: show progress bar, 2: print saved filepaths)
            (default: 1)
        extension: str
            Extension specifies the file format to store the data. (default: 'feather')
        """
        self.save_events(events_dirname, verbose=verbose, extension=extension)
        self.save_preprocessed(preprocessed_dirname, verbose=verbose, extension=extension)
        return self

    def save_events(
            self,
            events_dirname: str | None = None,
            verbose: int = 1,
            extension: str = 'feather',
    ) -> Dataset:
        """Save events to files.

        Data will be saved as feather files to ``Dataset.events_roothpath`` with the same directory
        structure as the raw data.

        Parameters
        ----------
        events_dirname: str | None
            One-time usage of an alternative directory name to save data relative to
            dataset path. (default: None)
        verbose: int
            Verbosity level (0: no print output, 1: show progress bar, 2: print saved filepaths)
            (default: 1)
        extension: str
            Specifies the file format for loading data. Valid options are: `csv`, `feather`.
            (default: 'feather')

        Returns
        -------
        Dataset
            Returns self, useful for method cascading.

        Raises
        ------
        ValueError
            If extension is not in list of valid extensions.
        """
        dataset_files.save_events(
            events=self.events,
            fileinfo=self.fileinfo['gaze'],
            paths=self.paths,
            events_dirname=events_dirname,
            verbose=verbose,
            extension=extension,
        )
        return self

    def save_preprocessed(
            self,
            preprocessed_dirname: str | None = None,
            verbose: int = 1,
            extension: str = 'feather',
    ) -> Dataset:
        """Save preprocessed gaze files.

        Data will be saved as feather files to ``Dataset.preprocessed_roothpath`` with the same
        directory structure as the raw data.

        Parameters
        ----------
        preprocessed_dirname: str | None
            One-time usage of an alternative directory name to save data relative to
            dataset path. (default: None)
        verbose: int
            Verbosity level (0: no print output, 1: show progress bar, 2: print saved filepaths)
            (default: 1)
        extension: str
            Specifies the file format for loading data. Valid options are: `csv`, `feather`.
            (default: 'feather')

        Returns
        -------
        Dataset
            Returns self, useful for method cascading.

        Raises
        ------
        ValueError
            If extension is not in list of valid extensions.
        """
        dataset_files.save_preprocessed(
            gazes=self.gaze,
            fileinfo=self.fileinfo['gaze'],
            paths=self.paths,
            preprocessed_dirname=preprocessed_dirname,
            verbose=verbose,
            extension=extension,
        )
        return self

    def report_data_quality(
            self,
            *,
            output_path: Path | str | None = None,
            checks: list[str] | None = None,
            measures: list[str] | None = None,
            levels: list[str] | None = None,
            raise_on_error: bool = False,
            max_gap_factor: float = 5.0,
            max_deviation: float = 0.05,
            min_fraction: float = 0.95,
    ) -> DataQualityReport:
        """Run sanity checks and compute data quality measures for all loaded gaze data.

        Three processing stages are executed in sequence:

        1. **Validation checks** — eight stimulus-agnostic checks (see *checks* parameter)
           that verify column presence, dtypes, temporal continuity, and gaze range.
        2. **Quality measures** — ``data_loss``, ``std_rms``, ``rms_s2s``, and ``bcea``
           aggregated at dataset, subject, session, and trial level.
        3. **BIDS output** (optional) — writes derivative TSV/JSON files and a
           ``warnings.log`` under ``output_path / 'derivatives' / 'pymovements' /``.

        Parameters
        ----------
        output_path : Path | str | None
            If provided, write BIDS-conformant derivative report files here.
            (default: None)
        checks : list[str] | None
            Check identifiers to run. ``None`` runs all eight checks. Valid identifiers:
            ``'trial_columns_exist'``, ``'trial_columns_dtype'``,
            ``'time_column_exists'``, ``'gaze_components_defined'``,
            ``'time_monotone'``, ``'max_gap'``, ``'sampling_rate_consistency'``,
            ``'gaze_range'``.
            (default: None)
        measures : list[str] | None
            Measure identifiers to compute. ``None`` computes all four. Valid:
            ``'data_loss'``, ``'std_rms'``, ``'rms_s2s'``, ``'bcea'``.
            (default: None)
        levels : list[str] | None
            Aggregation levels for measures. ``None`` uses all four. Valid:
            ``'dataset'``, ``'subject'``, ``'session'``, ``'trial'``.
            (default: None)
        raise_on_error : bool
            If ``True``, raise :py:exc:`~pymovements.ValidationError`
            on the first check result with severity ``'fail'`` or ``'error'``. (default: False)
        max_gap_factor : float
            Maximum allowed inter-sample gap as a multiple of the expected ISI.
            Passed to the ``'max_gap'`` check. (default: 5.0)
        max_deviation : float
            Maximum allowed relative deviation between empirical and declared
            sampling rate. Passed to the ``'sampling_rate_consistency'`` check.
            (default: 0.05, i.e. 5%)
        min_fraction : float
            Minimum fraction of non-null samples that must lie within screen bounds.
            Passed to the ``'gaze_range'`` check. (default: 0.95, i.e. 95%)

        Returns
        -------
        DataQualityReport
            An object containing all :py:class:`~pymovements.CheckResult` objects
            and per-level measure :py:class:`polars.DataFrame` tables.

        Raises
        ------
        ValidationError
            If *raise_on_error* is ``True`` and any check produces an error result.
        ValueError
            If any name in *checks* is not a valid check identifier.

        Examples
        --------
        >>> import pymovements as pm
        >>> # dataset = pm.Dataset('ExampleDataset', path='data/')
        >>> # dataset.load()
        >>> # report = dataset.report_data_quality()
        >>> # print(report.summary())
        """
        checks_to_run = set(checks) if checks is not None else set(_ALL_CHECKS.keys())
        levels_to_run = (
            levels if levels is not None else ['dataset', 'subject', 'session', 'trial']
        )

        if checks is not None:
            unknown = checks_to_run - set(_ALL_CHECKS.keys())
            if unknown:
                raise ValueError(
                    f'Unknown check identifier(s) {sorted(unknown)!r}. '
                    f'Valid identifiers: {list(_ALL_CHECKS.keys())!r}',
                )

        # Use real file paths from fileinfo when available; otherwise leave blank.
        if (
            isinstance(self.fileinfo, dict)
            and 'gaze' in self.fileinfo
            and 'filepath' in self.fileinfo['gaze'].columns
        ):
            source_paths: list[str] = self.fileinfo['gaze']['filepath'].cast(pl.Utf8).to_list()
        else:
            source_paths = ['' for _ in self.gaze]

        check_results: list = []

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')

            for idx, gaze in enumerate(self.gaze):
                src = source_paths[idx] if idx < len(source_paths) else ''
                results = gaze.validate(
                    trial_columns_exist='trial_columns_exist' in checks_to_run,
                    trial_columns_dtype='trial_columns_dtype' in checks_to_run,
                    time_column_exists='time_column_exists' in checks_to_run,
                    gaze_components_defined='gaze_components_defined' in checks_to_run,
                    time_monotone='time_monotone' in checks_to_run,
                    max_gap='max_gap' in checks_to_run,
                    max_gap_factor=max_gap_factor,
                    sampling_rate_consistency='sampling_rate_consistency' in checks_to_run,
                    max_deviation=max_deviation,
                    gaze_range='gaze_range' in checks_to_run,
                    min_fraction=min_fraction,
                    source_path=src,
                )
                for result in results:
                    check_results.append(result)
                    if raise_on_error and result.severity in {'fail', 'error'}:
                        raise ValidationError(
                            check_id=result.code,
                            message=str(result.message),
                            affected_files=result.sources,
                        )

            measure_results = compute_measures(
                gaze_list=self.gaze,
                fileinfo=self.fileinfo,
                levels=levels_to_run,
                measures=measures,
            )

            captured_warnings = [str(w.message) for w in caught]

        report = DataQualityReport(
            check_results=check_results,
            measures=measure_results,
            warning_log=captured_warnings,
        )

        if output_path is not None:
            report.save_bids_report(Path(output_path))

        return report

    def download(
            self,
            *,
            extract: bool = True,
            remove_finished: bool = False,
            resume: bool = True,
            verify_checksum: bool = True,
            verbose: int = 1,
    ) -> Dataset:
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
        extract: bool
            Extract dataset archive files. (default: True)
        remove_finished: bool
            Remove archive files after extraction. (default: False)
        resume: bool
            Resume previous extraction by skipping existing files.
            Checks for the correct size of existing files but not integrity. (default: True)
        verify_checksum : bool
            If True, check integrity by using the MD5 checksum. (default: True)
        verbose: int
            Verbosity levels: (1) Show download progress bar and print info messages on downloading
            and extracting archive files without printing messages for recursive archive extraction.
            (2) Print additional messages for each recursive archive extract. (default: 1)

        Returns
        -------
        Dataset
            Returns self, useful for method cascading.

        Raises
        ------
        AttributeError
            If no downloadable sources are found in the dataset definition.
        RuntimeError
            If downloading a resource failed for all given mirrors.
        """
        logger.info(self._disclaimer())

        dataset_download.download_dataset(
            definition=self.definition,
            paths=self.paths,
            extract=extract,
            remove_finished=remove_finished,
            resume=resume,
            verify_checksum=verify_checksum,
            verbose=bool(verbose),
        )
        return self

    def extract(
            self,
            *,
            remove_finished: bool = False,
            remove_top_level: bool = True,
            resume: bool = True,
            verbose: int = 1,
    ) -> Dataset:
        """Extract downloaded dataset archive files.

        Parameters
        ----------
        remove_finished: bool
            Remove archive files after extraction. (default: False)
        remove_top_level: bool
            If ``True``, remove the top-level directory if it has only one child. (default: True)
        resume: bool
            Resume previous extraction by skipping existing files.
            Checks for the correct size of existing files but not integrity. (default: True)
        verbose: int
            Verbosity levels: (1) Print messages for extracting each dataset resource without
            printing messages for recursive archives. (2) Print additional messages for each
            recursive archive extract. (default: 1)

        Returns
        -------
        Dataset
            Returns self, useful for method cascading.

        Raises
        ------
        AttributeError
            If a resource resolves to a source without a filename, since such a file can never
            have been downloaded.
        ValueError
            If the resolved sources of the resources conflict (see
            :py:meth:`~pymovements.DatasetDefinition.resolved_sources`).
        """
        dataset_download.extract_dataset(
            definition=self.definition,
            paths=self.paths,
            remove_finished=remove_finished,
            remove_top_level=remove_top_level,
            resume=resume,
            verbose=verbose,
        )
        return self

    @property
    def path(self) -> Path:
        """The path to the dataset directory.

        The dataset path points to the dataset directory under the root path. Per default, the
        dataset path points to the exact same directory as the root path. Add ``dataset_dirname``
        to your initialization call to specify an explicit dataset directory in your root path.

        Returns
        -------
        Path
            Path to the dataset directory.

        Example
        -------
        By passing a `str` or a `Path` as `path` during initialization, you can explicitly set the
        directory path of the dataset:

        >>> import pymovements as pm
        >>>
        >>> dataset = pm.Dataset("ToyDataset", path='/path/to/your/dataset')
        >>> dataset.path  # doctest: +SKIP
        Path('/path/to/your/dataset')

        If you just want to specify the root directory path which holds all your local datasets, you
        can pass a :py:class:`~pymovements.DatasetPaths` object and set the `root`:

        >>> paths = pm.DatasetPaths(root='/path/to/your/common/root/')
        >>> dataset = pm.Dataset("ToyDataset", path=paths)
        >>> dataset.path  # doctest: +SKIP
        Path('/path/to/your/common/root/ToyDataset')

        You can also specify an alternative dataset directory name:

        >>> paths = pm.DatasetPaths(root='/path/to/your/common/root/', dataset='my_dataset')
        >>> dataset = pm.Dataset("ToyDataset", path=paths)
        >>> dataset.path  # doctest: +SKIP
        Path('/path/to/your/common/root/my_dataset')
        """
        return self.paths.dataset

    def _check_fileinfo(self) -> None:
        """Check if fileinfo attribute is set and there is at least one row present."""
        if self.fileinfo is None:
            raise AttributeError(
                'fileinfo was not loaded yet. please run load() or scan() beforehand',
            )
        if len(self.fileinfo) == 0:
            raise AttributeError('no files present in fileinfo attribute')

    def _check_gaze(self) -> None:
        """Check if gaze attribute is set and there is at least one gaze dataframe available."""
        if self.gaze is None:
            raise AttributeError('gaze files were not loaded yet. please run load() beforehand')
        if len(self.gaze) == 0:
            raise AttributeError('no files present in gaze attribute')

    def summary(self) -> None:
        """Print a summary of the dataset.

        The summary extends the string representation with the total number of loaded gaze
        samples, their estimated in-memory size and the total number of detected events,
        including the event counts grouped by event name across all recordings.

        See Also
        --------
        pymovements.Events.summary : Print a summary of the events.
        pymovements.Dataset.report_data_quality :
            Check dataset configuration and compute data quality measures.

        Examples
        --------
        Initialize your :py:class:`~pymovements.Dataset` object and load the data first:

        >>> import pymovements as pm
        >>>
        >>> dataset = pm.Dataset("ToyDataset", path='data/ToyDataset')# doctest: +SKIP
        >>> dataset.load()# doctest: +SKIP

        Print the dataset summary:

        >>> dataset.summary()# doctest: +SKIP
        Dataset(name='ToyDataset', path='data/ToyDataset')
          experiment: Experiment(screen=Screen(...), eyetracker=EyeTracker(...))
          resources: 1 defined
          gaze: 20 recordings
          events: 20 recordings
          total samples: 566,715 (26.1 MB in memory)
          total events: 0
        """
        lines = [str(self)]

        total_samples = sum(
            len(gaze.samples) for gaze in self.gaze if gaze.samples is not None
        )
        estimated_size_mb = sum(
            gaze.samples.estimated_size() for gaze in self.gaze if gaze.samples is not None
        ) / (1024 * 1024)
        lines.append(f'  total samples: {total_samples:,} ({estimated_size_mb:.1f} MB in memory)')

        total_events = sum(len(events) for events in self.events)
        lines.append(f'  total events: {total_events:,}')

        if total_events:
            name_counts = pl.concat(
                [events.frame.select('name') for events in self.events],
            )['name'].value_counts().sort('name')
            for name, count in name_counts.iter_rows():
                lines.append(f'    {name}: {count:,}')

        print('\n'.join(lines))

    def __str__(self) -> str:
        """Return string representation of Dataset.

        The representation includes the dataset name and path, the experiment definition, the
        number of defined resources and the number of loaded gaze and event recordings.
        """
        lines = [f'{type(self).__name__}(name={self.definition.name!r}, path={str(self.path)!r})']

        if self.definition.experiment:
            lines.append(f'  experiment: {self.definition.experiment}')

        if self.definition.resources:
            lines.append(f'  resources: {len(self.definition.resources)} defined')

        lines.append(f'  gaze: {len(self.gaze)} recordings')
        lines.append(f'  events: {len(self.events)} recordings')

        return '\n'.join(lines)

    def __repr__(self) -> str:
        """Return string representation of Dataset."""
        return self.__str__()

    def _disclaimer(self) -> str:
        """Return string for dataset download disclaimer."""
        if self.definition.long_name is not None:
            dataset_name = self.definition.long_name
        else:
            dataset_name = self.definition.name + ' dataset'

        return f"""
        You are downloading the {dataset_name}. Please be aware that pymovements does not
        host or distribute any dataset resources and only provides a convenient interface to
        download the public dataset resources that were published by their respective authors.

        Please cite the referenced publication if you intend to use the dataset in your research.
        """
