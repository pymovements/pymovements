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
"""Gaze implementation."""
# pylint: disable=too-many-lines
from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any
from typing import Literal
from typing import overload
from warnings import warn

import polars
import yaml

from pymovements import transforms
from pymovements._utils.column_nesting import get_nested_columns
from pymovements._utils.column_nesting import unnest_list_columns
from pymovements._utils.html import repr_html
from pymovements._utils.nulls import row_is_null
from pymovements._utils.sources import merge_sources
from pymovements._utils.time import duration_to_ms
from pymovements._utils.time import durations_to_ms
from pymovements._utils.time import time_column_to_duration_us
from pymovements.events import EventDetectionLibrary
from pymovements.events import Events
from pymovements.events._utils.selection import resolve_sampling_rate
from pymovements.events.events import _carry_detected_entries
from pymovements.events.events import _resolve_offset_convention
from pymovements.exceptions import ColumnDtypeError
from pymovements.gaze.experiment import Experiment
from pymovements.gaze.quality import DataQualityReport
from pymovements.gaze.quality import run_report
from pymovements.gaze.validation import check_gaze_components_defined
from pymovements.gaze.validation import check_gaze_range
from pymovements.gaze.validation import check_max_gap
from pymovements.gaze.validation import check_sampling_rate_consistency
from pymovements.gaze.validation import check_time_column_exists
from pymovements.gaze.validation import check_time_monotone
from pymovements.gaze.validation import check_trial_columns_dtype
from pymovements.gaze.validation import check_trial_columns_exist
from pymovements.gaze.validation import CheckResult
from pymovements.measure.events.measures import EVENT_MEASURES
from pymovements.measure.events.processing import EventProcessor
from pymovements.measure.events.processing import EventSamplesProcessor
from pymovements.measure.events.processing import measures_with_kwargs
from pymovements.measure.reading import ReadingMeasures
from pymovements.measure.samples.library import SampleMeasureLibrary
from pymovements.stimulus import TextStimulus

# Transforms whose output for a sample only depends on that sample's own values. They can be
# applied to the whole frame at once and do not need the per-trial grouping that windowed
# transforms (e.g. pos2vel, smooth) require.
_ELEMENT_WISE_TRANSFORMS = frozenset({'pix2deg', 'deg2pix'})

_AOI_ROW_ID = '__pymovements_aoi_row_id'
_AOI_MATCH_ORDER = '__pymovements_aoi_match_order'
_AOI_X = '__pymovements_aoi_x'
_AOI_Y = '__pymovements_aoi_y'
_AOI_START_X = '__pymovements_aoi_start_x'
_AOI_START_Y = '__pymovements_aoi_start_y'
_AOI_END_X = '__pymovements_aoi_end_x'
_AOI_END_Y = '__pymovements_aoi_end_y'


def _is_numeric_or_null(dtype: polars.DataType) -> bool:
    """Return whether coordinates of this dtype can be matched to AOIs without parsing."""
    return dtype.is_numeric() or dtype == polars.Null


# Parameter names of transformation methods that refer to the column they read from.
_TRANSFORM_INPUT_COLUMN_PARAMETERS = ('pixel_column', 'position_column', 'input_column', 'column')
_TRANSFORM_OUTPUT_COLUMN_PARAMETERS = {'deg2pix': 'pixel_column', 'pix2deg': 'position_column'}


def _numeric_counterpart(
        dtype: polars.DataType | polars.datatypes.DataTypeClass,
) -> polars.DataType | None:
    """Return the dtype with all non-numeric leaf dtypes replaced by Float64.

    Returns None if the dtype is already numeric, or is a null dtype.
    """
    dtype_instance = dtype if isinstance(dtype, polars.DataType) else dtype()
    if isinstance(dtype_instance, polars.List):
        inner = _numeric_counterpart(dtype_instance.inner)
        return None if inner is None else polars.List(inner)
    if isinstance(dtype_instance, polars.Array):
        inner = _numeric_counterpart(dtype_instance.inner)
        return None if inner is None else polars.Array(inner, dtype_instance.shape)
    if isinstance(dtype_instance, polars.Struct):
        struct_fields: dict[str, polars.DataType | polars.datatypes.DataTypeClass] = {}
        needs_cast = False
        for field in dtype_instance.fields:
            counterpart = _numeric_counterpart(field.dtype)
            needs_cast = needs_cast or counterpart is not None
            struct_fields[field.name] = field.dtype if counterpart is None else counterpart
        return polars.Struct(struct_fields) if needs_cast else None
    if _is_numeric_or_null(dtype_instance):
        return None
    return polars.Float64()


def _is_compatible_trial_dtype(
        samples_dtype: polars.DataType,
        events_dtype: polars.DataType,
) -> bool:
    """Return whether trial keys of these dtypes are compatible between samples and events.

    Integer widths and string-like dtypes are interchangeable, and a null column in samples is
    compatible with any dtype in events. Any other pair must be equal.
    """
    if samples_dtype in (events_dtype, polars.Null):
        return True
    if events_dtype == polars.Null:
        return False
    if samples_dtype.is_integer() and events_dtype.is_integer():
        return True
    string_like = (polars.String, polars.Categorical, polars.Enum)
    return isinstance(samples_dtype, string_like) and isinstance(events_dtype, string_like)


def _list_xy_exprs(column: str, eye: str) -> tuple[polars.Expr, polars.Expr]:
    """Build expressions selecting one eye's x/y from a list column of components.

    The list is interpreted as ``[x, y]`` for two components and as
    ``[xl, yl, xr, yr, (xa, ya)?]`` for four or more components, mirroring the eye selection of
    the previous per-row implementation.
    """
    n_components = polars.col(column).list.len()

    def value(index: int) -> polars.Expr:
        return polars.col(column).list.get(index, null_on_oob=True)

    xl, yl, xr, yr, xa, ya = (value(index) for index in range(6))
    has_cyclops = xa.is_not_null() & ya.is_not_null()
    has_right = xr.is_not_null() & yr.is_not_null()
    has_four = xl.is_not_null() & yl.is_not_null() & has_right
    mean_x = (xl + xr) / 2.0
    mean_y = (yl + yr) / 2.0

    req_eye = eye if eye in {'left', 'right', 'mono', 'auto', 'cyclops'} else 'right'
    if req_eye == 'left':
        general_x, general_y = xl, yl
    elif req_eye == 'right':
        general_x, general_y = xr, yr
    elif req_eye == 'mono':
        general_x = polars.when(has_cyclops).then(xa).when(has_right).then(xr).otherwise(xl)
        general_y = polars.when(has_cyclops).then(ya).when(has_right).then(yr).otherwise(yl)
    else:  # 'auto' and 'cyclops' share the same preference order
        general_x = (
            polars.when(has_cyclops).then(xa)
            .when(has_four).then(mean_x)
            .when(has_right).then(xr)
            .otherwise(xl)
        )
        general_y = (
            polars.when(has_cyclops).then(ya)
            .when(has_four).then(mean_y)
            .when(has_right).then(yr)
            .otherwise(yl)
        )

    # A two-component list is always treated as mono, regardless of the requested eye.
    x_expr = polars.when(n_components == 2).then(value(0)).otherwise(general_x)
    y_expr = polars.when(n_components == 2).then(value(1)).otherwise(general_y)
    return x_expr.cast(polars.Float64), y_expr.cast(polars.Float64)


def _match_points_to_aois(
        aoi_dataframe: TextStimulus,
        points: polars.DataFrame,
) -> polars.DataFrame:
    """Return the AOI columns for gaze points, aligned to ``points`` row order.

    Points with null coordinates and points without a matching AOI receive null values. One
    warning reports the number of points with null coordinates. Matching is done with a single
    vectorized spatial join.
    """
    aoi_columns = list(aoi_dataframe.aois.columns)

    # Materialize the AOI geometry under reserved names (casting to Float64, as join_where
    # compares dtypes strictly). The join then only references reserved names, so it can never
    # pick up a same-named column from the points frame.
    aois = aoi_dataframe.aois.with_columns(
        polars.int_range(polars.len()).alias(_AOI_MATCH_ORDER),
        polars.col(aoi_dataframe.start_x_column).cast(polars.Float64).alias(_AOI_START_X),
        polars.col(aoi_dataframe.start_y_column).cast(polars.Float64).alias(_AOI_START_Y),
    )
    if aoi_dataframe.width_column is not None:
        aois = aois.with_columns(
            (polars.col(_AOI_START_X) + polars.col(aoi_dataframe.width_column)).alias(_AOI_END_X),
            (polars.col(_AOI_START_Y) + polars.col(aoi_dataframe.height_column)).alias(_AOI_END_Y),
        )
    elif aoi_dataframe.end_x_column is not None:
        aois = aois.with_columns(
            polars.col(aoi_dataframe.end_x_column).cast(polars.Float64).alias(_AOI_END_X),
            polars.col(aoi_dataframe.end_y_column).cast(polars.Float64).alias(_AOI_END_Y),
        )
    else:
        raise ValueError(
            'either TextStimulus.width or TextStimulus.end_x_column must be defined',
        )

    n_invalid = points.select(
        (polars.col(_AOI_X).is_null() | polars.col(_AOI_Y).is_null()).sum(),
    ).item()
    if n_invalid:
        warn(
            f'Invalid eye coordinates in {n_invalid} of {points.height} samples for AOI '
            'lookup. Returning no match for these samples.',
            UserWarning,
        )

    matches = points.join_where(
        aois,
        polars.col(_AOI_START_X) <= polars.col(_AOI_X),
        polars.col(_AOI_X) < polars.col(_AOI_END_X),
        polars.col(_AOI_START_Y) <= polars.col(_AOI_Y),
        polars.col(_AOI_Y) < polars.col(_AOI_END_Y),
    )

    multiple = (
        matches.group_by(_AOI_ROW_ID).len().filter(polars.col('len') > 1)
        .join(points.select(_AOI_ROW_ID, _AOI_X, _AOI_Y), on=_AOI_ROW_ID, how='left')
        .sort(_AOI_ROW_ID)
    )
    for candidate in multiple.iter_rows(named=True):
        warn(
            f'Multiple AOIs matched this point (x={candidate[_AOI_X]}, y={candidate[_AOI_Y]}).',
            UserWarning,
        )

    matched = (
        matches.sort([_AOI_ROW_ID, _AOI_MATCH_ORDER])
        .group_by(_AOI_ROW_ID)
        .agg([polars.col(column).first() for column in aoi_columns])
    )

    return (
        points.select(_AOI_ROW_ID)
        .join(matched, on=_AOI_ROW_ID, how='left')
        .sort(_AOI_ROW_ID)
        .select(aoi_columns)
    )


@repr_html(['samples', 'events', 'metadata', 'messages', 'trial_columns', 'experiment'])
class Gaze:
    """Self-contained data structure containing gaze represented as samples or events.

    Includes metadata on the experiment and recording setup.

    Each row is a sample at a specific timestep.
    Each column is a channel in the gaze time series.

    Parameters
    ----------
    samples: polars.DataFrame | None
        A dataframe that contains gaze samples. (default: None)
    experiment : Experiment | None
        The experiment definition. (default: None)
    events: Events | None
        A dataframe of events in the gaze signal. (default: None)
    metadata: dict[str, Any] | None
        Dictionary containing additional metadata. A ``Sources`` entry lists the files the
        gaze data was loaded from and is propagated to the events. Reloading a file saved
        with :py:meth:`save` records the reloaded file, not the sources of the original
        data. (default: None)
    messages: polars.DataFrame | None
        DataFrame containing messages from the experiment.
        The required columns are 'time' and 'content'. The ``time`` column is converted to a
        ``polars.Duration`` column with microsecond precision. Numeric input is interpreted
        as milliseconds. (default: None)
    trial_columns: str | list[str] | None
        The name of the trial columns in the input data frame. If the list is empty or None,
        the input data frame is assumed to contain only one trial. If the list is not empty,
        the input data frame is assumed to contain multiple trials, and the transformation
        methods will be applied to each trial separately. (default: None)
    calibrations: polars.DataFrame | None
        The calibrations from the data: time, num_points, eye, tracking_mode, grade.
        The ``grade`` column holds the EyeLink flag ``GOOD`` or ``FAILED``, or null when the
        file carries none. A ``time`` column, if present, is converted to a ``polars.Duration``
        column with microsecond precision. Numeric input is interpreted as milliseconds.
        None by default, to be populated by I/O helpers (e.g. from_asc). (default: None)
    validations: polars.DataFrame | None
        The validations from the data: time, num_points, eye, accuracy_avg, accuracy_max,
        grade. The ``grade`` column holds the EyeLink flag ``GOOD``, ``FAIR``, ``POOR`` or
        ``ABORTED``, or null when the file carries none. Rows graded ``ABORTED`` carry null
        ``num_points``, ``accuracy_avg`` and ``accuracy_max``. A ``time`` column, if present,
        is converted to a ``polars.Duration`` column with microsecond precision. Numeric input
        is interpreted as milliseconds.
        None by default, to be populated by I/O helpers (e.g. from_asc).
        (default: None)
    time_column: str | None
        The name of the timestamp column in the input data frame. This column will be renamed to
        ``time``. (default: None)
    time_unit: str | None
        The unit of the timestamps in the timestamp column in the input data frame. Supported
        units are 's' for seconds, 'ms' for milliseconds, 'us' for microseconds and 'step' for
        steps. If the unit is 'step' the experiment definition must be specified. All timestamps
        will be converted to a ``polars.Duration`` column with microsecond precision. If the
        column already holds ``polars.Duration`` values, it is used as is and ``time_unit`` is
        ignored. If time_unit is None, milliseconds are assumed. (default: None)
    pixel_columns:list[str] | None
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
    distance_column: str | None
        The name of the column containing eye-to-screen distance in millimeters for each sample
        in the input data frame. If specified, the column will be used for pixel to dva
        transformations. If not specified, the constant eye-to-screen distance will be taken
        from the experiment definition. This column will be renamed to ``distance``. (default: None)
    auto_column_detect: bool
        Flag indicating if the column names should be inferred automatically. (default: False)

    Attributes
    ----------
    samples: polars.DataFrame
        A dataframe of recorded gaze samples.
    events: Events
        A dataframe of events in the gaze signal.
    experiment : Experiment | None
        The experiment definition.
    metadata: dict[str, Any] | None
        Dictionary containing additional metadata. A ``Sources`` entry lists the files the
        gaze data was loaded from. Reloading a file saved with :py:meth:`save` records the
        reloaded file, not the sources of the original data.
    messages: polars.DataFrame | None
        DataFrame containing messages from the experiment session. The ``time`` column is
        stored as a ``polars.Duration`` column with microsecond precision.
    trial_columns: list[str] | None
        The name of the trial columns in the samples data frame. If not None, the transformation
        methods will be applied to each trial separately.
    n_components: int | None
        The number of components in the pixel, position, velocity and acceleration columns.
    calibrations: polars.DataFrame | None
        The calibrations from the data: time, num_points, eye, tracking_mode, grade.
        The ``grade`` column holds the EyeLink flag ``GOOD`` or ``FAILED``, or null when the
        file carries none. A ``time`` column, if present, is stored as a ``polars.Duration``
        column with microsecond precision.
        None by default, to be populated by I/O helpers (e.g. from_asc).
    validations: polars.DataFrame | None
        The validations from the data: time, num_points, eye, accuracy_avg, accuracy_max,
        grade. The ``grade`` column holds the EyeLink flag ``GOOD``, ``FAIR``, ``POOR`` or
        ``ABORTED``, or null when the file carries none. Rows graded ``ABORTED`` carry null
        ``num_points``, ``accuracy_avg`` and ``accuracy_max``. A ``time`` column, if present,
        is stored as a ``polars.Duration`` column with microsecond precision.
        None by default, to be populated by I/O helpers (e.g. from_asc).
    schema: polars.type_aliases.SchemaDict
        Schema of the samples dataframe.
    columns: list[str]
        List of column names in the samples dataframe.

    Notes
    -----
    About using the arguments ``pixel_columns``, ``position_columns``, ``velocity_columns``,
    and ``acceleration_columns``:

    By passing a list of columns as any of these arguments, these columns will be merged into a
    single column with the corresponding name, e.g. using `pixel_columns` will merge the
    respective columns into the column `pixel`.

    The supported number of component columns with the expected order are:

    * zero columns: No nested component column will be created.
    * two columns: monocular data; expected order: x-component, y-component
    * four columns: binocular data; expected order: x-component left eye, y-component left eye,
        x-component right eye, y-component right eye,
    * six columns: binocular data with additional cyclopian data; expected order: x-component
        left eye, y-component left eye, x-component right eye, y-component right eye,
        x-component cyclopian eye, y-component cyclopian eye,


    Examples
    --------
    First let's create an example `DataFrame` with three columns:
    the timestamp ``t`` and ``x`` and ``y`` for the pixel position.

    >>> df = polars.from_dict(
    ...     data={'t': [1000, 1001, 1002], 'x': [0.1, 0.2, 0.3], 'y': [0.1, 0.2, 0.3]},
    ... )
    >>> df
    shape: (3, 3)
    ┌──────┬─────┬─────┐
    │ t    ┆ x   ┆ y   │
    │ ---  ┆ --- ┆ --- │
    │ i64  ┆ f64 ┆ f64 │
    ╞══════╪═════╪═════╡
    │ 1000 ┆ 0.1 ┆ 0.1 │
    │ 1001 ┆ 0.2 ┆ 0.2 │
    │ 1002 ┆ 0.3 ┆ 0.3 │
    └──────┴─────┴─────┘

    We can now initialize our ``Gaze`` by specifying the names of the pixel position
    columns, the timestamp column and the unit of the timestamps.

    >>> gaze = Gaze(samples=df, pixel_columns=['x', 'y'], time_column='t', time_unit='ms')
    >>> gaze
    shape: (3, 2)
    ┌──────────────┬────────────┐
    │ time         ┆ pixel      │
    │ ---          ┆ ---        │
    │ duration[μs] ┆ list[f64]  │
    ╞══════════════╪════════════╡
    │ 1s           ┆ [0.1, 0.1] │
    │ 1s 1ms       ┆ [0.2, 0.2] │
    │ 1s 2ms       ┆ [0.3, 0.3] │
    └──────────────┴────────────┘

    In case your data has no time column available, you can pass an
    :py:class:`~pymovements.Experiment` to create a time column with the correct sampling rate
    during initialization. The time column will be represented in millisecond units.

    >>> df_no_time = df.select(polars.exclude('t'))
    >>> df_no_time
    shape: (3, 2)
    ┌─────┬─────┐
    │ x   ┆ y   │
    │ --- ┆ --- │
    │ f64 ┆ f64 │
    ╞═════╪═════╡
    │ 0.1 ┆ 0.1 │
    │ 0.2 ┆ 0.2 │
    │ 0.3 ┆ 0.3 │
    └─────┴─────┘

    >>> experiment = Experiment(1024, 768, 38, 30, 60, 'center', sampling_rate=100)
    >>> gaze = Gaze(samples=df_no_time, experiment=experiment, pixel_columns=['x', 'y'])
    >>> gaze
    Experiment(screen=Screen(resolution=(1024, 768), size=(38, 30), distance_cm=60,
      origin='center'), eyetracker=EyeTracker(sampling_rate=100, left=None, right=None, model=None,
      version=None, vendor=None, mount=None))
    shape: (3, 2)
    ┌──────────────┬────────────┐
    │ time         ┆ pixel      │
    │ ---          ┆ ---        │
    │ duration[μs] ┆ list[f64]  │
    ╞══════════════╪════════════╡
    │ 0µs          ┆ [0.1, 0.1] │
    │ 10ms         ┆ [0.2, 0.2] │
    │ 20ms         ┆ [0.3, 0.3] │
    └──────────────┴────────────┘
    """

    samples: polars.DataFrame

    events: Events

    experiment: Experiment | None

    metadata: dict[str, Any] | None

    messages: polars.DataFrame | None

    trial_columns: list[str] | None

    n_components: int | None

    calibrations: polars.DataFrame | None

    validations: polars.DataFrame | None

    # Private leftover metadata from parsing (without calibrations/validations)
    _metadata: dict[str, Any] | None

    def __init__(
            self,
            samples: polars.DataFrame | None = None,
            experiment: Experiment | None = None,
            events: Events | None = None,
            *,
            metadata: dict[str, Any] | None = None,
            messages: polars.DataFrame | None = None,
            trial_columns: str | list[str] | None = None,
            calibrations: polars.DataFrame | None = None,
            validations: polars.DataFrame | None = None,
            time_column: str | None = None,
            time_unit: str | None = None,
            pixel_columns: list[str] | None = None,
            position_columns: list[str] | None = None,
            velocity_columns: list[str] | None = None,
            acceleration_columns: list[str] | None = None,
            distance_column: str | None = None,
            auto_column_detect: bool = False,
    ):
        if samples is None:
            samples = polars.DataFrame()
        else:
            samples = samples.clone()
        self.samples = samples

        # Set nan values to null.
        self.samples = self.samples.fill_nan(None)

        self.experiment = experiment

        self._init_columns(
            trial_columns=trial_columns,
            time_column=time_column,
            time_unit=time_unit,
            pixel_columns=pixel_columns,
            position_columns=position_columns,
            velocity_columns=velocity_columns,
            acceleration_columns=acceleration_columns,
            distance_column=distance_column,
            auto_column_detect=auto_column_detect,
        )

        if events is None:
            self.clear_events()
        else:
            self.events = events.clone()

        if metadata is None:
            self.metadata = {}
        else:
            self.metadata = metadata

        # Events derived from this gaze object share its source files.
        self.events.metadata = merge_sources(self.events.metadata, self.metadata)

        # The auxiliary frames' time column is migrated to Duration('us') before being stored,
        # consistent with the samples time column. Numeric values are interpreted as
        # milliseconds (the unit these frames are parsed in); an existing Duration is normalized
        # to microseconds. Frames without a time column are stored unchanged.
        _check_messages(messages)
        if messages is not None:
            self.messages = time_column_to_duration_us(messages)
        else:
            self.messages = None

        if calibrations is not None and 'time' in calibrations.columns:
            self.calibrations = time_column_to_duration_us(calibrations)
        elif calibrations is not None:
            self.calibrations = calibrations
        else:
            self.calibrations = None

        if validations is not None and 'time' in validations.columns:
            self.validations = time_column_to_duration_us(validations)
        elif validations is not None:
            self.validations = validations
        else:
            self.validations = None

        # Keep remaining parsed metadata privately if an I/O helper provides it.
        self._metadata = None

    def apply(
            self,
            function: str,
            **kwargs: Any,
    ) -> None:
        """Apply preprocessing method to Gaze.

        Parameters
        ----------
        function: str
            Name of the preprocessing function to apply.
        **kwargs: Any
            kwargs that will be forwarded when calling the preprocessing method.
        """
        if transforms.TransformLibrary.__contains__(function):
            self.transform(function, **kwargs)
        elif EventDetectionLibrary.__contains__(function):
            self.detect(function, **kwargs)
        else:
            raise ValueError(f"unsupported method '{function}'")

    @overload
    def split(
            self, by: str | Sequence[str] | None = None,
            *, as_dict: Literal[False], extend_metadata: bool = True,
    ) -> list[Gaze]:
        ...

    @overload
    def split(
            self, by: Sequence[str] | None = None,
            *, as_dict: Literal[True], extend_metadata: bool = True,
    ) -> dict[tuple[Any, ...], Gaze]:
        ...

    def split(
            self,
            by: str | Sequence[str] | None = None,
            *,
            as_dict: bool = False,
            extend_metadata: bool = True,
    ) -> list[Gaze] | dict[tuple[Any, ...], Gaze]:
        """Split a single Gaze object into multiple Gaze objects based on specified column(s).

        Parameters
        ----------
        by: str | Sequence[str] | None
            Column name(s) to split the DataFrame by. If a single string is provided,
            it will be used as a single column name. If a sequence is provided, the DataFrame
            will be split by unique combinations of values in all specified columns.
            If None, uses trial_columns. (default=None)
        as_dict: bool
            Return a dictionary instead of a list. The dictionary keys are tuples of the distinct
            group values that identify each group split. (default: False)
        extend_metadata: bool
            If ``True``, extend metadata dictionary of each split with its respective key/value
            pair. (default: ``True``)

        Returns
        -------
        list[Gaze] | dict[tuple[Any, ...], Gaze]
            A collection of new Gaze instances, each containing a partition of the
            original data with all metadata and configurations preserved.

        Notes
        -----
            The original gaze data and metadata are not modified; the method returns new
            Gaze objects.

        Examples
        --------
        First let's create a simple samples dataframe:

        >>> import numpy as np
        >>> import polars
        >>> import pymovements as pm
        >>> samples = polars.from_dict(
        ...     {'x': range(100), 'y': range(100), 'trial': np.repeat([1, 2, 3, 4, 5], 20)},
        ... )
        >>> samples
        shape: (100, 3)
        ┌─────┬─────┬───────┐
        │ x   ┆ y   ┆ trial │
        │ --- ┆ --- ┆ ---   │
        │ i64 ┆ i64 ┆ i64   │
        ╞═════╪═════╪═══════╡
        │ 0   ┆ 0   ┆ 1     │
        │ 1   ┆ 1   ┆ 1     │
        │ 2   ┆ 2   ┆ 1     │
        │ 3   ┆ 3   ┆ 1     │
        │ 4   ┆ 4   ┆ 1     │
        │ …   ┆ …   ┆ …     │
        │ 95  ┆ 95  ┆ 5     │
        │ 96  ┆ 96  ┆ 5     │
        │ 97  ┆ 97  ┆ 5     │
        │ 98  ┆ 98  ┆ 5     │
        │ 99  ┆ 99  ┆ 5     │
        └─────┴─────┴───────┘

        Then let's initialize our `Gaze` object:

        >>> gaze = pm.Gaze(samples=samples, pixel_columns=['x', 'y'], trial_columns='trial')
        >>> gaze
        shape: (100, 2)
        ┌───────┬───────────┐
        │ trial ┆ pixel     │
        │ ---   ┆ ---       │
        │ i64   ┆ list[i64] │
        ╞═══════╪═══════════╡
        │ 1     ┆ [0, 0]    │
        │ 1     ┆ [1, 1]    │
        │ 1     ┆ [2, 2]    │
        │ 1     ┆ [3, 3]    │
        │ 1     ┆ [4, 4]    │
        │ …     ┆ …         │
        │ 5     ┆ [95, 95]  │
        │ 5     ┆ [96, 96]  │
        │ 5     ┆ [97, 97]  │
        │ 5     ┆ [98, 98]  │
        │ 5     ┆ [99, 99]  │
        └───────┴───────────┘

        Now we can split the gaze by the 5 unique trial column values into 5 separate objects:

        >>> gazes = gaze.split(by='trial')
        >>> len(gazes)
        5

        Each gaze split only consists of a single trial:

        >>> for gaze_split in gazes:
        ...     print(gaze_split.samples['trial'].unique().to_list())
        [1]
        [2]
        [3]
        [4]
        [5]

        Per default, the ``Gaze.metadata`` field is extended with the key/value pairs
        from the split:

        >>> gazes = gaze.split(by='trial', extend_metadata=True)
        >>> for gaze_split in gazes:
        ...     print(gaze_split.metadata['trial'])
        1
        2
        3
        4
        5
        """
        # Use trial_columns if by is None
        if by is None:
            if self.trial_columns is None:
                raise TypeError("Either 'by' or 'Gaze.trial_columns' must be specified")
            by = self.trial_columns

        # Convert single string to list for consistent handling
        by = [by] if isinstance(by, str) else by

        if not self.samples.is_empty():
            # We use as_dict=True here to make sure to map samples to the correct events.
            grouped_samples = self.samples.partition_by(by=by, as_dict=True)
            sample_key_dtypes = [dtype.to_python() for dtype in self.samples[by].dtypes]
        else:
            grouped_samples = {}
            sample_key_dtypes = []

        if self.events:
            # We use as_dict=True here to make sure to map events to the correct samples.
            grouped_events = self.events.split(by=by, as_dict=True)
            events_key_dtypes = [dtype.to_python() for dtype in self.events.frame[by].dtypes]
        else:
            grouped_events = {}
            events_key_dtypes = []

        keys = sorted(
            set(grouped_samples.keys()) | set(grouped_events.keys()),
            key=_replace_nones_in_split_keys(sample_key_dtypes, events_key_dtypes),
        )

        gazes: dict[tuple[Any, ...], Gaze] = {}

        for key in keys:
            metadata_split: dict[str, Any] = (
                deepcopy(self.metadata) if self.metadata else {}
            )
            if extend_metadata:
                for by_id, column_name in enumerate(by):
                    metadata_split[column_name] = key[by_id]

            messages = self.messages.clone() if self.messages is not None else None
            calibrations = (
                self.calibrations.clone() if self.calibrations is not None else None
            )
            validations = (
                self.validations.clone() if self.validations is not None else None
            )

            gaze_split = Gaze(
                samples=grouped_samples.get(key, polars.DataFrame(schema=self.samples.schema)),
                events=grouped_events.get(key, None),
                experiment=self.experiment,
                trial_columns=self.trial_columns,
                metadata=metadata_split if (self.metadata is not None or extend_metadata) else None,
                messages=messages,
                calibrations=calibrations,
                validations=validations,
            )
            gaze_split.n_components = self.n_components
            gazes[key] = gaze_split

        if as_dict:
            return gazes
        return list(gazes.values())

    def transform(
            self,
            transform_method: str | Callable[..., polars.Expr],
            **kwargs: Any,
    ) -> None:
        """Apply transformation method.

        Parameters
        ----------
        transform_method: str | Callable[..., polars.Expr]
            The transformation method to be applied.
        **kwargs: Any
            Additional keyword arguments to be passed to the transformation method.

        Raises
        ------
        ColumnDtypeError
            If the transformation fails because an input column has a non-numeric dtype.
        AttributeError
            If an experiment is required but not set, or if no eye-to-screen distance is given.
        """
        # pylint: disable=too-many-branches
        if isinstance(transform_method, str):
            transform_method = transforms.TransformLibrary.get(transform_method)

        if transform_method.__name__ == 'downsample':
            downsample_factor = kwargs.pop('factor')
            self.samples = self.samples.select(
                transforms.downsample(
                    factor=downsample_factor, **kwargs,
                ),
            )

            # sampling rate
        elif transform_method.__name__ == 'resample':
            resample_rate = kwargs.pop('resampling_rate')

            if self.trial_columns is None:
                self.samples = transforms.resample(
                    samples=self.samples,
                    resampling_rate=resample_rate,
                    n_components=self.n_components,
                    **kwargs,
                )
            else:
                # Manipulate columns to exclude trial columns
                resample_columns = kwargs.pop('columns', 'all')

                if resample_columns == 'all':
                    resample_columns = self.samples.columns
                elif isinstance(resample_columns, str):
                    resample_columns = [resample_columns]

                if resample_columns is not None:
                    resample_columns = [
                        col for col in resample_columns if col not in self.trial_columns
                    ]

                self.samples = polars.concat(
                    [
                        transforms.resample(
                            samples=df,
                            resampling_rate=resample_rate,
                            n_components=self.n_components,
                            columns=resample_columns,
                            **kwargs,
                        )
                        for group, df in
                        self.samples.group_by(self.trial_columns, maintain_order=True)
                    ],
                )

                # forward fill trial columns
                self.samples = self.samples.with_columns(
                    polars.col(self.trial_columns).fill_null(strategy='forward'),
                )

            # set new sampling rate in experiment
            if self.experiment is not None:
                self.experiment.sampling_rate = resample_rate

        else:
            method_kwargs = inspect.getfullargspec(transform_method).kwonlyargs
            if 'origin' in method_kwargs and 'origin' not in kwargs:
                self._check_experiment()
                assert self.experiment is not None
                if self.experiment.screen.origin is not None:
                    kwargs['origin'] = self.experiment.screen.origin

            if 'screen_resolution' in method_kwargs and 'screen_resolution' not in kwargs:
                self._check_experiment()
                assert self.experiment is not None
                kwargs['screen_resolution'] = (
                    self.experiment.screen.width_px, self.experiment.screen.height_px,
                )

            if 'screen_size' in method_kwargs and 'screen_size' not in kwargs:
                self._check_experiment()
                assert self.experiment is not None
                kwargs['screen_size'] = (
                    self.experiment.screen.width_cm, self.experiment.screen.height_cm,
                )

            if 'distance' in method_kwargs and 'distance' not in kwargs:
                self._check_experiment()
                assert self.experiment is not None

                if 'distance' in self.samples.columns:
                    kwargs['distance'] = 'distance'

                    if self.experiment.screen.distance_cm:
                        warn(
                            "Both a distance column and experiment's "
                            'eye-to-screen distance are specified. '
                            'Using eye-to-screen distances from column '
                            "'distance' in the samples dataframe.",
                        )
                elif self.experiment.screen.distance_cm:
                    kwargs['distance'] = self.experiment.screen.distance_cm
                else:
                    raise AttributeError(
                        'Neither eye-to-screen distance is in the columns of the samples dataframe '
                        'nor experiment eye-to-screen distance is specified.',
                    )

            if 'sampling_rate' in method_kwargs and 'sampling_rate' not in kwargs:
                self._check_experiment()
                assert self.experiment is not None
                kwargs['sampling_rate'] = self.experiment.sampling_rate

            if 'n_components' in method_kwargs and 'n_components' not in kwargs:
                # If we are going to group by trials, but there are no rows, return early
                # without checking components to avoid raising on empty inputs.
                if self.trial_columns is not None and self.samples.is_empty():
                    return
                self._check_n_components()
                kwargs['n_components'] = self.n_components

            if transform_method.__name__ in {'pos2vel', 'pos2acc'}:
                if 'position' not in self.samples.columns and 'position_column' not in kwargs:
                    if 'pixel' in self.samples.columns:
                        raise polars.exceptions.ColumnNotFoundError(
                            "Neither is 'position' in the samples dataframe columns, "
                            'nor is a position column explicitly specified. '
                            "Since the samples dataframe has a 'pixel' column, consider running "
                            f'pix2deg() before {transform_method.__name__}(). If you want '
                            'to run transformations in pixel units, you can do so by using '
                            f"{transform_method.__name__}(position_column='pixel'). "
                            f'Available columns in samples dataframe are: {self.samples.columns}',
                        )
                    raise polars.exceptions.ColumnNotFoundError(
                        "Neither is 'position' in the samples dataframe columns, "
                        'nor is a position column explicitly specified. '
                        'You can specify the position column via: '
                        f'{transform_method.__name__}(position_column="your_position_column"). '
                        f'Available columns in samples dataframe are: {self.samples.columns}',
                    )

            if transform_method.__name__ in {'pix2deg'}:
                if 'pixel' not in self.samples.columns and 'pixel_column' not in kwargs:
                    raise polars.exceptions.ColumnNotFoundError(
                        "Neither is 'pixel' in the samples dataframe columns, "
                        'nor is a pixel column explicitly specified. '
                        'You can specify the pixel column via: '
                        f'{transform_method.__name__}(pixel_column="name_of_your_pixel_column"). '
                        f'Available columns in samples dataframe are: {self.samples.columns}',
                    )

            if transform_method.__name__ in {'deg2pix'}:
                if (
                    'position_column' in kwargs and
                    kwargs.get('position_column') not in self.samples.columns
                ):
                    raise polars.exceptions.ColumnNotFoundError(
                        f"The specified 'position_column' ({kwargs.get('position_column')}) "
                        'is not found in the samples dataframe columns. '
                        'You can specify the position column via: '
                        f'{transform_method.__name__}'
                        f'(position_column="name_of_your_position_column"). '
                        f'Available columns in samples dataframe are: {self.samples.columns}',
                    )

            if self.trial_columns is None or transform_method.__name__ in _ELEMENT_WISE_TRANSFORMS:
                # Element-wise transforms produce the same result grouped or ungrouped, so apply
                # them to the whole frame in a single pass instead of once per trial.
                self.samples = self._apply_transform(self.samples, transform_method, kwargs)
            else:
                # If samples are empty, grouping yields no groups – return without changes.
                if self.samples.is_empty():
                    return
                grouped_frames = [
                    self._apply_transform(df, transform_method, kwargs)
                    for _, df in self.samples.group_by(self.trial_columns, maintain_order=True)
                ]
                if not grouped_frames:
                    # No groups to transform (e.g., empty samples) - keep samples unchanged
                    return
                self.samples = polars.concat(grouped_frames)

    def _apply_transform(
            self,
            samples: polars.DataFrame,
            transform_method: Callable[..., polars.Expr],
            kwargs: dict[str, Any],
    ) -> polars.DataFrame:
        """Apply a transformation expression to samples with a helpful error on wrong dtypes.

        Polars raises generic errors like `arithmetic on string and numeric not allowed` if a
        transformation reads from a column with a non-numeric dtype. If one of the input columns of
        the transformation has such a dtype, the polars error is replaced by a
        :py:class:`~pymovements.exceptions.ColumnDtypeError`. All other errors are passed on.

        Parameters
        ----------
        samples: polars.DataFrame
            The samples to apply the transformation on.
        transform_method: Callable[..., polars.Expr]
            The transformation method to be applied.
        kwargs: dict[str, Any]
            Keyword arguments to be passed to the transformation method.

        Returns
        -------
        polars.DataFrame
            The samples with the transformation applied.

        Raises
        ------
        ColumnDtypeError
            If the transformation failed and one of its input columns has a non-numeric dtype.
        polars.exceptions.ComputeError
            If the transformation failed for any other reason.
        polars.exceptions.InvalidOperationError
            If the transformation failed for any other reason.
        polars.exceptions.SchemaError
            If the transformation failed for any other reason.
        """
        try:
            return samples.with_columns(transform_method(**kwargs))
        except (
                polars.exceptions.ComputeError,
                polars.exceptions.InvalidOperationError,
                polars.exceptions.SchemaError,
        ) as exception:
            parameters = inspect.signature(transform_method).parameters
            output_parameter = _TRANSFORM_OUTPUT_COLUMN_PARAMETERS.get(transform_method.__name__)
            for parameter_name in _TRANSFORM_INPUT_COLUMN_PARAMETERS:
                if parameter_name == output_parameter or parameter_name not in parameters:
                    continue
                column = kwargs.get(parameter_name, parameters[parameter_name].default)
                if not isinstance(column, str) or column not in samples.schema:
                    continue
                dtype = samples.schema[column]
                expected = _numeric_counterpart(dtype)
                if expected is not None:
                    raise ColumnDtypeError(
                        transform=transform_method.__name__,
                        column=column,
                        actual=str(dtype),
                        expected=str(expected),
                    ) from exception
            raise

    def clip(
            self,
            lower_bound: int | float | None,
            upper_bound: int | float | None,
            *,
            input_column: str,
            output_column: str,
            **kwargs: Any,
    ) -> None:
        """Clip gaze signal values.

        This method requires a properly initialized :py:attr:`~.Gaze.experiment` attribute.

        After success, the values in :py:attr:`~.Gaze.samples` are clipped.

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
        **kwargs: Any
            Additional keyword arguments to be passed to the
            :func:`~pymovements.transforms.clip()` method.

        Raises
        ------
        AttributeError
            If :py:attr:`~.Gaze.samples` is None, or if :py:attr:`~.Gaze.experiment` is None.
        """
        self.transform(
            'clip',
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            input_column=input_column,
            output_column=output_column,
            **kwargs,
        )

    def pix2deg(self) -> None:
        """Compute gaze positions in degrees of visual angle from pixel position coordinates.

        This method requires a properly initialized :py:attr:`~.Gaze.experiment` attribute.

        After success, :py:attr:`~.Gaze.samples` is extended by the resulting dva position columns.

        Raises
        ------
        AttributeError
            If :py:attr:`~.Gaze.samples` is None, or if :py:attr:`~.Gaze.experiment` is None.
        """
        self.transform('pix2deg')

    def deg2pix(
            self,
            pixel_origin: str = 'upper left',
            position_column: str = 'position',
            pixel_column: str = 'pixel',
    ) -> None:
        """Compute gaze positions in pixel position coordinates from degrees of visual angle.

        This method requires a properly initialized :py:attr:`~.Gaze.experiment` attribute.

        After success, :py:attr:`~.Gaze.samples` is extended by the resulting pixel position
        columns.

        Parameters
        ----------
        pixel_origin: str
            The desired location of the pixel origin. (default: 'upper left')
            Supported values: ``center``, ``upper left``.
        position_column: str
            The input position column name. (default: 'position')
        pixel_column: str
            The output pixel column name. (default: 'pixel')

        Raises
        ------
        AttributeError
            If :py:attr:`~.Gaze.samples` is None, or if :py:attr:`~.Gaze.experiment` is None.
        """
        self.transform(
            'deg2pix',
            pixel_origin=pixel_origin,
            position_column=position_column,
            pixel_column=pixel_column,
        )

    def pos2acc(
            self,
            *,
            degree: int = 2,
            window_length: int = 7,
            padding: str | float | int | None = 'nearest',
    ) -> None:
        """Compute gaze acceleration in dva/s^2 from dva position coordinates.

        This method requires a properly initialized :py:attr:`~.Gaze.experiment` attribute.

        After success, :py:attr:`~.Gaze.samples` is extended by the resulting acceleration
        columns.

        Parameters
        ----------
        degree: int
            The degree of the polynomial to use. (default: 2)
        window_length: int
            The window size to use in number of samples. (default: 7)
        padding: str | float | int | None
            The padding method to use. See ``savitzky_golay`` for details. (default: 'nearest')

        Raises
        ------
        AttributeError
            If :py:attr:`~.Gaze.samples` is None, or if :py:attr:`~.Gaze.experiment` is None.
        """
        self.transform('pos2acc', window_length=window_length, degree=degree, padding=padding)

    def pos2vel(
            self,
            method: str = 'fivepoint',
            **kwargs: int | float | str,
    ) -> None:
        """Compute gaze velocity in dva/s from dva position coordinates.

        This method requires a properly initialized :py:attr:`~.Gaze.experiment` attribute.

        After success, :py:attr:`~.Gaze.samples` is extended by the resulting velocity columns.

        Parameters
        ----------
        method: str
            Computation method. See :func:`~pymovements.transforms.pos2vel()` for details.
            (default: 'fivepoint')

        **kwargs: int | float | str
            Additional keyword arguments to be passed to the
            :func:`~pymovements.transforms.pos2vel()` method.

        Raises
        ------
        AttributeError
            If :py:attr:`~.Gaze.samples` is None, or if :py:attr:`~.Gaze.experiment` is None.
        """
        self.transform('pos2vel', method=method, **kwargs)

    def resample(
            self,
            resampling_rate: float,
            columns: str | list[str] = 'all',
            fill_null_strategy: str | None = 'interpolate_linear',
    ) -> None:
        """Resample :py:attr:`~.Gaze.samples` to a new sampling rate by timestamps in time column.

        :py:attr:`~.Gaze.samples` is resampled by upsampling or downsampling the data to the new
        sampling rate. Can also be used to achieve a constant sampling rate for inconsistent data.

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

        Examples
        --------
        Let's create an example Gaze of 1000Hz with a time column and a position column.
        Please note that time is always stored as a ``polars.Duration`` column in the Gaze,
        with numeric input interpreted according to ``time_unit``.

        >>> df = polars.DataFrame({
        ...     'time': [0, 1, 2, 3, 4],
        ...     'x': [1, 2, 3, 4, 5],
        ...     'y': [1, 2, 3, 4, 5],
        ... })
        >>> gaze = Gaze(samples=df, time_column='time', pixel_columns=['x', 'y'])
        >>> gaze.samples
        shape: (5, 2)
        ┌──────────────┬───────────┐
        │ time         ┆ pixel     │
        │ ---          ┆ ---       │
        │ duration[μs] ┆ list[i64] │
        ╞══════════════╪═══════════╡
        │ 0µs          ┆ [1, 1]    │
        │ 1ms          ┆ [2, 2]    │
        │ 2ms          ┆ [3, 3]    │
        │ 3ms          ┆ [4, 4]    │
        │ 4ms          ┆ [5, 5]    │
        └──────────────┴───────────┘

        We can now upsample the Gaze to 2000Hz by interpolating the values in
        the pixel column.

        >>> gaze.resample(
        ...     resampling_rate=2000,
        ...     fill_null_strategy='interpolate_linear',
        ...     columns=['pixel'],
        ... )
        >>> gaze.samples
        shape: (9, 2)
        ┌──────────────┬────────────┐
        │ time         ┆ pixel      │
        │ ---          ┆ ---        │
        │ duration[μs] ┆ list[f64]  │
        ╞══════════════╪════════════╡
        │ 0µs          ┆ [1.0, 1.0] │
        │ 500µs        ┆ [1.5, 1.5] │
        │ 1ms          ┆ [2.0, 2.0] │
        │ 1500µs       ┆ [2.5, 2.5] │
        │ 2ms          ┆ [3.0, 3.0] │
        │ 2500µs       ┆ [3.5, 3.5] │
        │ 3ms          ┆ [4.0, 4.0] │
        │ 3500µs       ┆ [4.5, 4.5] │
        │ 4ms          ┆ [5.0, 5.0] │
        └──────────────┴────────────┘

        Downsample the Gaze to 500Hz results in the following DataFrame.

        >>> gaze.resample(resampling_rate=500)
        >>> gaze.samples
        shape: (3, 2)
        ┌──────────────┬────────────┐
        │ time         ┆ pixel      │
        │ ---          ┆ ---        │
        │ duration[μs] ┆ list[f64]  │
        ╞══════════════╪════════════╡
        │ 0µs          ┆ [1.0, 1.0] │
        │ 2ms          ┆ [3.0, 3.0] │
        │ 4ms          ┆ [5.0, 5.0] │
        └──────────────┴────────────┘
        """
        self.transform(
            'resample',
            resampling_rate=resampling_rate,
            columns=columns,
            fill_null_strategy=fill_null_strategy,
        )

    def smooth(
            self,
            method: str = 'savitzky_golay',
            window_length: int = 7,
            degree: int = 2,
            column: str = 'position',
            padding: str | float | int | None = 'nearest',
            **kwargs: int | float | str,
    ) -> None:
        """Smooth column values in :py:attr:`~.Gaze.samples`.

        Parameters
        ----------
        method: str
            The method to use for smoothing. Choose from ``savitzky_golay``, ``moving_average``,
            ``exponential_moving_average``.
            See :func:`~pymovements.transforms.smooth()` for details.
            (default: 'savitzky_golay')
        window_length: int
            Window size in number of samples. For ``moving_average`` this is the number of samples
            used to calculate the mean. For ``savitzky_golay`` this is the window size in samples
            for the polynomial fit. For ``exponential_moving_average`` this is the span parameter
            in samples. (default: 7)
        degree: int
            The degree of the polynomial to use. This has only an effect if using
            ``savitzky_golay`` as smoothing method. `degree` must be less than `window_length`.
            (default: 2)
        column: str
            The input column name to which the smoothing is applied. (default: 'position')
        padding: str | float | int | None
            Must be either ``None``, a scalar or one of the strings
            ``mirror``, ``nearest`` or ``wrap``.
            This determines the type of extension to use for the padded signal to
            which the filter is applied.
            When passing ``None``, no extension padding is used.
            When passing a scalar value, sample series will be padded using the passed value, in
            the same unit as ``column``.
            See :func:`~pymovements.transforms.smooth()` for details on the padding methods.
            (default: 'nearest')
        **kwargs: int | float | str
            Additional keyword arguments to be passed to the
            :func:`~pymovements.transforms.smooth()` method.
        """
        self.transform(
            'smooth',
            column=column,
            method=method,
            degree=degree,
            window_length=window_length,
            padding=padding,
            **kwargs,
        )

    def nullify_event_samples(
            self,
            name: str,
            *,
            padding: float | tuple[float, float] = (25, 25),
    ) -> None:
        """Set gaze sample values to null during detected events.

        This method nullifies gaze data columns (e.g. pixel, position, velocity,
        acceleration) for all samples that fall within the time intervals of
        detected events of the specified type. This is useful for removing artifact
        data during events such as blinks, where gaze samples are unreliable.

        The samples of an event are those with ``onset <= time < onset + duration``. With a
        sampling rate, from the events metadata first and the experiment second, the end moves
        half a sampling interval early, as described in
        :py:func:`~pymovements.transforms.events2segmentation`.

        Parameters
        ----------
        name : str
            The name of the event type whose samples should be set to null
            (e.g. ``'blink'``). Must match an event name in :py:attr:`~.Gaze.events`.
        padding : float | tuple[float, float]
            Padding to extend each event interval, in the same units as the time
            column. If a single float, the same padding is applied symmetrically
            before and after each event. If a tuple ``(before, after)``, ``before``
            is subtracted from the onset and ``after`` is added to the end of the event.
            Both values must be non-negative. Default is ``(25, 25)``.

        Raises
        ------
        AttributeError
            If :py:attr:`~.Gaze.events` is ``None``.
        ValueError
            If no events with the specified ``name`` are found.

        Examples
        --------
        >>> import polars
        >>> import pymovements as pm
        >>>
        >>> gaze = pm.Gaze(
        ...     samples=polars.DataFrame({
        ...         'time': polars.Series(range(6), dtype=polars.Int64),
        ...         'pixel': [[1.0, 2.0]] * 6,
        ...     }),
        ...     events=pm.Events(name='blink', onsets=[2], durations=[2]),
        ... )
        >>> gaze.nullify_event_samples('blink', padding=0)
        >>> gaze.samples['pixel'].to_list()
        [[1.0, 2.0], [1.0, 2.0], None, None, [1.0, 2.0], [1.0, 2.0]]
        """
        events = self._require_events()
        has_matching = events.frame.filter(polars.col('name') == name).height > 0

        if not has_matching:
            raise ValueError(
                f"No events with name '{name}' found in events.",
            )

        mask_expr = transforms.events2segmentation(
            events.frame,
            name=name,
            time_column='time',
            trial_columns=self.trial_columns,
            padding=padding,
            sampling_rate=resolve_sampling_rate(events, self.experiment),
        )

        # Determine columns to preserve (time + trial columns)
        preserve_columns = {'time'}
        if self.trial_columns is not None:
            preserve_columns.update(self.trial_columns)

        # Nullify all non-preserved columns where the event mask is True
        null_columns = [
            col for col in self.samples.columns if col not in preserve_columns
        ]

        self.samples = self.samples.with_columns(mask_expr)

        self.samples = self.samples.with_columns([
            polars.when(polars.col(name)).then(None).otherwise(polars.col(col)).alias(col)
            for col in null_columns
        ])

        self.samples = self.samples.drop(name)

    def clear_events(self) -> None:
        """Clear event DataFrame.

        Unlike assigning a bare :py:class:`~pymovements.Events` instance, this preserves
        :py:attr:`~.Gaze.trial_columns` in the emptied event DataFrame, with dtypes taken
        from :py:attr:`~.Gaze.samples`, so that subsequent per-trial event detection via
        :py:meth:`~.Gaze.detect` keeps working.

        Examples
        --------
        >>> import polars as pl
        >>> from pymovements import Events, Gaze
        >>> gaze = Gaze(
        ...     samples=pl.DataFrame({'x': [0.1, 0.2], 'y': [0.3, 0.4], 'trial': [1, 2]}),
        ...     pixel_columns=['x', 'y'],
        ...     trial_columns=['trial'],
        ...     events=Events(name='fixation', onsets=[0], durations=[1], trials=[1]),
        ... )
        >>> gaze.clear_events()
        >>> gaze.events.frame.is_empty()
        True
        >>> gaze.events.frame.columns
        ['trial', 'onset', 'duration', 'name']
        >>> gaze.events.frame.schema['trial']
        Int64
        """
        if self.trial_columns is None:
            self.events = Events()
        else:  # Ensure that trial columns with correct dtype are present in event dataframe.
            self.events = Events(
                data=polars.DataFrame(
                    schema={
                        column: self.samples.schema[column] for column in self.trial_columns
                    },
                ),
                trial_columns=self.trial_columns,
            )

    def detect(
            self,
            method: Callable[..., Events] | str,
            *,
            eye: str = 'auto',
            clear: bool = False,
            **kwargs: Any,
    ) -> None:
        """Detect events by applying a specific event detection method.

        A method that takes a ``sampling_rate`` keyword receives the sampling rate of the
        experiment unless ``sampling_rate`` is passed in ``kwargs``, where ``None`` counts as
        not passed. The entries of the detected events, the sampling rate and the offset
        convention, are carried into the metadata of :py:attr:`~.Gaze.events`.

        Parameters
        ----------
        method: Callable[..., Events] | str
            The event detection method to be applied. A method that accepts an ``events``
            argument must neither mutate nor return it. With trial columns, it receives only the
            events of the current trial. As in :py:meth:`~.Gaze.split`, samples with a null
            trial receive events with a null trial.
        eye: str
            Select which eye to choose. Valid options are ``auto``, ``left``, ``right`` or ``None``.
            If ``auto`` is passed, eye is inferred in the order ``['right', 'left', 'eye']`` from
            the available columns in :py:attr:`~.Gaze.samples`. (default: 'auto')
        clear: bool
            If ``True``, event DataFrame will be overwritten with a new DataFrame instead of being
            merged into the existing one. (default: False)
        **kwargs: Any
            Additional keyword arguments to be passed to the event detection method.

        Raises
        ------
        ValueError
            If the method takes ``sampling_rate`` and neither ``kwargs`` nor the experiment
            provide one. If the sampling rate or the offset convention of the detected events
            differs from the entry already stored in :py:attr:`~.Gaze.events`, or if the
            existing events carry an offset column without a convention entry, unless ``clear``
            is ``True``.
        polars.exceptions.ColumnNotFoundError
            If the events lack any of the trial columns.
        polars.exceptions.SchemaError
            If a trial column has dtypes in samples and events that are not compatible, or values
            in samples that do not fit its dtype in events.
        """
        if isinstance(method, str):
            method = EventDetectionLibrary.get(method)

        method_argspec = inspect.getfullargspec(method)
        method_args = method_argspec.args + method_argspec.kwonlyargs

        # The sampling rate is resolved before the events are cleared, so a missing rate
        # leaves the existing events as they are.
        if 'sampling_rate' in method_args and kwargs.get('sampling_rate') is None:
            if self.experiment is None or self.experiment.sampling_rate is None:
                raise ValueError(
                    f"{getattr(method, '__name__', method)} requires a sampling_rate, but the "
                    'gaze has no experiment sampling rate. Pass Experiment(sampling_rate=...) '
                    'to the gaze or sampling_rate= to detect().',
                )
            kwargs['sampling_rate'] = self.experiment.sampling_rate

        if self.events is None or clear:
            self.clear_events()

        # Events detected from this gaze object share its source files. This also covers
        # events containers replaced after construction, e.g. by Dataset.clear_events().
        # Merging after method resolution keeps detect free of side effects when the
        # method name is invalid.
        self.events.metadata = merge_sources(self.events.metadata, self.metadata)

        if self.n_components is not None:
            eye_components = self._infer_eye_components(eye)
        else:
            eye_components = None

        if self.trial_columns is None:
            method_kwargs = self._fill_event_detection_kwargs(
                method,
                method_args=method_args,
                samples=self.samples,
                events=self.events,
                eye_components=eye_components,
                **kwargs,
            )

            new_events = method(**method_kwargs)
            _carry_detected_entries(self.events, new_events)

            if len(new_events) == 0:
                warn(
                    f"{getattr(method, '__name__', method)}: No events were detected.",
                    UserWarning,
                    stacklevel=2,
                )

            self.events.frame = polars.concat(
                [self.events.frame, new_events.frame],
                how='diagonal_relaxed',
            )
        else:
            grouped_samples = self.samples.partition_by(
                self.trial_columns, maintain_order=True, include_key=True, as_dict=True,
            )

            missing_trial_columns = [
                trial_column for trial_column in self.trial_columns
                if trial_column not in self.events.frame.columns
            ]
            if missing_trial_columns:
                raise polars.exceptions.ColumnNotFoundError(
                    f'trial columns {missing_trial_columns} missing from events, '
                    f'available columns: {self.events.frame.columns}',
                )

            # Trials are matched to their events by key value, and the new events are
            # concatenated to the existing ones. Keys of incompatible dtypes cannot be matched or
            # concatenated.
            for trial_column in self.trial_columns:
                samples_dtype = self.samples.schema[trial_column]
                events_dtype = self.events.frame.schema[trial_column]
                if not _is_compatible_trial_dtype(samples_dtype, events_dtype):
                    raise polars.exceptions.SchemaError(
                        f"trial column '{trial_column}' has dtype {samples_dtype} in samples "
                        f'but {events_dtype} in events, which are not compatible',
                    )
                # Compatible dtypes can still differ in range, for example Int64 and UInt8.
                try:
                    self.samples.get_column(trial_column).unique().cast(events_dtype)
                except polars.exceptions.InvalidOperationError as exception:
                    raise polars.exceptions.SchemaError(
                        f"trial column '{trial_column}' has values in samples that do not fit "
                        f'its dtype {events_dtype} in events',
                    ) from exception

            # Only detectors that accept an ``events`` argument look at previously detected
            # events. For these, one partition of the events frame serves every trial, and
            # trials without events share one empty Events.
            needs_events = 'events' in method_args
            events_by_trial = (
                self.events.frame.partition_by(
                    self.trial_columns, maintain_order=True, include_key=True, as_dict=True,
                )
                if needs_events
                else {}
            )
            empty_events = (
                Events._rebuild(  # pylint: disable=protected-access
                    self.events.frame.clear(),
                    trial_columns=self.events.trial_columns,
                    metadata=self.events.metadata,
                )
                if needs_events
                else self.events
            )

            new_events_grouped: list[polars.DataFrame] = []

            for group_identifier, group_gaze in grouped_samples.items():
                if not needs_events:
                    group_events = self.events
                elif group_identifier in events_by_trial:
                    group_events = Events._rebuild(  # pylint: disable=protected-access
                        events_by_trial[group_identifier],
                        trial_columns=self.events.trial_columns,
                        metadata=self.events.metadata,
                    )
                else:
                    group_events = empty_events

                method_kwargs = self._fill_event_detection_kwargs(
                    method,
                    method_args=method_args,
                    samples=group_gaze,
                    events=group_events,
                    eye_components=eye_components,
                    **kwargs,
                )

                new_events = method(**method_kwargs)
                _carry_detected_entries(self.events, new_events)
                # add group identifiers as new columns
                new_events.add_trial_column(self.trial_columns, group_identifier)

                new_events_grouped.append(new_events.frame)

            if not new_events_grouped or any(len(df) == 0 for df in new_events_grouped):
                warn(
                    f"{getattr(method, '__name__', method)}: No events were detected.",
                    UserWarning,
                    stacklevel=2,
                )

            # The new events carry the trial keys in their own dtypes. Cast them to the dtypes
            # of the existing events so that the concatenation does not fail.
            trial_dtypes = {
                trial_column: self.events.frame.schema[trial_column]
                for trial_column in self.trial_columns
            }
            self.events.frame = polars.concat(
                [
                    self.events.frame,
                    *(frame.cast(trial_dtypes) for frame in new_events_grouped),
                ],
                how='diagonal',
            )

    def drop_event_properties(
            self,
            event_properties: str | list[str],
    ) -> None:
        """Remove event properties from the event dataframe.

        Parameters
        ----------
        event_properties: str | list[str]
            The event properties to remove.

        Raises
        ------
        ValueError
            If ``event_properties`` do not exist in the event dataframe
            or it is not allowed to remove them
        """
        self.events.drop(event_properties)

    def compute_event_properties(
            self,
            event_properties: str | tuple[str, dict[str, Any]]
            | list[str | tuple[str, dict[str, Any]]],
            name: str | None = None,
    ) -> None:
        """Calculate event properties for given events.

        The calculated event properties are added as columns to
        :py:attr:`~pymovements.Gaze.events`. Each property is an event measure
        (:ref:`event-measures`), computed from the columns of the events frame, or a sample
        measure (:ref:`sample-measures`), computed from the samples of each event. A name found
        in both registries resolves to the event measure. The event measures run first, so a
        recomputed ``duration`` is the one the sample measures select by.

        A sample measure selects the samples in the half-open interval from the onset to
        ``onset + duration``. With a sampling rate the interval ends half a sampling interval
        early, so a sample that arrives slightly early stays out of the preceding event. Events
        with a ``null`` or ``0`` duration keep their rows with null properties.

        A measure that accepts ``sampling_rate`` receives the rate of the events when the
        keyword arguments give none: the ``sampling_rate`` entry of
        :py:attr:`~pymovements.Events.metadata` first, the experiment second. The same rate sets
        the tolerance of the sample selection. The column written by the ``offset`` measure
        gets its convention entry, ``metadata[<column>] = {'inclusive': ...}``, with the
        ``inclusive`` value used. The ``duration`` measure reads the convention of the
        ``offset`` column from its entry when the keyword arguments give no
        ``offsets_inclusive``, so a bare ``'duration'`` recomputes the durations of a frame with
        a declared ``offset`` column.

        A property whose column already exists overwrites it with a warning. For the ``offset``
        measure the entry is rewritten as well. With ``name``, only the matching events are
        computed, and the other events keep their existing value, or get null in a new column.

        Parameters
        ----------
        event_properties: str | tuple[str, dict[str, Any]] | list[str | tuple[str, dict[str, Any]]]
            The event properties to compute, each a measure name or a tuple of a name and its
            keyword arguments.
        name: str | None
            Process only events that match the name. (default: None)

        Raises
        ------
        UnknownMeasure
            If ``event_properties`` includes an unknown measure. See :ref:`sample-measures` and
            :ref:`event-measures` for an overview of supported measures.
        TypeError
            If an event measure is called without one of its required keyword arguments.
        ValueError
            If an event measure needs a sampling rate and neither the keyword arguments, the
            events metadata nor the experiment give one, if the ``duration`` measure finds no
            ``offset`` column or no convention for it, if ``offsets_inclusive`` differs from the
            ``offset`` entry or from an earlier ``offset`` measure, if an ``offset`` entry is not a
            dict with a bool ``inclusive`` value, or if ``name`` restricts the ``offset`` measure
            to some events while the existing column carries another convention or none.
        """
        if len(self.events) == 0:
            warn(
                'No events available to compute event properties. '
                'Did you forget to use detect()?',
            )

        identifiers = self.trial_columns if self.trial_columns is not None else []
        sampling_rate = resolve_sampling_rate(self.events, self.experiment)

        measures = self._resolve_duration_conventions(measures_with_kwargs(event_properties))
        event_measures = [measure for measure in measures if measure[0] in EVENT_MEASURES]
        sample_measures = [measure for measure in measures if measure[0] not in EVENT_MEASURES]
        # Building the processors checks every measure before any column is written.
        event_processor = (
            EventProcessor(event_measures, sampling_rate=sampling_rate) if event_measures else None
        )
        sample_processor = (
            EventSamplesProcessor(sample_measures, sampling_rate=sampling_rate)
            if sample_measures else None
        )
        event_columns = [
            measure.meta.output_name()
            for measure in (event_processor.measures if event_processor is not None else [])
        ]
        sample_columns = [
            measure.meta.output_name()
            for measure in (sample_processor.measures if sample_processor is not None else [])
        ]

        # An offset column holds one convention, so the offset measure under name requires the
        # existing column to be declared with the requested one.
        entries = {}
        for (measure_name, measure_kwargs), column in zip(event_measures, event_columns):
            if measure_name != 'offset':
                continue
            if name is not None and column in self.events.columns:
                # The constructor refuses undeclared offsets, this guard covers a frame
                # assigned directly.
                declared, _ = _resolve_offset_convention(
                    None, metadata=self.events.metadata, columns=self.events.columns,
                    column=column,
                )
                if declared != measure_kwargs['inclusive']:
                    existing = (
                        f"metadata['{column}'] = {{'inclusive': {declared}}}"
                        if declared is not None
                        else f"the existing '{column}' column is undeclared"
                    )
                    raise ValueError(
                        f"{existing}, but inclusive={measure_kwargs['inclusive']!r} is "
                        f'requested for the {name!r} events only, which would mix '
                        f"conventions in one column. Drop name to recompute '{column}' for "
                        'every event.',
                    )
            entries[column] = {'inclusive': measure_kwargs['inclusive']}

        overwrite_columns = [
            column for column in (*event_columns, *sample_columns)
            if column in self.events.columns
        ]
        if overwrite_columns:
            warn(
                'The following columns already exist in event and will be overwritten: '
                f'{overwrite_columns}',
            )

        mask = polars.col('name').str.contains(f'^{name}$') if name is not None else None
        # The event measures are written first, so a recomputed duration is the one the sample
        # measures select by. Their convention entries land with their columns.
        if event_processor is not None:
            selected = self.events.frame if mask is None else self.events.frame.filter(mask)
            self._write_event_properties(event_processor.process(selected), mask)
            self.events.metadata.update(entries)
        if sample_processor is not None:
            results = sample_processor.process(
                self.events.frame, self.samples, identifiers=identifiers, name=name,
            )
            self._write_event_properties(results.select(sample_columns), mask)

    def _resolve_duration_conventions(
            self,
            measures: list[tuple[str, dict[str, Any]]],
    ) -> list[tuple[str, dict[str, Any]]]:
        """Return the measures with the convention of each ``duration`` measure resolved.

        The measures apply in the given order, so a ``duration`` measure reads the ``offset``
        column as an earlier ``offset`` measure in the same call leaves it, else as the frame
        holds it. Its convention comes from ``offsets_inclusive`` when given, else from the
        ``inclusive`` value of that earlier measure or from the ``offset`` entry of the events
        metadata, as on the :py:class:`~pymovements.Events` constructor.

        Parameters
        ----------
        measures: list[tuple[str, dict[str, Any]]]
            The measures with their keyword arguments, in the order they apply.

        Returns
        -------
        list[tuple[str, dict[str, Any]]]
            The measures, with ``offsets_inclusive`` set on every ``duration`` measure.

        Raises
        ------
        ValueError
            If a ``duration`` measure finds no ``offset`` column, if neither the keyword, an
            earlier ``offset`` measure nor the entry declares its convention, or if the keyword
            differs from the earlier measure or from the entry.
        """
        columns = self.events.columns
        earlier_inclusive: bool | None = None
        resolved = []
        for measure_name, measure_kwargs in measures:
            if measure_name == 'offset' and 'inclusive' in measure_kwargs:
                columns = ['offset']
                earlier_inclusive = measure_kwargs['inclusive']
            elif measure_name == 'duration':
                if 'offset' not in columns:
                    raise ValueError(
                        "the 'duration' measure derives the duration from the 'offset' column, "
                        'which the events frame does not have.',
                    )
                inclusive = measure_kwargs.get('offsets_inclusive')
                if earlier_inclusive is not None:
                    if inclusive is not None and inclusive != earlier_inclusive:
                        raise ValueError(
                            f'offsets_inclusive={inclusive} differs from '
                            f'inclusive={earlier_inclusive} of the offset measure earlier in '
                            'this call. Match the two or drop the keyword.',
                        )
                    inclusive = earlier_inclusive
                else:
                    inclusive, _ = _resolve_offset_convention(
                        inclusive, metadata=self.events.metadata, columns=columns,
                    )
                if inclusive is None:
                    raise ValueError(
                        "the convention of the 'offset' column is undeclared. Pass "
                        "offsets_inclusive or set metadata['offset'] = {'inclusive': ...}.",
                    )
                measure_kwargs = {**measure_kwargs, 'offsets_inclusive': inclusive}
            resolved.append((measure_name, measure_kwargs))
        return resolved

    def _write_event_properties(
            self,
            results: polars.DataFrame,
            mask: polars.Expr | None,
    ) -> None:
        """Write the columns of ``results`` into the events frame, row by row.

        ``results`` holds one row per event that ``mask`` selects, in the order of the events
        frame. Rows outside the mask keep their existing value, or get null in a new column.

        Parameters
        ----------
        results: polars.DataFrame
            The computed columns, one row per selected event.
        mask: polars.Expr | None
            The expression selecting the events, or ``None`` for every event.
        """
        frame = self.events.frame
        if mask is None:
            self.events.frame = frame.with_columns(results.get_columns())
            return

        row = '__pymovements_row'
        new = {column: f'__pymovements_new_{column}' for column in results.columns}
        added_columns = [column for column in new if column not in frame.columns]
        indexed = frame.with_row_index(row)
        results = results.rename(new).with_columns(indexed.filter(mask)[row])
        self.events.frame = (
            indexed
            .join(results, on=row, how='left')
            .sort(row)
            .with_columns(
                polars.when(mask)
                .then(polars.col(new_column))
                .otherwise(polars.col(column) if column in frame.columns else None)
                .alias(column)
                for column, new_column in new.items()
            )
            .select(*frame.columns, *added_columns)
        )

    def measure_samples(
            self,
            method: str | Callable[..., polars.Expr],
            **kwargs: Any,
    ) -> polars.DataFrame:
        """Calculate eye movement measure on :py:attr:`~.Gaze.samples`.

        If :py:class:``Gaze`` has :py:attr:``trial_columns``, measures will be grouped by
        trials. The result then holds one row per trial, with the trial columns first.

        Parameters
        ----------
        method: str | Callable[..., polars.Expr]
            Measure to be calculated. With trial columns, its expression runs per trial and
            should aggregate to one value.
        **kwargs: Any
            Keyword arguments to be passed to the respective measure function.

        Returns
        -------
        polars.DataFrame
            Measure results.

        Examples
        --------
        Let's initialize an example Gaze first:
        >>> gaze = Gaze(
        ...     samples=polars.DataFrame({
        ...         'pixel': [[312, 448], [317, 405], [None, 399], [320, None], [None, None]],
        ...     }),
        ... )

        You can calculate measures, for example the null ratio like this:
        >>> gaze.measure_samples('null_ratio', column='pixel')
        shape: (1, 1)
        ┌────────────┐
        │ null_ratio │
        │ ---        │
        │ f64        │
        ╞════════════╡
        │ 0.6        │
        └────────────┘
        """
        if isinstance(method, str):
            method = SampleMeasureLibrary.get(method)

        # Automatically infer optional method arguments from experiment.
        method_args = (
            inspect.getfullargspec(method).args
            + inspect.getfullargspec(method).kwonlyargs
        )

        if 'column_dtype' in method_args and 'column_dtype' not in kwargs:
            kwargs['column_dtype'] = self.samples[kwargs['column']].dtype
        if 'time_column' in method_args and 'time_column' not in kwargs:
            kwargs['time_column'] = 'time'
        if 'sampling_rate' in method_args and 'sampling_rate' not in kwargs:
            if self.experiment and self.experiment.sampling_rate is not None:
                kwargs['sampling_rate'] = self.experiment.sampling_rate

        time_col = kwargs.get('time_column', 'time')
        samples = self.samples
        if time_col in samples.columns and isinstance(samples.schema[time_col], polars.Duration):
            samples = samples.with_columns(
                duration_to_ms(polars.col(time_col)).alias(time_col),
            )

        if self.trial_columns is None:
            return samples.select(method(**kwargs))

        # Evaluate the measure once per trial group in a single aggregation.
        return samples.group_by(self.trial_columns, maintain_order=True).agg(method(**kwargs))

    def measure_events_ratio(
        self,
        name: str,
        time_column: str = 'time',
        *,
        sampling_rate: float | None = None,
        onset_column: str | None = None,
        offset_column: str | None = None,
        trial_columns: list[str] | None = None,
        onset: str | polars.Expr = 'onset',
        duration: str | polars.Expr = 'duration',
    ) -> polars.Expr:
        r"""Calculate ratio of time associated with specific events.

        This method computes the ratio of time that is associated with events
        having a specific name. It calculates the ratio from the event durations.
        Overlapping intervals ``[onset, onset + duration)`` of events with the matching ``name``
        are merged before their durations are summed, so each time point is counted only once
        and the resulting ratio never exceeds 1.0. Events with a ``null`` duration contribute
        nothing.

        The ratio is calculated as:

        .. math::
            \frac{\sum_{i=1}^{m} d_i}{t_{\mathrm{max}} - t_{\mathrm{min}} + \Delta t}

        where the sum runs over the durations :math:`d_i` of the :math:`m` merged
        (non-overlapping) intervals and :math:`\Delta t = 1000 / f_s`, since the samples span
        one sampling interval past the last one. If no sampling rate is available (neither
        passed as `sampling_rate` nor via the experiment), :math:`\Delta t` is
        estimated as the mode of the sample time differences.

        Parameters
        ----------
        name: str
            Name of events to include in the ratio calculation.
        time_column: str
            Name of the timestamp column in the samples data. (default: 'time')
        sampling_rate: float | None
            Sampling rate of the gaze data in Hz. If not provided, it will be
            taken from the experiment if available.
        onset_column: str | None
            Name of the column containing event onset times. (default: None)

            .. deprecated:: v0.29.0
                Please use ``onset`` instead.
                This argument will be removed in v0.34.0.
        offset_column: str | None
            Name of the column containing inclusive event offset times. If given, each event
            lasts ``offset - onset + Δt``. (default: None)

            .. deprecated:: v0.29.0
                Please use ``duration`` instead.
                This argument will be removed in v0.34.0.
        trial_columns: list[str] | None
            Names of the columns identifying trials to use for grouping the ratio
            calculation. Defaults to :py:attr:`~.Gaze.trial_columns`. Pass an empty
            list ``[]`` to compute a single session-level ratio without any trial
            grouping. (default: the gaze's ``trial_columns``)
        onset: str | polars.Expr
            The event onset, as a column name or an expression. (default: 'onset')
        duration: str | polars.Expr
            The event duration, as a column name or an expression. (default: 'duration')

        Returns
        -------
        polars.Expr
            A Polars expression that calculates the event ratio. Use with select(),
            with_columns(), or group_by().agg() for per-trial ratios.

        Examples
        --------
        Session-level ratio:

        >>> import polars
        >>> import pymovements as pm
        >>> gaze = pm.Gaze(
        ...     samples=polars.DataFrame({
        ...         'time': [0, 1, 2, 3],
        ...         'pixel': [[0, 0], [1, 1], [2, 2], [3, 3]],
        ...     }),
        ...     events=pm.Events(
        ...         name=['blink'],
        ...         onsets=[1],
        ...         durations=[3],
        ...     ),
        ... )
        >>> gaze.samples.select(gaze.measure_events_ratio('blink'))
        shape: (1, 1)
        ┌───────────────────┐
        │ event_ratio_blink │
        │ ---               │
        │ f64               │
        ╞═══════════════════╡
        │ 0.75              │
        └───────────────────┘

        By default, the ratio is grouped by the gaze's ``trial_columns``:

        >>> gaze = pm.Gaze(
        ...     samples=polars.DataFrame({
        ...         'time': [0, 1, 2, 3],
        ...         'trial': [1, 1, 2, 2],
        ...         'pixel': [[0, 0], [1, 1], [2, 2], [3, 3]],
        ...     }),
        ...     events=pm.Events(
        ...         data=polars.DataFrame({
        ...             'name': ['blink'],
        ...             'onset': [1],
        ...             'duration': [2],
        ...             'trial': [1],
        ...         }),
        ...     ),
        ...     trial_columns=['trial'],
        ... )
        >>> gaze.samples.group_by('trial', maintain_order=True).agg(
        ...     gaze.measure_events_ratio('blink').first(),
        ... )
        shape: (2, 2)
        ┌───────┬───────────────────┐
        │ trial ┆ event_ratio_blink │
        │ ---   ┆ ---               │
        │ i64   ┆ f64               │
        ╞═══════╪═══════════════════╡
        │ 1     ┆ 1.0               │
        │ 2     ┆ 0.0               │
        └───────┴───────────────────┘

        Pass ``trial_columns=[]`` to ignore the gaze's ``trial_columns`` and
        compute a single session-level scalar:

        >>> gaze.samples.select(gaze.measure_events_ratio('blink', trial_columns=[])).item()
        0.5

        Pass custom ``trial_columns`` to override the gaze's ``trial_columns``:

        >>> gaze.samples.group_by('trial', maintain_order=True).agg(
        ...     gaze.measure_events_ratio('blink', trial_columns=['trial']).first(),
        ... )
        shape: (2, 2)
        ┌───────┬───────────────────┐
        │ trial ┆ event_ratio_blink │
        │ ---   ┆ ---               │
        │ i64   ┆ f64               │
        ╞═══════╪═══════════════════╡
        │ 1     ┆ 1.0               │
        │ 2     ┆ 0.0               │
        └───────┴───────────────────┘

        Raises
        ------
        ValueError
            If `name` is not a non-empty string.
            If `time_column` is not present in the samples DataFrame.
        TypeError
            If `time_column` is not a string.
        """
        if not isinstance(name, str) or not name:
            raise ValueError(
                f'name must be a non-empty string, but got: {name!r}',
            )

        if not isinstance(time_column, str):
            raise TypeError(
                f"invalid type for 'time_column'. "
                f"Expected 'str' , got '{type(time_column).__name__}'",
            )

        if time_column not in self.samples.columns:
            raise ValueError(
                f"time_column '{time_column}' not found in samples. "
                f'Available columns: {self.samples.columns}',
            )

        if trial_columns is None:
            trial_columns = self.trial_columns

        if sampling_rate is None and self.experiment is not None:
            sampling_rate = self.experiment.sampling_rate

        if self.events is not None and not self.events.frame.is_empty():
            events_df = self.events.frame
        else:
            time_columns = [onset_column or onset, offset_column or duration]
            events_df = polars.DataFrame(
                schema={
                    'name': polars.String,
                    **{
                        column: self.samples.schema[time_column]
                        for column in time_columns if isinstance(column, str)
                    },
                    **(
                        {col: self.samples.schema[col] for col in trial_columns}
                        if trial_columns else {}
                    ),
                },
            )

        return transforms.events2timeratio(
            events=events_df,
            samples=self.samples,
            name=name,
            time_column=time_column,
            trial_columns=trial_columns,
            sampling_rate=sampling_rate,
            onset_column=onset_column,
            offset_column=offset_column,
            onset=onset,
            duration=duration,
        )

    @property
    def schema(self) -> polars.type_aliases.SchemaDict:
        """Schema of samples dataframe."""
        return self.samples.schema

    @property
    def columns(self) -> list[str]:
        """List of column names in samples dataframe."""
        return self.samples.columns

    def map_to_aois(
            self,
            aoi_dataframe: TextStimulus,
            *,
            eye: str = 'auto',
            gaze_type: str = 'pixel',
            preserve_structure: bool = True,
            verbose: bool | None = None,
    ) -> None:
        """Map gaze samples to AOIs.

        This maps each gaze point to an AOI label based on the configured stimulus rectangles.
        The mapping uses half-open intervals [start, end) for spatial bounds.
        The source files of the stimulus are merged into the ``Sources`` entry of
        :py:attr:`~.Gaze.metadata`.

        Parameters
        ----------
        aoi_dataframe: TextStimulus
            Area of interest dataframe.
        eye: str
            String specifier for inferring eye components. Supported values are: ``auto``,
            ``mono``, ``left``, ``right``, ``cyclops``. Default: ``auto``.
        gaze_type: str
            Whether to use ``position`` or ``pixel`` coordinates for mapping. Default: ``pixel``.
        preserve_structure: bool
            Controls how list component columns are handled before mapping.

            - If True (default), ``unnest()`` is attempted so that downstream logic can rely on
              flat component columns (e.g. ``pixel_xr``/``pixel_yr``). A few common exceptions
              from unnesting are tolerated, and mapping continues without failing.
            - If False, no unnesting is attempted. Coordinates are selected from the list
              column and passed to the AOI lookup without altering the samples' schema.

        verbose: bool | None
            Has no effect. (default: None)

            .. deprecated:: v0.29.0
                The mapping no longer loops over all samples.
                This argument will be removed in v0.34.0.
        """
        # pylint: disable=too-many-statements
        if verbose is not None:
            warn(
                DeprecationWarning(
                    "Gaze.map_to_aois argument 'verbose' is deprecated since version v0.29.0. "
                    'The mapping no longer loops over all samples. '
                    'This argument will be removed in v0.34.0.',
                ),
            )

        component_suffixes = ['x', 'y', 'xl', 'yl', 'xr', 'yr', 'xa', 'ya']
        # Schema handling: preserve_structure controls whether we alter the samples schema
        # (by unnesting) or keep list columns intact and select from them. By default,
        # preserve_structure=True attempts to unnest.
        if preserve_structure:
            nested_columns = get_nested_columns(self.samples)
            if nested_columns:
                try:
                    self.unnest(nested_columns)
                except (ValueError, AttributeError):  # pragma: no cover
                    # tolerate common cases
                    # - ValueError/AttributeError: shape or configuration-related issues
                    # In all these cases: continue without failing and use fallback logic.
                    pass

        pix_column_canditates = ['pixel_' + suffix for suffix in component_suffixes]
        pixel_columns = [c for c in pix_column_canditates if c in self.samples.columns]
        pos_column_canditates = ['position_' + suffix for suffix in component_suffixes]
        position_columns = [
            c
            for c in pos_column_canditates
            if c in self.samples.columns
        ]

        def _select_components_from_flat_columns() -> tuple | None:
            """Select a flat component strategy.

            Returns
            -------
            tuple | None
                (mode, payload, warn_msg) where:

                - mode == 'direct': payload is (x_col, y_col)
                - mode == 'average_lr': payload is (lx, ly, rx, ry)
                - warn_msg: optional string to warn the user about fallbacks
                or None if no flat columns fit the selection and we should fallback to list logic.
            """
            # pylint: disable=too-many-return-statements
            def pick(cols: list[str], suffix: str) -> str | None:
                for c in cols:
                    if c.endswith(suffix):
                        return c
                return None

            def choose(prefix_cols: list[str]) -> tuple:
                # Returns (mono_x, mono_y, left_x, left_y, right_x, right_y, cyclops_x, cyclops_y)
                mono_x = pick(prefix_cols, 'x')
                mono_y = pick(prefix_cols, 'y')
                left_x = pick(prefix_cols, 'xl')
                left_y = pick(prefix_cols, 'yl')
                right_x = pick(prefix_cols, 'xr')
                right_y = pick(prefix_cols, 'yr')
                cyclops_x = pick(prefix_cols, 'xa')
                cyclops_y = pick(prefix_cols, 'ya')
                return mono_x, mono_y, left_x, left_y, right_x, right_y, cyclops_x, cyclops_y

            if gaze_type == 'pixel' and pixel_columns:
                mono_x, mono_y, lx, ly, rx, ry, cx, cy = choose(pixel_columns)
            elif gaze_type == 'position' and position_columns:
                mono_x, mono_y, lx, ly, rx, ry, cx, cy = choose(position_columns)
            else:
                return None

            req_eye = eye if eye in {'left', 'right', 'mono', 'auto', 'cyclops'} else 'right'
            warn_msg: str | None = None

            def direct_pair(xc: str | None, yc: str | None) -> tuple[str, str] | None:
                if xc and yc:
                    return xc, yc
                return None

            # AUTO preference: cyclops -> mono -> right -> left
            if req_eye == 'auto':
                pair = direct_pair(
                    cx,
                    cy,
                ) or direct_pair(
                    mono_x,
                    mono_y,
                ) or direct_pair(
                    rx,
                    ry,
                ) or direct_pair(
                    lx,
                    ly,
                )
                if pair is not None:
                    return 'direct', pair, None
                return None

            if req_eye == 'mono':
                pair = direct_pair(mono_x, mono_y)
                if pair is not None:
                    return 'direct', pair, None
                # fallbacks
                if direct_pair(rx, ry):
                    warn_msg = 'Mono eye requested but mono components missing. Using right eye.'
                    return 'direct', (rx, ry), warn_msg
                if direct_pair(lx, ly):
                    warn_msg = 'Mono eye requested but mono components missing. Using left eye.'
                    return 'direct', (lx, ly), warn_msg
                if direct_pair(cx, cy):
                    warn_msg = 'Mono eye requested but mono components missing. Using cyclops.'
                    return 'direct', (cx, cy), warn_msg
                return None

            if req_eye == 'left':
                pair = direct_pair(lx, ly)
                if pair is not None:
                    return 'direct', pair, None
                if direct_pair(mono_x, mono_y):
                    warn_msg = 'Left eye requested but left components missing. Using mono.'
                    return 'direct', (mono_x, mono_y), warn_msg  # type: ignore[arg-type]
                if direct_pair(rx, ry):
                    warn_msg = 'Left eye requested but left components missing. Using right eye.'
                    return 'direct', (rx, ry), warn_msg
                if direct_pair(cx, cy):
                    warn_msg = 'Left eye requested but left components missing. Using cyclops.'
                    return 'direct', (cx, cy), warn_msg
                return None

            if req_eye == 'right':
                pair = direct_pair(rx, ry)
                if pair is not None:
                    return 'direct', pair, None
                if direct_pair(mono_x, mono_y):
                    warn_msg = 'Right eye requested but right components missing. Using mono.'
                    return 'direct', (mono_x, mono_y), warn_msg  # type: ignore[arg-type]
                if direct_pair(lx, ly):
                    warn_msg = 'Right eye requested but right components missing. Using left eye.'
                    return 'direct', (lx, ly), warn_msg
                if direct_pair(cx, cy):
                    warn_msg = 'Right eye requested but right components missing. Using cyclops.'
                    return 'direct', (cx, cy), warn_msg
                return None

            # cyclops
            pair = direct_pair(cx, cy)
            if pair is not None:
                return 'direct', pair, None
            if lx and ly and rx and ry:
                warn_msg = 'Cyclops requested but cyclops components missing. Averaging left/right.'
                return 'average_lr', (lx, ly, rx, ry), warn_msg
            if direct_pair(mono_x, mono_y):
                warn_msg = 'Cyclops requested but cyclops components missing. Using mono.'
                return 'direct', (mono_x, mono_y), warn_msg  # type: ignore[arg-type]
            if direct_pair(rx, ry):
                warn_msg = 'Cyclops requested but cyclops components missing. Using right eye.'
                return 'direct', (rx, ry), warn_msg
            if direct_pair(lx, ly):
                warn_msg = 'Cyclops requested but cyclops components missing. Using left eye.'
                return 'direct', (lx, ly), warn_msg
            return None

        flat = _select_components_from_flat_columns()
        if flat is not None:
            mode, payload, warn_msg = flat
            if warn_msg:
                warn(warn_msg, UserWarning)
            if not all(_is_numeric_or_null(self.samples.schema[column]) for column in payload):
                # Non-numeric coordinates are never parsed, they give no match.
                x_expr = polars.lit(None, dtype=polars.Float64)
                y_expr = polars.lit(None, dtype=polars.Float64)
            elif mode == 'direct':
                x_eye, y_eye = payload
                x_expr = polars.col(x_eye)
                y_expr = polars.col(y_eye)
            else:  # mode == 'average_lr'
                lx, ly, rx, ry = payload
                x_expr = polars.mean_horizontal(polars.col(lx), polars.col(rx))
                y_expr = polars.mean_horizontal(polars.col(ly), polars.col(ry))
        else:
            # Extract coordinates from a list column, without altering the samples schema.
            source_col = 'pixel' if (
                gaze_type == 'pixel' and 'pixel' in self.samples.columns
            ) else None
            if (
                source_col is None and gaze_type == 'position' and
                'position' in self.samples.columns
            ):
                source_col = 'position'
            if source_col is None:
                raise ValueError(
                    'neither position nor pixel column in samples dataframe, '
                    'at least one needed for mapping',
                )
            source_dtype = self.samples.schema[source_col]
            if isinstance(source_dtype, polars.List) and _is_numeric_or_null(source_dtype.inner):
                x_expr, y_expr = _list_xy_exprs(source_col, eye)
            else:
                x_expr = polars.lit(None, dtype=polars.Float64)
                y_expr = polars.lit(None, dtype=polars.Float64)

        points = self.samples.select(
            polars.int_range(polars.len()).alias(_AOI_ROW_ID),
            x_expr.cast(polars.Float64).fill_nan(None).alias(_AOI_X),
            y_expr.cast(polars.Float64).fill_nan(None).alias(_AOI_Y),
        )
        aoi_df = _match_points_to_aois(aoi_dataframe, points)
        self.samples = polars.concat([self.samples, aoi_df], how='horizontal_extend')

        # The AOI-mapped samples are derived from the stimulus file as well.
        self.metadata = merge_sources(self.metadata, aoi_dataframe.metadata)

    def measure_reading(
            self,
            stimulus: TextStimulus | dict[Any, TextStimulus],
            *,
            group_columns: list[str] | None = None,
            word_index_column: str = 'word_idx',
            word_column: str = 'word',
            event_name: str = 'fixation',
    ) -> ReadingMeasures:
        """Compute word-level reading measures from the detected fixation events.

        This is a convenience wrapper that forwards to
        :py:meth:`~pymovements.Events.measure_reading` on this gaze's events. Fixation events must
        have been detected first (see :py:meth:`~pymovements.Gaze.detect`). Reading measures are
        computed from the events, not from the raw samples.

        Parameters
        ----------
        stimulus : TextStimulus | dict[Any, TextStimulus]
            Text stimulus defining the AOIs. Pass a dict mapping values of the first group column
            to a separate stimulus per value when the events span several stimuli.
        group_columns : list[str] | None
            Column names used to partition the data into independent reading sequences. The first
            column takes the trial role, the remaining columns take the page role. If ``None`` or
            empty, the whole input is treated as a single reading sequence. Required if
            ``stimulus`` is a dict, whose keys are the values of the first group column.
            (default: None)
        word_index_column : str
            Shared column name in the mapped fixations and the stimulus AOIs that corresponds to
            the word index of the text.
            (default: ``'word_idx'``)
        word_column : str
            Column in the stimulus AOIs with the content within each AOI.
            (default: ``'word'``)
        event_name : str
            Name of the fixation events to compute measures from. Rows with a different ``name``
            are dropped. The name must start with ``fixation``, because the AOI mapping only maps
            fixation rows (see :py:meth:`~pymovements.Events.map_to_aois`).
            (default: ``'fixation'``)

        Returns
        -------
        ReadingMeasures
            Reading measures container with one row per word.

        Raises
        ------
        AttributeError
            If the gaze has no events or no detected events. Use
            :py:meth:`~pymovements.Gaze.detect` first.
        """
        return self._require_events(allow_empty=False).measure_reading(
            stimulus,
            word_index_column=word_index_column,
            word_column=word_column,
            event_name=event_name,
            group_columns=group_columns,
        )

    def _require_events(self, *, allow_empty: bool = True) -> Events:
        """Return the events of this gaze, raising if there are none to work on.

        Parameters
        ----------
        allow_empty : bool
            Whether an events object without any detected events counts as events.
            (default: True)

        Returns
        -------
        Events
            The events of this gaze.

        Raises
        ------
        AttributeError
            If the gaze has no events, or no detected events and ``allow_empty`` is ``False``.
        """
        if self.events is None:
            raise AttributeError(
                'Gaze object has no events. Use detect() to detect events first.',
            )
        if not allow_empty and self.events.frame.is_empty():
            raise AttributeError(
                'Gaze object has no detected events. Use detect() to detect events first.',
            )
        return self.events

    def nest(
            self,
            input_columns: list[str],
            output_column: str,
    ) -> None:
        """Nest component columns into a single tuple column.

        Input component columns will be dropped.

        Parameters
        ----------
        input_columns: list[str]
            Names of input columns to be merged into a single tuple column.
        output_column: str
            Name of the resulting tuple column.
        """
        self._check_component_columns(**{output_column: input_columns})

        self.samples = self.samples.with_columns(
            polars.concat_list([polars.col(component) for component in input_columns])
            .alias(output_column),
        ).drop(input_columns)

    def unnest(
            self,
            input_columns: list[str] | str | None = None,
            output_suffixes: list[str] | None = None,
            *,
            output_columns: list[str] | None = None,
    ) -> None:
        """Explode columns of type ``polars.List`` into one column for each list component.

        The input columns will be dropped.

        Parameters
        ----------
        input_columns: list[str] | str | None
            Name(s) of input column(s) to be unnested into several component columns.
            If None, all list columns will be unnested if existing. (default: None)
        output_suffixes: list[str] | None
            Suffixes to append to the column names. (default: None)
        output_columns: list[str] | None
            Name of the resulting tuple columns. (default: None)

        Raises
        ------
        ValueError
            If both output_columns and output_suffixes are specified.
            If number of output columns / suffixes does not match number of components.
            If output columns / suffixes are not unique.
            If no columns to unnest exist and none are specified.
            If output columns are specified and more than one input column is specified.
            If a list column to unnest is empty (has no rows).
            If a list column to unnest contains only null values.
            If number of components is not 2, 4 or 6.
        Warning
            If no columns to unnest exist and none are specified.
        """
        self.samples = unnest_list_columns(
            df=self.samples,
            input_columns=input_columns,
            output_suffixes=output_suffixes,
            output_columns=output_columns,
        )

    def clone(self) -> Gaze:
        """Return a copy of the Gaze.

        Returns
        -------
        Gaze
            A copy of the Gaze.
        """
        messages = self.messages.clone() if self.messages is not None else None
        calibrations = self.calibrations.clone() if self.calibrations is not None else None
        validations = self.validations.clone() if self.validations is not None else None

        gaze = Gaze(
            samples=self.samples.clone(),
            experiment=deepcopy(self.experiment),
            events=self.events.clone(),
            metadata=deepcopy(self.metadata),
            messages=messages,
            trial_columns=deepcopy(self.trial_columns),
            calibrations=calibrations,
            validations=validations,
        )
        gaze.n_components = self.n_components
        return gaze

    def validate(
            self,
            *,
            trial_columns_exist: bool = True,
            trial_columns_dtype: bool = True,
            time_column_exists: bool = True,
            gaze_components_defined: bool = True,
            time_monotone: bool = True,
            max_gap: bool = True,
            max_gap_factor: float = 5.0,
            sampling_rate_consistency: bool = True,
            max_deviation: float = 0.05,
            gaze_range: bool = True,
            min_fraction: float = 0.95,
            source_path: str = '',
    ) -> list[CheckResult]:
        """Run data quality validation checks on this gaze object.

        Each check can be individually enabled or disabled via its boolean argument.
        By default all eight checks are run.

        Parameters
        ----------
        trial_columns_exist : bool
            Check that every column listed in ``trial_columns`` is present in the
            sample schema. (default: True)
        trial_columns_dtype : bool
            Check that trial-identifier columns have integer or string dtype, not
            float. (default: True)
        time_column_exists : bool
            Check that a numeric ``'time'`` column is present. (default: True)
        gaze_components_defined : bool
            Check that at least one coordinate column (pixel, position, velocity or
            acceleration) is present. (default: True)
        time_monotone : bool
            Check that timestamps are strictly monotone increasing within each trial.
            (default: True)
        max_gap : bool
            Check that no inter-sample gap exceeds ``max_gap_factor`` times the
            expected inter-sample interval. (default: True)
        max_gap_factor : float
            Maximum allowed inter-sample gap as a multiple of the expected ISI.
            Only used when *max_gap* is ``True``. (default: 5.0)
        sampling_rate_consistency : bool
            Check that the empirical median ISI matches the declared sampling rate
            within ``max_deviation``. (default: True)
        max_deviation : float
            Maximum allowed relative deviation between empirical and declared
            sampling rate. Only used when *sampling_rate_consistency* is ``True``.
            (default: 0.05, i.e. 5%)
        gaze_range : bool
            Check that at least ``min_fraction`` of gaze samples fall within screen
            bounds. (default: True)
        min_fraction : float
            Minimum fraction of non-null samples that must lie within screen bounds.
            Only used when *gaze_range* is ``True``. (default: 0.95, i.e. 95%)
        source_path : str
            Identifier for this gaze object (e.g. a file path). Included in the
            ``sources`` field of any failing :py:class:`CheckResult`.
            (default: ``''``)

        Returns
        -------
        list[CheckResult]
            One :py:class:`~pymovements.CheckResult` per enabled
            check, in the order listed above.

        Examples
        --------
        >>> import polars as pl
        >>> from pymovements import Gaze
        >>> samples = pl.DataFrame(
        ...     {'time': [0, 1, 2], 'x': [0.0, 1.0, 2.0], 'y': [0.0, 1.0, 2.0]}
        ... )
        >>> gaze = Gaze(samples=samples, pixel_columns=['x', 'y'])
        >>> results = gaze.validate()
        >>> all(r.severity in {'pass', 'warning', 'fail', 'error'} for r in results)
        True
        """
        results: list[CheckResult] = []
        if trial_columns_exist:
            results.append(check_trial_columns_exist(self, source_path))
        if trial_columns_dtype:
            results.append(check_trial_columns_dtype(self, source_path))
        if time_column_exists:
            results.append(check_time_column_exists(self, source_path))
        if gaze_components_defined:
            results.append(check_gaze_components_defined(self, source_path))
        if time_monotone:
            results.append(check_time_monotone(self, source_path))
        if max_gap:
            results.append(check_max_gap(self, source_path, max_gap_factor=max_gap_factor))
        if sampling_rate_consistency:
            results.append(
                check_sampling_rate_consistency(self, source_path, max_deviation=max_deviation),
            )
        if gaze_range:
            results.append(check_gaze_range(self, source_path, min_fraction=min_fraction))
        return results

    def report_data_quality(
            self,
            *,
            checks: list[str] | None = None,
            measures: list[str] | None = None,
            levels: list[str] | None = None,
            raise_on_error: bool = False,
            output_path: Path | str | None = None,
            source_path: str = '',
            max_gap_factor: float = 5.0,
            max_deviation: float = 0.05,
            min_fraction: float = 0.95,
    ) -> DataQualityReport:
        """Generate a data quality report for this gaze object.

        Runs validation checks via :py:meth:`validate` and computes quality
        measures (data loss, fixation precision) for this single gaze file.
        The result is a :py:class:`~pymovements.DataQualityReport`
        that can optionally be saved as BIDS-conformant derivative files.

        Parameters
        ----------
        checks : list[str] | None
            Check identifiers to run. ``None`` runs all eight checks.
            Valid values: ``'trial_columns_exist'``, ``'trial_columns_dtype'``,
            ``'time_column_exists'``, ``'gaze_components_defined'``,
            ``'time_monotone'``, ``'max_gap'``, ``'sampling_rate_consistency'``,
            ``'gaze_range'``.
        measures : list[str] | None
            Measures to compute. ``None`` computes all four.
            Valid values: ``'data_loss'``, ``'std_rms'``, ``'rms_s2s'``,
            ``'bcea'``.
        levels : list[str] | None
            Aggregation levels. ``None`` defaults to ``['dataset', 'trial']``
            (meaningful for a single file; pass ``'subject'`` or ``'session'``
            explicitly if needed).
        raise_on_error : bool
            If ``True``, raise :py:exc:`~pymovements.ValidationError` on the
            first ``'fail'`` or ``'error'``-severity check result. (default: ``False``)
        output_path : Path | str | None
            If given, write BIDS-conformant derivative files here via
            :py:meth:`~DataQualityReport.save_bids_report`.
            (default: ``None``)
        source_path : str
            Identifier for this gaze object (e.g. a file path). Used as
            ``affected_files`` in failing :py:class:`CheckResult` objects.
            (default: ``''``)
        max_gap_factor : float
            Maximum allowed inter-sample gap as a multiple of the expected ISI.
            Passed to the ``'max_gap'`` check. (default: 5.0)
        max_deviation : float
            Maximum allowed relative deviation between empirical and declared
            sampling rate. Passed to the ``'sampling_rate_consistency'`` check.
            (default: 0.05, i.e. 5%)
        min_fraction : float
            Minimum fraction of non-null samples that must lie within screen
            bounds. Passed to the ``'gaze_range'`` check. (default: 0.95)

        Returns
        -------
        DataQualityReport
            Aggregated check results, quality measures, pass/fail status, and
            any Python warnings captured during the run.

        Raises
        ------
        pymovements.ValidationError
            If *raise_on_error* is ``True`` and any check produces an error
            result.
        ValueError
            If any name in *checks* is not a valid check identifier.

        Examples
        --------
        >>> import polars as pl
        >>> from pymovements import Gaze
        >>> samples = pl.DataFrame(
        ...     {'time': [0, 1, 2], 'x': [0.0, 1.0, 2.0], 'y': [0.0, 1.0, 2.0]}
        ... )
        >>> gaze = Gaze(samples=samples, pixel_columns=['x', 'y'])
        >>> report = gaze.report_data_quality(checks=['time_column_exists'])
        >>> report.passed
        True
        """
        return run_report(
            gaze=self,
            checks=checks,
            measures=measures,
            levels=levels,
            raise_on_error=raise_on_error,
            output_path=output_path,
            source_path=source_path,
            max_gap_factor=max_gap_factor,
            max_deviation=max_deviation,
            min_fraction=min_fraction,
        )

    def drop_nulls(
        self,
        subset: list[str] | None = None,
        how: Literal['all', 'any'] = 'any',
        events: bool = True,
    ) -> None:
        """Drop samples and events with null values.

        Parameters
        ----------
        subset: list[str] | None
            List of column names to check for null values. If None, each frame is checked on its
            own columns: the samples frame on all sample columns, the events frame on all event
            columns. If a list is given and `events` is True, all named columns must exist in
            both the samples and the events frame. (default: None)
        how: Literal['all', 'any']
            If 'any', drop rows where *any* of the specified columns are null. If 'all', drop rows
            where *all* of the specified columns are null. A nested list column like ``pixel`` or
            ``position`` counts as null if any of its components is null under 'any', and only if
            all of its components are null under 'all'. (default: 'any')
        events: bool
            If True, also drop events with null values. (default: True)

        Raises
        ------
        ValueError
            If `how` is neither 'any' nor 'all', or if `subset` contains columns that do not
            exist in the samples frame, or that do not exist in the events frame while `events`
            is True.

        Examples
        --------
        Let's initialize a Gaze with null pixel components in the samples and an events frame
        with a null trial value:

        >>> import polars
        >>> import pymovements as pm
        >>> gaze = pm.Gaze(
        ...     polars.DataFrame({
        ...         'time': [0, 1, 2, 3],
        ...         'x': [0.1, None, None, 0.7],
        ...         'y': [0.2, 0.4, None, 0.8],
        ...     }),
        ...     pixel_columns=['x', 'y'],
        ...     events=pm.Events(
        ...         polars.DataFrame({
        ...             'name': ['fixation', 'fixation', 'fixation'],
        ...             'onset': [0, 1, 2],
        ...             'duration': [1, 1, 1],
        ...             'trial': [1, None, 2],
        ...         }),
        ...     ),
        ... )

        Under ``how='all'``, a sample is only dropped if all of its pixel components are null:

        >>> gaze.drop_nulls(subset=['pixel'], how='all', events=False)
        >>> gaze.samples
        shape: (3, 2)
        ┌──────────────┬─────────────┐
        │ time         ┆ pixel       │
        │ ---          ┆ ---         │
        │ duration[μs] ┆ list[f64]   │
        ╞══════════════╪═════════════╡
        │ 0µs          ┆ [0.1, 0.2]  │
        │ 1ms          ┆ [null, 0.4] │
        │ 3ms          ┆ [0.7, 0.8]  │
        └──────────────┴─────────────┘

        Under the default ``how='any'``, a single null component suffices. The default call
        also drops events with null values, with each frame checked on its own columns:

        >>> gaze.drop_nulls()
        >>> gaze.samples
        shape: (2, 2)
        ┌──────────────┬────────────┐
        │ time         ┆ pixel      │
        │ ---          ┆ ---        │
        │ duration[μs] ┆ list[f64]  │
        ╞══════════════╪════════════╡
        │ 0µs          ┆ [0.1, 0.2] │
        │ 3ms          ┆ [0.7, 0.8] │
        └──────────────┴────────────┘
        >>> gaze.events
        shape: (2, 4)
        ┌──────────────┬──────────────┬──────────┬───────┐
        │ onset        ┆ duration     ┆ name     ┆ trial │
        │ ---          ┆ ---          ┆ ---      ┆ ---   │
        │ duration[μs] ┆ duration[μs] ┆ str      ┆ i64   │
        ╞══════════════╪══════════════╪══════════╪═══════╡
        │ 0µs          ┆ 1ms          ┆ fixation ┆ 1     │
        │ 2ms          ┆ 1ms          ┆ fixation ┆ 2     │
        └──────────────┴──────────────┴──────────┴───────┘
        """
        if subset is None:
            samples_subset = self.samples.columns
        else:
            samples_subset = subset

            missing_sample_columns = [
                column for column in subset if column not in self.samples.columns
            ]
            if missing_sample_columns:
                raise ValueError(
                    f'columns {missing_sample_columns} from subset do not exist '
                    'in the samples frame',
                )

            if events:
                missing_event_columns = [
                    column for column in subset if column not in self.events.frame.columns
                ]
                if missing_event_columns:
                    raise ValueError(
                        f'columns {missing_event_columns} from subset do not exist '
                        'in the events frame. Use events=False to only drop samples',
                    )

        condition = row_is_null(self.samples.schema, samples_subset, how)
        self.samples = self.samples.remove(condition)
        if events:
            self.events.drop_nulls(subset, how=how)

    def _check_experiment(self) -> None:
        """Check if the experiment attribute has been set.

        Raises
        ------
        AttributeError
            If experiment is None.
        """
        if self.experiment is None:
            raise AttributeError('experiment must not be None for this method to work')

    def _check_n_components(self) -> None:
        """Check that n_components is either 2, 4 or 6.

        Ensure that the number of gaze components is valid.

        Valid configurations are:
            - 2 components: monocular data (e.g., x and y)
            - 4 components: binocular data (e.g., x/y for left and right eye)
            - 6 components: binocular + cyclopean data (x/y for left, right, and cyclopean eye)

        If no valid gaze columns were specified (pixel, position, etc.), raise an error
        with a helpful message to guide proper initialization.

        Raises
        ------
        AttributeError
            If n_components is not 2, 4 or 6.
        """
        if self.n_components not in {2, 4, 6}:
            raise AttributeError(
                'Number of components required but no gaze components could be inferred.\n'
                'This usually happens if you did not specify any column content'
                ' and the content could not be autodetected from the column names. \n'
                "Please specify 'pixel_columns', 'position_columns', 'velocity_columns'"
                " or 'acceleration_columns' explicitly during initialization.",
            )

    def _check_component_columns(self, **kwargs: list[str]) -> None:
        """Check if component columns are in valid format.

        Parameters
        ----------
        **kwargs: list[str]
            Keyword arguments of component columns.
        """
        for component_type, columns in kwargs.items():
            if not isinstance(columns, list):
                raise TypeError(
                    f'{component_type} must be of type list, '
                    f'but is of type {type(columns).__name__}',
                )

            for column in columns:
                if not isinstance(column, str):
                    raise TypeError(
                        f'all elements in {component_type} must be of type str, '
                        f'but one of the elements is of type {type(column).__name__}',
                    )

            if len(columns) not in [2, 4, 6]:
                raise ValueError(
                    f'{component_type} must contain either 2, 4 or 6 columns, '
                    f'but has {len(columns)}',
                )

            for column in columns:
                if column not in self.samples.columns:
                    raise polars.exceptions.ColumnNotFoundError(
                        f'column {column} from {component_type}'
                        ' is not available in samples dataframe',
                    )

            if len(set(self.samples[columns].dtypes)) != 1:
                types_list = sorted([str(t) for t in set(self.samples[columns].dtypes)])
                raise ValueError(
                    f'all columns in {component_type} must be of same type, '
                    f'but types are {types_list}',
                )

    def _infer_n_components(self, column_specifiers: list[list[str]]) -> int | None:
        """Infer number of components from DataFrame.

        Method checks nested columns `pixel`, `position`, `velocity` and `acceleration` for number
        of components by getting their list lengths, which must be equal for all else a ValueError
        is raised. Additionally, a list of list of column specifiers is checked for consistency.

        Parameters
        ----------
        column_specifiers: list[list[str]]
            List of list of column specifiers.

        Returns
        -------
        int | None
            Number of components

        Raises
        ------
        ValueError
            If number of components is not equal for all considered columns and rows.
        """
        all_considered_columns = ['pixel', 'position', 'velocity', 'acceleration']
        considered_columns = [
            column for column in all_considered_columns if column in self.samples.columns
        ]

        list_lengths = {
            list_length
            for column in considered_columns
            for list_length in self.samples.get_column(column).list.len().unique().to_list()
            if list_length is not None
        }

        for column_specifier_list in column_specifiers:
            list_lengths.add(len(column_specifier_list))

        if len(list_lengths) > 1:
            raise ValueError(f'inconsistent number of components inferred: {list_lengths}')

        if len(list_lengths) == 0:
            return None

        return next(iter(list_lengths))

    def _infer_eye_components(self, eye: str) -> tuple[int, int]:
        """Infer eye components from eye string.

        Parameters
        ----------
        eye: str
            String specifier for inferring eye components. Supported values are: auto, mono, left
            right, cyclops. Default: auto.

        Returns
        -------
        tuple[int, int]
            Tuple of eye component indices.
        """
        self._check_n_components()

        if eye == 'auto':
            # Order of inference: cyclops, right, left.
            if self.n_components == 6:
                eye_components = 4, 5
            elif self.n_components == 4:
                eye_components = 2, 3
            else:  # We already checked number of components, must be 2.
                eye_components = 0, 1
        elif eye == 'left':
            if isinstance(self.n_components, int) and self.n_components < 4:
                # Left only makes sense if there are at least two eyes.
                raise AttributeError(
                    'left eye is only supported for data with at least 4 components',
                )
            eye_components = 0, 1
        elif eye == 'right':
            if isinstance(self.n_components, int) and self.n_components < 4:
                # Right only makes sense if there are at least two eyes.
                raise AttributeError(
                    'right eye is only supported for data with at least 4 components',
                )
            eye_components = 2, 3
        elif eye == 'cyclops':
            if isinstance(self.n_components, int) and self.n_components < 6:
                raise AttributeError(
                    'cyclops eye is only supported for data with at least 6 components',
                )
            eye_components = 4, 5
        else:
            raise ValueError(
                f"unknown eye '{eye}'. Supported values are: ['auto', 'left', 'right', 'cyclops']",
            )

        return eye_components

    @staticmethod
    def _missing_position_hint(available_columns: list[str]) -> str:
        """Build the recovery hint for a missing position column.

        Parameters
        ----------
        available_columns: list[str]
            Column names of the samples frame.

        Returns
        -------
        str
            Hint sentence to append to the missing column error message.
        """
        if 'pixel' in available_columns:
            return ' Use pix2deg() to compute position from pixel coordinates.'
        return (
            ' No pixel column is available to compute position from.'
            ' Specify position_columns or pixel_columns when creating the Gaze.'
        )

    @staticmethod
    def _missing_velocity_hint(available_columns: list[str]) -> str:
        """Build the recovery hint for a missing velocity column.

        Parameters
        ----------
        available_columns: list[str]
            Column names of the samples frame.

        Returns
        -------
        str
            Hint sentence to append to the missing column error message.
        """
        if 'position' in available_columns:
            return ' Use pos2vel() to compute velocity from the position column.'
        if 'pixel' in available_columns:
            return (
                ' Use pix2deg() and then pos2vel() to compute velocity'
                ' from pixel coordinates.'
            )
        return (
            ' No position or pixel column is available to compute velocity from.'
            ' Specify velocity_columns, position_columns, or pixel_columns'
            ' when creating the Gaze.'
        )

    def _fill_event_detection_kwargs(
            self,
            method: Callable[..., Events],
            method_args: list[str],
            samples: polars.DataFrame,
            events: Events,
            eye_components: tuple[int, int] | None,
            **kwargs: Any,
    ) -> dict[str, Any]:
        """Fill event detection method kwargs with gaze attributes.

        Parameters
        ----------
        method: Callable[..., Events]
            The method for which the keyword argument dictionary will be filled.
        method_args: list[str]
            The positional and keyword-only argument names of ``method``.
        samples: polars.DataFrame
            The samples to be used for filling event detection keyword arguments.
        events: Events
            The event dataframe to be used for filling event detection keyword arguments.
        eye_components: tuple[int, int] | None
            The eye components to be used for filling event detection keyword arguments.
        **kwargs: Any
            The source keyword arguments passed to the `Gaze.detect()` method.

        Returns
        -------
        dict[str, Any]
            The filled keyword argument dictionary.
        """
        # Automatically infer eye to use for event detection.
        if 'positions' in method_args:
            if 'position' not in samples.columns:
                hint = self._missing_position_hint(samples.columns)
                raise polars.exceptions.ColumnNotFoundError(
                    f'Column \'position\' not found.'
                    f' Available columns are: {samples.columns}.{hint}',
                )

            if eye_components is None:
                raise ValueError(
                    'eye_components must not be None if passing position to event detection',
                )

            kwargs['positions'] = samples.get_column('position').list.gather(eye_components)

        if 'velocities' in method_args:
            if 'velocity' not in samples.columns:
                hint = self._missing_velocity_hint(samples.columns)
                raise polars.exceptions.ColumnNotFoundError(
                    f'Column \'velocity\' not found.'
                    f' Available columns are: {samples.columns}.{hint}',
                )

            if eye_components is None:
                raise ValueError(
                    'eye_components must not be None if passing velocity to event detection',
                )

            kwargs['velocities'] = samples.get_column('velocity').list.gather(eye_components)

        if 'pixels' in method_args and 'pixels' not in kwargs:
            if 'pixel' not in samples.columns:
                raise polars.exceptions.ColumnNotFoundError(
                    f'Column \'pixel\' not found.'
                    f' Available columns are: {samples.columns}.',
                )

            if eye_components is None:
                raise ValueError(
                    'eye_components must not be None if passing pixel to event detection',
                )

            kwargs['pixels'] = samples.get_column('pixel').list.gather(eye_components)

        if 'pupil' in method_args and 'pupil' not in kwargs:
            if 'pupil' not in samples.columns:
                raise polars.exceptions.ColumnNotFoundError(
                    f'Column \'pupil\' not found.'
                    f' Available columns are: {samples.columns}.',
                )
            pupil_series = samples.get_column('pupil')
            if isinstance(pupil_series.dtype, polars.List):
                # Binocular: [left, right] — pick eye based on eye_components
                eye_idx = 1 if eye_components and eye_components[0] in {2, 3} else 0
                kwargs['pupil'] = pupil_series.list.get(eye_idx)
            else:
                kwargs['pupil'] = pupil_series

        if method.__name__ == 'out_of_screen' and self.experiment is not None:
            if 'x_min' not in kwargs:
                kwargs['x_min'] = 0
            if 'x_max' not in kwargs:
                kwargs['x_max'] = self.experiment.screen.width_px
            if 'y_min' not in kwargs:
                kwargs['y_min'] = 0
            if 'y_max' not in kwargs:
                kwargs['y_max'] = self.experiment.screen.height_px

        if 'events' in method_args:
            kwargs['events'] = events

        if 'timesteps' in method_args and 'time' in samples.columns:
            timesteps_series = samples.get_column('time')
            if isinstance(timesteps_series.dtype, polars.Duration):
                kwargs['timesteps'] = duration_to_ms(timesteps_series)
            else:
                kwargs['timesteps'] = timesteps_series

        return kwargs

    def _init_columns(
            self,
            trial_columns: str | list[str] | None = None,
            time_column: str | None = None,
            time_unit: str | None = None,
            pixel_columns: list[str] | None = None,
            position_columns: list[str] | None = None,
            velocity_columns: list[str] | None = None,
            acceleration_columns: list[str] | None = None,
            distance_column: str | None = None,
            auto_column_detect: bool = False,
    ) -> None:
        """Initialize columns of :py:attr:`~.Gaze.samples`."""
        # Initialize trial_columns.
        trial_columns = [trial_columns] if isinstance(trial_columns, str) else trial_columns
        if trial_columns is not None and len(trial_columns) == 0:
            trial_columns = None
        _check_trial_columns(trial_columns, self.samples)
        self.trial_columns = trial_columns

        # Initialize time column.
        self._init_time_column(time_column, time_unit)

        # Rename distance column if necessary.
        if distance_column is not None and distance_column != 'distance':
            self.samples = self.samples.rename({distance_column: 'distance'})

        # Autodetect column names.
        component_suffixes = ['x', 'y', 'xl', 'yl', 'xr', 'yr', 'xa', 'ya']

        if auto_column_detect and pixel_columns is None:
            column_canditates = ['pixel_' + suffix for suffix in component_suffixes]
            pixel_columns = [c for c in column_canditates if c in self.samples.columns]

        if auto_column_detect and position_columns is None:
            column_canditates = ['position_' + suffix for suffix in component_suffixes]
            position_columns = [c for c in column_canditates if c in self.samples.columns]

        if auto_column_detect and velocity_columns is None:
            column_canditates = ['velocity_' + suffix for suffix in component_suffixes]
            velocity_columns = [c for c in column_canditates if c in self.samples.columns]

        if auto_column_detect and acceleration_columns is None:
            column_canditates = ['acceleration_' + suffix for suffix in component_suffixes]
            acceleration_columns = [c for c in column_canditates if c in self.samples.columns]

        # List of passed not-None column specifier lists.
        # The list will be used for inferring n_components.
        column_specifiers: list[list[str]] = []

        # Nest multi-component columns.
        if pixel_columns:
            self._check_component_columns(pixel_columns=pixel_columns)
            self.nest(pixel_columns, output_column='pixel')
            column_specifiers.append(pixel_columns)

        if position_columns:
            self._check_component_columns(position_columns=position_columns)
            self.nest(position_columns, output_column='position')
            column_specifiers.append(position_columns)

        if velocity_columns:
            self._check_component_columns(velocity_columns=velocity_columns)
            self.nest(velocity_columns, output_column='velocity')
            column_specifiers.append(velocity_columns)

        if acceleration_columns:
            self._check_component_columns(acceleration_columns=acceleration_columns)
            self.nest(acceleration_columns, output_column='acceleration')
            column_specifiers.append(acceleration_columns)

        self.n_components = self._infer_n_components(column_specifiers)
        # Warning if contains samples but no gaze-related columns were provided.
        # This can lead to failure in downstream methods that rely on those columns
        # (e.g., transformations).
        if len(self.samples) > 0 and not self.n_components:
            warn(
                'Gaze contains samples but no components could be inferred. \n'
                'This usually happens if you did not specify any column content'
                ' and the content could not be autodetected from the column names. \n'
                "Please specify 'pixel_columns', 'position_columns', 'velocity_columns'"
                " or 'acceleration_columns' explicitly during initialization."
                ' Otherwise, transformation methods may fail.',
            )

    def _init_time_column(
            self,
            time_column: str | None = None,
            time_unit: str | None = None,
    ) -> None:
        """Initialize time column."""
        # If no time column exists, create a new one starting with zero and set time unit to steps.
        if time_column is None and 'time' not in self.samples.columns:
            # In case we have an experiment with sampling rate given, we create a time
            if self.experiment is not None and self.experiment.sampling_rate is not None:
                self.samples = self.samples.with_columns(
                    time=polars.arange(0, len(self.samples)),
                )

                time_column = 'time'
                time_unit = 'step'

        # If no time_unit specified, assume milliseconds.
        if time_unit is None:
            time_unit = 'ms'

        # Rename time_column to 'time'.
        if time_column is not None and time_column != 'time':
            self.samples = self.samples.rename({time_column: 'time'})

        # Convert time column to Duration('us').
        if 'time' in self.samples.columns:
            self._convert_time_units(time_unit)

    def _convert_time_units(self, time_unit: str | None) -> None:
        """Convert the time column to ``polars.Duration('us')``."""
        # Reject an invalid unit up front: without this a typo like 'sec' would surface as an
        # opaque KeyError from the unit lookup deep in the numeric conversion instead of a clear
        # error. For a Duration time column the unit is ignored, but an invalid string still
        # raises here so the same bad call fails regardless of the time column dtype.
        if time_unit not in {'s', 'ms', 'us', 'step'}:
            raise ValueError(
                f"unsupported time unit '{time_unit}'. "
                "Supported units are 's' for seconds, 'ms' for milliseconds, "
                "'us' for microseconds and 'step' for steps.",
            )

        if time_unit == 'step' and not isinstance(self.samples.schema['time'], polars.Duration):
            # Steps are converted using the experiment sampling rate; a Duration time column
            # already carries its unit and is handled by the shared conversion below instead.
            if self.experiment is not None:
                self.samples = self.samples.with_columns(
                    (polars.col('time') * 1_000_000 / self.experiment.sampling_rate)
                    .round()
                    .cast(polars.Duration('us')),
                )
            else:
                raise ValueError(
                    "experiment with sampling rate must be specified if time_unit is 'step'",
                )

        else:
            # A Duration time column is normalized to microseconds (time_unit ignored); a numeric
            # column is interpreted according to time_unit ('s', 'ms' or 'us').
            self.samples = time_column_to_duration_us(self.samples, time_unit)

    def __eq__(self, other: Gaze) -> bool:
        """Check equality between this and another :py:class:`~pymovements.Gaze` object."""
        samples_equal = self.samples.equals(other.samples, null_equal=True)
        events_equal = self.events == other.events
        experiment_equal = self.experiment == other.experiment
        trial_columns_equal = self.trial_columns == other.trial_columns
        return samples_equal and events_equal and experiment_equal and trial_columns_equal

    def __str__(self) -> str:
        """Return string representation of Gaze.

        If :py:attr:`~.Gaze.messages` is not ``None``, includes ``messages=<N> rows``,
        where ``N`` is the number of rows.
        """
        fields = []

        if self.experiment is not None:
            fields.append(self.experiment.__str__())

        fields.append(self.samples.__str__())

        if self.messages is not None:
            fields.append(f'messages={self.messages.height} rows')

        return '\n'.join(fields)

    def __repr__(self) -> str:
        """Return string representation of Gaze.

        If :py:attr:`~.Gaze.messages` is not ``None``, includes ``messages=<N> rows``,
        where ``N`` is the number of rows.
        """
        return self.__str__()

    def summary(self) -> None:
        """Print a summary of the gaze object.

        The summary includes the total number of samples with their estimated in-memory size,
        the sample column names with their datatypes, and an overview of the detected events
        grouped by event name.

        See Also
        --------
        pymovements.Events.summary : Print a summary of the events.
        pymovements.Gaze.report_data_quality :
            Check gaze configuration and compute data quality measures.

        Examples
        --------
        >>> import polars as pl
        >>> from pymovements import Events
        >>> from pymovements import Gaze
        >>> gaze = Gaze(
        ...     samples=pl.DataFrame(
        ...         {'time': [0, 1, 2], 'x': [0.0, 1.0, 2.0], 'y': [0.0, 1.0, 2.0]}
        ...     ),
        ...     pixel_columns=['x', 'y'],
        ...     events=Events(name=['saccade', 'fixation'], onsets=[0, 1], durations=[1, 1]),
        ... )
        >>> gaze.summary()
        total samples: 3 (0.0 MB in memory)
        columns: time (Duration(time_unit='us')), pixel (List(Float64))
        total events: 2
          fixation: 1
          saccade: 1
        """
        estimated_size_mb = self.samples.estimated_size() / (1024 * 1024)
        print(f'total samples: {len(self.samples):,} ({estimated_size_mb:.1f} MB in memory)')

        columns = ', '.join(
            f'{name} ({dtype})' for name, dtype in self.samples.schema.items()
        )
        print(f'columns: {columns}'.rstrip())

        self.events.summary()

    def save(
            self,
            dirpath: str | Path,
            *,
            save_events: bool | None = None,
            save_samples: bool | None = None,
            save_experiment: bool | None = None,
            save_metadata: bool | None = None,
            save_messages: bool | None = None,
            save_calibrations: bool | None = None,
            save_validations: bool | None = None,
            verbose: int = 1,
            extension: str = 'feather',
    ) -> Gaze:
        """Save data from the Gaze object in the provided directory.

        Depending on parameters, it may save multiple files:
        * preprocessed gaze in samples (samples)
        * calculated gaze events (events)
        * metadata experiment in YAML file (experiment)
        * additional metadata in YAML file (metadata)
        * messages from experiment session (messages)
        * calibrations data (calibrations)
        * validations data (validations)

        Data will be saved as feather or csv files.

        Returns
        -------
        Gaze
            Returns self, useful for method cascading.

        Parameters
        ----------
        dirpath: str | Path
            Absolute directory name to save data.
        save_events: bool | None
            Save events in events.{extension} file
        save_samples: bool | None
            Save samples in sample.{extension} file
        save_experiment: bool | None
            Save experiment metadata in experiment.yaml file
        save_metadata: bool | None
            Save metadata dictionary in metadata.yaml file
        save_messages: bool | None
            Save messages in messages.{extension} file
        save_calibrations: bool | None
            Save calibrations in calibrations.{extension} file
        save_validations: bool | None
            Save validations in validations.{extension} file
        verbose: int
            Verbosity level (0: no print output, 1: show progress bar, 2: print saved filepaths)
            (default: 1)
        extension: str
            Extension specifies the fileformat to store the data. (default: 'feather')

        Examples
        --------
        .. testsetup::

            >>> getfixture('doctest_tmp_cwd')

        Save all available data fields to a directory:

        >>> import polars as pl
        >>> from pymovements import Gaze
        >>> gaze = Gaze(
        ...     samples=pl.DataFrame({'x': [1, 2], 'y': [3, 4]}),
        ...     pixel_columns=['x', 'y'],
        ...     metadata={'subject_id': 42},
        ...     messages=pl.DataFrame({'time': [0], 'content': ['start']}),
        ...     calibrations=pl.DataFrame({'timestamp': [0], 'num_points': [9]}),
        ...     validations=pl.DataFrame({'timestamp': [0], 'accuracy_avg': [0.5]}),
        ... )
        >>> _ = gaze.save('./output', save_metadata=True, save_messages=True,
        ...           save_calibrations=True, save_validations=True, verbose=0)
        >>> # Creates: samples.feather, events.feather, metadata.yaml,
        >>> #          messages.feather, calibrations.feather, validations.feather

        Raises
        ------
        ValueError
            If save_events is True and self.events is None or empty
        ValueError
            If save_experiment is True and self.experiment is None

        """
        # Create dir if does not exist
        Path(dirpath).mkdir(parents=True, exist_ok=True)

        if save_events is None or save_events:
            if save_events and (self.events is None or len(self.events) == 0):
                raise ValueError('there are no events in the Gaze object')
            self.save_events(Path(f'{dirpath}/events.{extension}'), verbose=verbose)

        if save_samples is None or save_samples:
            self.save_samples(Path(f'{dirpath}/samples.{extension}'), verbose=verbose)

        if save_experiment is None or save_experiment:
            if verbose >= 2:
                print('Saving experiment file to', dirpath)
            if self.experiment is not None:
                self.experiment.to_yaml(Path(f'{dirpath}/experiment.yaml'))
            elif save_experiment is not None:
                raise ValueError('no experiment data in the Gaze object')

        if save_metadata is None or save_metadata:
            if verbose >= 2:
                print('Saving metadata file to', dirpath)
            if self.metadata:
                with open(Path(f"{dirpath}/metadata.yaml"), 'w', encoding='utf-8') as f:
                    yaml.safe_dump(self.metadata, f, default_flow_style=False)
            elif save_metadata is not None:
                raise ValueError('no metadata in the Gaze object')

        if save_messages is None or save_messages:
            if verbose >= 2:
                print('Saving messages file to', dirpath)
            if self.messages is not None:
                self.save_messages(
                    Path(f"{dirpath}/messages.{extension}"), verbose=verbose,
                )
            elif save_messages is not None:
                raise ValueError('no messages in the Gaze object')

        if save_calibrations is None or save_calibrations:
            if verbose >= 2:
                print('Saving calibrations file to', dirpath)
            if self.calibrations is not None:
                self.save_calibrations(
                    Path(f'{dirpath}/calibrations.{extension}'),
                    verbose=verbose,
                )
            elif save_calibrations is not None:
                raise ValueError('no calibrations in the Gaze object')

        if save_validations is None or save_validations:
            if verbose >= 2:
                print('Saving validations file to', dirpath)
            if self.validations is not None:
                self.save_validations(
                    Path(f'{dirpath}/validations.{extension}'),
                    verbose=verbose,
                )
            elif save_validations is not None:
                raise ValueError('no validations in the Gaze object')

        return self

    def save_events(
            self,
            path: Path,
            *,
            verbose: int = 1,

    ) -> None:
        """Save gaze events to file.

        Data will be saved as the given file.

        Parameters
        ----------
        path: Path
            File to save data.
        verbose: int
            Verbosity level (0: no print output, 1: show progress bar, 2: print saved filepaths)
            (default: 1)

        Raises
        ------
        ValueError
            If file extension in path is not in list of valid extensions.
        """
        events_out = self.events.frame.clone()
        extension = path.suffix[1:]

        if verbose >= 2:
            print('Saving events to ', path)

        if extension == 'feather':
            events_out.write_ipc(path)
        elif extension == 'csv':
            durations_to_ms(events_out).write_csv(path)
        else:
            valid_extensions = ['csv', 'feather']
            raise ValueError(
                f'unsupported file format "{extension}".'
                f'Supported formats are: {valid_extensions}',
            )

    def save_samples(
            self,
            path: Path,
            *,
            verbose: int = 1,
    ) -> None:
        """Save preprocessed gaze files.

        Samples will be saved to the file given by path.

        Parameters
        ----------
        path: Path
            File to save data.
        verbose: int
            Verbosity level (0: no print output, 1: show progress bar, 2: print saved filepaths)
            (default: 1)

        Raises
        ------
        ValueError
            If file extension in path is not in list of valid extensions.
        """
        samples = self.samples
        extension = path.suffix[1:]

        # Unnest list columns if necessary.
        nested_columns = get_nested_columns(samples)
        if extension == 'csv' and nested_columns:
            samples = unnest_list_columns(samples, nested_columns)

        if verbose >= 2:
            print('Saving samples to', path)

        if extension == 'feather':
            samples.write_ipc(path)
        elif extension == 'csv':
            durations_to_ms(samples).write_csv(path)
        else:
            valid_extensions = ['csv', 'feather']
            raise ValueError(
                f'unsupported file format "{extension}".'
                f'Supported formats are: {valid_extensions}',
            )

    def save_messages(
        self,
        path: Path,
        *,
        verbose: int = 1,
    ) -> None:
        """Save messages to file.

        Parameters
        ----------
        path: Path
            File to save data.
        verbose: int
            Verbosity level (0: no print output, 1: show progress bar, 2: print saved filepaths)
            (default: 1)

        Raises
        ------
        ValueError
            If file extension in path is not in list of valid extensions.
        ValueError
            If messages is None.
        """
        if self.messages is None:
            raise ValueError('No messages in the Gaze object')

        extension = path.suffix[1:]

        if verbose >= 2:
            print('Saving messages to', path)

        if extension == 'feather':
            self.messages.write_ipc(path)
        elif extension == 'csv':
            durations_to_ms(self.messages).write_csv(path)
        else:
            valid_extensions = ['csv', 'feather']
            raise ValueError(
                f'unsupported file format "{extension}".'
                f"Supported formats are: {valid_extensions}",
            )

    def save_calibrations(
        self,
        path: Path,
        *,
        verbose: int = 1,
    ) -> None:
        """Save calibrations to file.

        Parameters
        ----------
        path: Path
            File to save data.
        verbose: int
            Verbosity level (0: no print output, 1: show progress bar, 2: print saved filepaths)
            (default: 1)

        Raises
        ------
        ValueError
            If file extension in path is not in list of valid extensions.
        ValueError
            If calibrations is None.
        """
        if self.calibrations is None:
            raise ValueError('No calibrations in the Gaze object')

        extension = path.suffix[1:]

        if verbose >= 2:
            print('Saving calibrations to', path)

        if extension == 'feather':
            self.calibrations.write_ipc(path)
        elif extension == 'csv':
            durations_to_ms(self.calibrations).write_csv(path)
        else:
            valid_extensions = ['csv', 'feather']
            raise ValueError(
                f'unsupported file format "{extension}".'
                f"Supported formats are: {valid_extensions}",
            )

    def save_validations(
        self,
        path: Path,
        *,
        verbose: int = 1,
    ) -> None:
        """Save validations to file.

        Parameters
        ----------
        path: Path
            File to save data.
        verbose: int
            Verbosity level (0: no print output, 1: show progress bar, 2: print saved filepaths)
            (default: 1)

        Raises
        ------
        ValueError
            If file extension in path is not in list of valid extensions.
        ValueError
            If validations is None.
        """
        if self.validations is None:
            raise ValueError('No validations in the Gaze object')

        extension = path.suffix[1:]

        if verbose >= 2:
            print('Saving validations to', path)

        if extension == 'feather':
            self.validations.write_ipc(path)
        elif extension == 'csv':
            durations_to_ms(self.validations).write_csv(path)
        else:
            valid_extensions = ['csv', 'feather']
            raise ValueError(
                f'unsupported file format "{extension}".'
                f"Supported formats are: {valid_extensions}",
            )


def _check_trial_columns(trial_columns: list[str] | None, samples: polars.DataFrame) -> None:
    """Check trial_columns for integrity.

    Parameters
    ----------
    trial_columns: list[str] | None
        The name of the trial columns in the samples data frame.
    samples: polars.DataFrame
        The samples dataframe that is checked for columns.
    """
    if trial_columns:
        # Make sure there are no duplicates in trial_columns, else polars raises DuplicateError.
        if len(set(trial_columns)) != len(trial_columns):
            seen = set()
            dupes = []
            for column in trial_columns:
                if column in seen:
                    dupes.append(column)
                else:
                    seen.add(column)

            raise ValueError(f'duplicates in trial_columns: {", ".join(dupes)}')

        # Make sure all trial_columns exist in samples.
        if len(set(trial_columns).intersection(samples.columns)) != len(trial_columns):
            missing = set(trial_columns) - set(samples.columns)
            raise KeyError(f'trial_columns missing in samples: {", ".join(missing)}')


def _replace_nones_in_split_keys(
        sample_key_dtypes: list[type], events_key_dtypes: list[type],
) -> Callable[[tuple[Any, ...]], tuple[Any, ...]]:
    """Replace None values with comparable surrogates according to specified datatypes."""
    def _surrogate_none(dtype: type) -> float | str:
        """Return a comparable surrogate value for a particular datatype."""
        if dtype in {float, int, bool}:
            return -math.inf
        if dtype == str:
            return ''
        raise TypeError(
            f'dtype {dtype.__name__} not supported as "by" column dtype in split(). '
            f'supported dtypes are str, float, int and bool',
        )

    def _replace_nones_in_key(key: tuple[Any, ...]) -> tuple[Any, ...]:
        """Replace None values with comparable surrogates in a particular key."""
        if None in key:
            return tuple(
                element if element is not None else _surrogate_none(dtype)
                for element, dtype in zip(key, key_dtypes)
            )
        return key

    # Create single list of key dtypes.
    if sample_key_dtypes and events_key_dtypes:
        if sample_key_dtypes != events_key_dtypes:
            raise TypeError(
                '"by" column dtypes do not match between samples and events:'
                f'{[c.__name__ for c in sample_key_dtypes]}'
                f' != {[c.__name__ for c in events_key_dtypes]}',
            )
        key_dtypes = sample_key_dtypes
    elif sample_key_dtypes and not events_key_dtypes:
        key_dtypes = sample_key_dtypes
    else:
        key_dtypes = events_key_dtypes

    return _replace_nones_in_key


def _check_messages(messages: polars.DataFrame) -> None:
    """Check that messages is a polars.DataFrame with the two columns: time and content."""
    if messages is not None:
        if not isinstance(messages, polars.DataFrame):
            raise TypeError(
                "The `messages` must be a polars DataFrame with columns ['time', 'content'], "
                f'not {type(messages)}.',
            )
        required_cols = {'time', 'content'}
        if not required_cols.issubset(set(messages.columns)):
            raise TypeError(
                "The `messages` polars DataFrame must contain the columns ['time', 'content'].",
            )
