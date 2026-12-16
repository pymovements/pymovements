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
"""Provides AOI geometry helpers for deriving text line and word positions."""
from __future__ import annotations

import polars as pl

from pymovements.events.correction._utils import Axis
from pymovements.events.correction._utils import other_axis


def _line_columns(line_axis: Axis) -> tuple[tuple[str, ...], str]:
    """Return the candidate start columns and the size column along the line axis."""
    if line_axis == 'y':
        return ('start_y', 'top_left_y'), 'height'
    return ('start_x', 'left_x'), 'width'


def _reading_columns(reading_axis: Axis) -> tuple[str, str]:
    """Return the start and size columns along the reading axis."""
    if reading_axis == 'x':
        return 'start_x', 'width'
    return 'start_y', 'height'


def with_line_centers(aois: pl.DataFrame, line_axis: Axis = 'y') -> tuple[pl.DataFrame, str]:
    """Annotate each AOI row with the y-center of the text line it belongs to.

    Lines are identified by 'line_idx' if present, otherwise by the top y-coordinate.
    Assumes that the line of text is vertically centered within each AOI bounding box.

    Parameters
    ----------
    aois: pl.DataFrame
        AOIs dataframe to annotate.
    line_axis: Axis
        Axis along which text lines are stacked. 'y' for horizontal text, 'x' for
        vertical text. (default: 'y')

    Returns
    -------
    tuple[pl.DataFrame, str]
        AOIs dataframe with an added 'line_center' column in original row order, and the
        name of the column identifying lines.

    Raises
    ------
    ValueError
        If the AOIs dataframe lacks the start column or the size column for the line axis.
    """
    candidate_start_columns, size_column = _line_columns(line_axis)
    start_column = next(
        (column for column in candidate_start_columns if column in aois.columns), None,
    )
    if start_column is None:
        raise ValueError(
            'AOIs dataframe requires a '
            f"{' or '.join(repr(column) for column in candidate_start_columns)} column "
            f'to derive text line positions along the {line_axis}-axis.',
        )
    if size_column not in aois.columns:
        raise ValueError(
            f"AOIs dataframe requires a '{size_column}' column to compute text line "
            f'centers along the {line_axis}-axis.',
        )
    line_key = 'line_idx' if 'line_idx' in aois.columns else start_column

    aois_with_line_centers = (
        aois.filter(pl.col(line_key).is_not_null())
        .with_columns(
            (pl.col(start_column) + pl.col(size_column) / 2.0)
            .mean()
            .over(line_key)
            .alias('line_center'),
        )
    )
    return aois_with_line_centers, line_key


def get_lines_of_text_from_aois(
    aois: pl.DataFrame,
    line_axis: Axis = 'y',
    descending: bool = False,
) -> list[float]:
    """Calculate line positions of text based on AOIs.

    Assumes that the line of text is centered within each AOI along the line axis.

    Parameters
    ----------
    aois: pl.DataFrame
        AOIs dataframe to calculate line positions from.
    line_axis: Axis
        Axis along which text lines are stacked. 'y' for horizontal text, 'x' for
        vertical text. (default: 'y')
    descending: bool
        Whether lines are stacked along decreasing coordinates. (default: False)

    Returns
    -------
    list[float]
        Line center coordinates of the text along the line axis, ordered by the stacking
        direction.
    """
    aois_with_line_centers, line_key = with_line_centers(aois, line_axis)
    return (
        aois_with_line_centers
        .unique(subset=line_key)
        .sort('line_center', descending=descending)['line_center']
        .to_list()
    )


def get_word_locations_from_aois(
    aois: pl.DataFrame,
    line_axis: Axis = 'y',
    character_level: bool = False,
    word_column: str | None = None,
) -> pl.Series:
    """Calculate word center locations from AOIs for DTW-based drift algorithms.

    Following the word position convention of Carr et al. :cite:p:`Carr2022`, the
    y-coordinate of each word is the center of the text line the word belongs to, not the
    center of the word's own bounding box. This keeps the y-coordinates identical to the
    line positions returned by get_lines_of_text_from_aois.

    With ``character_level=True``, the AOIs are aggregated to one location per word via
    the ``word_column`` column, spanning from the first to the last character of the word.
    Directly adjacent repetitions of the same word within a line cannot be distinguished
    and are aggregated into a single word location.

    Parameters
    ----------
    aois: pl.DataFrame
        AOIs dataframe to calculate word locations from.
    line_axis: Axis
        Axis along which text lines are stacked. 'y' for horizontal text, 'x' for
        vertical text. The line position of each word is derived along this axis.
        (default: 'y')
    character_level: bool
        Set to True when the AOIs are finer than words, e.g. one row per character. The
        AOIs are then aggregated to one location per word via the ``word_column`` column,
        which must be provided and present. If False, each AOI row yields its own
        location. (default: False)
    word_column: str | None
        Name of the column identifying the words to aggregate character-level AOIs by.
        Required when ``character_level`` is True, otherwise unused. (default: None)

    Returns
    -------
    pl.Series
        Series of [x, y] word center locations.

    Raises
    ------
    ValueError
        If ``character_level`` is True but the AOIs dataframe has no ``word_column``
        column.
    """
    if character_level and word_column not in aois.columns:
        raise ValueError(
            f"character_level is True, but the AOIs dataframe has no '{word_column}' "
            'column to aggregate the character-level AOIs by.',
        )

    aois_with_line_centers, line_key = with_line_centers(aois, line_axis)
    reading_axis = other_axis(line_axis)
    reading_start, reading_size = _reading_columns(reading_axis)
    reading_center = pl.col(reading_start) + pl.col(reading_size) / 2.0
    size = pl.col(reading_size)
    line_center = pl.col('line_center')
    x_expr = reading_center if reading_axis == 'x' else line_center
    y_expr = line_center if line_axis == 'y' else reading_center

    if character_level:
        word_run = pl.struct([pl.col(line_key), pl.col(word_column)]).rle_id()
        aggregated = (
            aois_with_line_centers
            .group_by(word_run.alias('word_run'), maintain_order=True)
            .agg(
                (
                    pl.col(reading_start).min()
                    + (pl.col(reading_start) + size).max()
                ).alias('__reading_center'),
                line_center.first().alias('__line_center'),
            )
        )
        x_expr = pl.col('__reading_center') if reading_axis == 'x' else pl.col('__line_center')
        y_expr = pl.col('__line_center') if line_axis == 'y' else pl.col('__reading_center')
        return aggregated.select(
            pl.concat_list([x_expr, y_expr]).alias('word_location'),
        ).to_series()

    return aois_with_line_centers.select(
        pl.concat_list([x_expr, y_expr]).alias('word_location'),
    ).to_series()


def has_word_x_coords(aois: pl.DataFrame) -> bool:
    """Check if word X coordinates are available in the aois DataFrame."""
    return 'start_x' in aois.columns and 'end_x' in aois.columns


def normalize_aois(aois: pl.DataFrame) -> pl.DataFrame:
    """Derive missing AOI geometry columns from the available ones.

    Derives 'height' from 'start_y' and 'end_y', 'width' from 'start_x' and 'end_x',
    and 'end_x' from 'start_x' and 'width', whenever the derived column is missing but
    its sources are present.

    Parameters
    ----------
    aois: pl.DataFrame
        AOIs dataframe to normalize.

    Returns
    -------
    pl.DataFrame
        AOIs dataframe with derived geometry columns.
    """
    derived_columns = []
    if 'height' not in aois.columns and {'start_y', 'end_y'} <= set(aois.columns):
        derived_columns.append((pl.col('end_y') - pl.col('start_y')).alias('height'))
    if 'width' not in aois.columns and {'start_x', 'end_x'} <= set(aois.columns):
        derived_columns.append((pl.col('end_x') - pl.col('start_x')).alias('width'))
    if 'end_x' not in aois.columns and {'start_x', 'width'} <= set(aois.columns):
        derived_columns.append((pl.col('start_x') + pl.col('width')).alias('end_x'))
    if derived_columns:
        aois = aois.with_columns(derived_columns)
    return aois


def count_text_lines(
    aois: pl.DataFrame,
    word_locations: pl.Series | None,
    line_axis: Axis = 'y',
) -> int | None:
    """Count the text lines of a trial, or None if no line information is available."""
    candidate_start_columns, size_column = _line_columns(line_axis)
    has_line_info = (
        any(column in aois.columns for column in candidate_start_columns)
        and size_column in aois.columns
    )
    if has_line_info:
        return len(get_lines_of_text_from_aois(aois, line_axis))
    if word_locations is not None:
        index = 1 if line_axis == 'y' else 0
        return word_locations.cast(pl.List(pl.Float64)).list.get(index).n_unique()
    return None


def has_word_coords(aois: pl.DataFrame, line_axis: Axis = 'y') -> bool:
    """Check whether word locations can be derived from the aois dataframe."""
    reading_start, reading_size = _reading_columns(other_axis(line_axis))
    return (
        reading_start in aois.columns
        and reading_size in aois.columns
        and any(column in aois.columns for column in _line_columns(line_axis)[0])
        and _line_columns(line_axis)[1] in aois.columns
    )
