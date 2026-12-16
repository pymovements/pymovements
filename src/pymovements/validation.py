# Copyright (c) 2026 The pymovements Project Authors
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
"""Shared validation results."""
from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Result of a single validation check.

    Attributes
    ----------
    code : str
        Short identifier, e.g. ``'trial_columns_exist'``.
    severity : str
        One of ``'pass'``, ``'warning'``, ``'fail'``, or ``'error'``.
        See the notes section for the semantics of each class.
    message : str
        Human-readable description of the outcome.
    sources : list[str]
        File paths of source files that were checked.

    Notes
    -----
    On the meaning of each severity class:

    - ``'pass'``: the check ran and the data satisfied the criterion
    - ``'fail'``: the check ran but the data did not satisfy a required criterion
    - ``'warning'``: the check ran but the data did not satisfy a warning-level criterion
    - ``'error'``: a precondition for the check was not met so the check could not be performed.

    Examples
    --------
    >>> from pymovements import CheckResult
    >>> r = CheckResult('time_column_exists', 'pass', 'OK')
    >>> r.severity
    'pass'
    """

    code: str
    severity: str
    message: str
    sources: list[str] = field(default_factory=list)
