===================
 Review Guidelines
===================

These guidelines describe what we check when reviewing a pull request to pymovements.

pymovements is scientific software used by research labs. Silently wrong numbers are the worst
failure mode, worse than a crash. When a claim about correctness can be checked against the math,
the code or a hand-computed example, check it. Many of our users are researchers rather than
software engineers, so a clear API and good docstrings carry real weight.

Many pull requests come from students and first-time contributors. Review firmly on substance and
explain the reason behind a convention, so that the contributor learns the rule and not only the
fix. Mark uncertainty as uncertainty: a wrong confident comment costs more than an honest
question. A review that finds nothing says so plainly.

Before You Start
----------------

- Review the current state of the pull request.
- Check CI first. Spend no findings on failures CI already reports, but explain the cause of a
  confusing failure if the diff shows it.
- Read the existing review threads. Verify earlier findings instead of raising them again, and
  report a finding that came back as a regression.
- Judgment calls that an earlier review round accepted (naming, structure, style) stay settled
  unless there is new evidence.
- A contribution that falls short of the :ref:`Use of Generative AI <use-of-generative-ai>` policy
  may be declined with a link to the policy, without investigating which tools the author used.

Maintainer Commits
------------------

Maintainers often add commits on top of a contributor's work to make a pull request ready for
merging.

- Check the commit authors first and review the two sets separately, so that no finding is
  attributed to the wrong author.
- Review the contributor's changes first, then the maintainer's changes, opened by a short summary
  of what they did. The summary lets the contributor see what was changed on top of their work.
- A maintainer cannot approve their own commits. If these changes are substantial (rework, new
  helpers, behavior changes, as opposed to typo, lint or docs fixes), another maintainer reviews
  them.

Numerical and Algorithmic Changes
---------------------------------

- Check units and coordinate conventions (pixels or degrees of visual angle, screen origin).
- Check whether an operation applies per trial or stimulus, or globally, when trial columns exist.
- Require at least one test with a known input and an expected output that can be verified by
  hand. A test that only shows the code runs does not establish that an algorithm is correct.
- The expected value of a test is an independent literal or hand computation. If it is built
  through the same code path as the implementation (the same rounding, the same helper), the test
  hides the error it should catch.

Edge Cases in Gaze and Event Code
---------------------------------

- Look for these cases:

  - empty frames
  - all-NaN or partly NaN samples
  - a single row or fixation
  - monocular and binocular column layouts
  - several trials or stimuli in one frame
  - missing optional columns

- An unhandled case fails loudly with a clear error message instead of returning wrong values.
- Functions leave arrays, dictionaries and DataFrames passed in by the caller unchanged. They copy
  the input or build a new object.
- Functions work regardless of the key order of a dictionary.

API Consistency
---------------

- Naming, signature style, and whether a method modifies in place or returns a new object match
  the neighboring methods.
- New public API is exported in the relevant ``__init__.py``.
- Conversion or validation logic used in several places lives in one shared helper, so the copies
  cannot drift apart.
- ``@overload`` signatures actually narrow the type under mypy.
- A change in behavior of an existing signature needs a justification. Could an existing call
  behave differently?

Deprecations
------------

- A deprecation starts with a warning in the release that introduces it, and removal follows five
  minor releases later (for example deprecated in v0.26.1, removed in v0.31.0).
- The warning names the removal version, and a test using ``assert_deprecation_is_removed``
  covers it.
- The pull request description opens with a ⚠️ Deprecation section in the shape defined in
  :ref:`creating-pull-requests`.
- The pull request carries the ``deprecation`` label, next to ``enhancement`` when it also adds a
  feature.

Tests
-----

- Patch coverage is 100%. Maintainers do not merge below that. When the reviewed state is the
  pushed head, read the coverage from CI and the Codecov comment, and name the uncovered lines.
  For commits that are not pushed yet the Codecov report is out of date, so map each changed
  line, error branches included, to a test that runs it.
- Tests go through the public API. A new test that calls an underscore-prefixed function is
  rewritten to reach the same code path through the public entry point, mocking at the external
  boundary (network, file system) rather than at the private helper. Existing tests of private
  functions are legacy, not a license to add more.
- Test functions are free of ``if``/``else``, since a branching test hides which path ran. Each
  branch becomes its own ``pytest.mark.parametrize`` case with an explicit expected value, or its
  own test function. Fixtures may contain logic, and complex fixture logic gets its own tests in
  ``tests/fixtures/<name>_fixtures_test.py``.
- Error tests assert the error message, not only the exception type.
- New lines are ideally covered without ``tests/unit/dataset/dataset_test.py``, which is slow. A
  line that only this module covers wants a targeted test. When ``dataset_test.py`` catches a
  regression, add a fast unit test that pins it as well.
- Integration tests in ``tests/integration/`` download real datasets and run in the release
  workflow. Run them locally only for a dataset whose ``sources`` the pull request changes, and
  only for that dataset.

Documentation
-------------

- Linters already check the numpydoc structure and the completeness of Parameters, Returns and
  Raises. Review what they cannot check: user-facing API has a usage example, and docstrings state
  units and coordinate conventions where they matter.
- A new public property has its own entry in the ``Attributes`` section of the class docstring, in
  definition order.
- User-visible changes update the pages under ``docs/source/``.
- Invite a first-time contributor to add themselves to ``CITATION.cff`` before the merge, so that
  they are credited in the next release.
- Changes to ``CITATION.cff``: every author has an ``orcid``. The maintainer block comes first in
  its fixed order, then contributors alphabetically by family name and given names, and the last
  entry is always Jäger, Lena A. A common mistake is a new entry appended at the very end.

Dependencies
------------

- A new entry in ``dependencies`` of ``pyproject.toml`` has a justification in the pull request
  description. Check whether the package belongs in an extra instead, whether the lower bound is
  the oldest version the code works with, and that there is no upper bound.
- A heavy package (scipy, matplotlib, scikit-learn, PIL) imported at the top of a module that
  ``import pymovements`` loads fails ``tests/unit/import_test.py``. Ask for the import to move
  into the function that uses it. A new heavy package is added to the test's list.
- A package from an extra is imported through ``import_optional_dependency``, and the call sits on
  the code path that needs the package. A check on a branch that works without the package breaks
  callers that worked before.
- Tests for code behind an extra go through the public function with the boundary mocked
  (``sys.modules`` for a missing package, ``importlib.metadata.version`` for the version check).
  The helper is called directly only for the ``ValueError`` on a name the extra does not declare.
- A change to the extras updates the Optional Dependencies section of the installation guide, and
  the pull request description states it.
- A new extra follows the naming in the :doc:`Maintainer Guidelines <maintainer-guidelines>` and
  is listed in ``all``.

polars
------

- Where a row-wise ``map_elements`` call or a Python loop could be a vectorized expression, name
  the expression.
- Watch for silent dtype changes, especially in time columns.

Benchmarks
----------

- The ``pytest-benchmark`` check benchmarks the head of the pull request and its merge-base with
  ``main`` on the same runner and fails when a benchmark gets more than 1.5 times slower. This
  comparison is the regression check, and a failed check is a CI finding, not a review finding.
- The `benchmark history chart <https://pymovements.github.io/pymovements/benchmarks/>`_ is
  indicative only. Its points come from shared runners of varying speed, so a jump on the chart
  alone is not a finding. Verify it against the pull request comparison or by running both
  commits locally with ``tox -e benchmark`` on the same machine.
- A performance claim in the pull request description is checked like a correctness claim. Ask for
  the numbers from the comparison, and when no benchmark in ``tests/benchmark`` covers the changed
  code path, ask for one.

Severity
--------

- **Blocker**: wrong results, corrupted fixtures, a broken public API, a behavior change without
  justification, a new algorithm without a hand-verifiable test, patch coverage below 100%.
- **Should-fix**: missing edge-case tests, missing documentation, error messages that are not
  asserted, avoidable row-wise polars operations, a new required dependency without justification
  or with an upper bound, an eager import of a heavy package.
- **Nit**: what a linter enforces is not worth a comment.

After the Review
----------------

A pull request that is ready for review waits for a reviewer, and a draft waits for its author.
This keeps the list of pull requests that need a review accurate.

- A review with at least one Blocker or Should-fix finding that the author has to address is
  submitted as "Request changes". A review with only nits or questions is submitted as "Comment"
  or "Approve", whichever saves a review round.
- After a "Request changes" review, the reviewing maintainer converts the pull request to a draft.
  This applies to every pull request, including those opened by maintainers.
- The review ends with one sentence telling the author that the pull request is now a draft and
  that they mark it ready for review once the findings are addressed.
- The author marks the pull request ready for review when it needs another review. Mentioning the
  reviewer in a comment is optional.
