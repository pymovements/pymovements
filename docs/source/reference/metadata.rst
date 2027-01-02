Metadata
========

.. currentmodule:: pymovements

.. autosummary::
    :toctree: api
    :nosignatures:
    :template: class.rst

    Experiment
    Screen
    EyeTracker

Repeated EyeLink message metadata
---------------------------------

For EyeLink ASC files, :py:func:`pymovements.gaze.from_asc` can extract recurring
custom messages without adding trial-dependent columns to the gaze samples.
Use a pattern dictionary with ``repeat=True`` to preserve every match:

.. code-block:: python

    import pymovements as pm

    gaze = pm.gaze.from_asc(
        'recording.asc',
        metadata_patterns=[
            {'pattern': r'CONDITION (?P<condition>\w+)', 'repeat': True},
        ],
    )

    # For messages "MSG 1000 CONDITION A" and "MSG 1200 10 CONDITION B":
    # gaze.metadata['condition'] == [
    #     {'timestamp': 1000.0, 'value': 'A'},
    #     {'timestamp': 1190.0, 'value': 'B'},
    # ]

Timestamps are milliseconds on the EyeLink clock, with the message offset
subtracted. Entries appear in file order, even if corrected timestamps
are equal or decrease. Named capture group values remain strings, while
a pattern with explicit ``key`` and ``value`` retains the supplied value.
An unmatched repeated key has an empty list. Existing patterns without
``repeat=True`` still retain their first match. A repeated key cannot also
be a scalar pattern key or a built-in metadata key. Explicit values passed
through the loader's ``metadata`` argument take precedence.
