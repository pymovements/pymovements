Synthetic
=========

.. currentmodule:: pymovements.synthetic

.. rubric:: Generation Framework

.. autosummary::
    :toctree: api
    :nosignatures:
    :template: class.rst

    EventGenerator
    SampleGenerator
    SampleGeneratorCapabilities
    SignalRepresentation
    InputContractError
    OutputContractError
    EventGeneratorRegistry
    SampleGeneratorRegistry
    Range

.. rubric:: Sample Generators

.. autosummary::
    :toctree: api
    :nosignatures:
    :template: class.rst

    GANSampleGenerator
    GeometricalSampleGenerator
    StatisticalSampleGenerator

.. rubric:: Functions

.. autosummary::
    :toctree: api
    :nosignatures:
    :template: function.rst

    register_generator
    generate_events
    generate_samples
    bridge_gaps
    step_function
    trapezoid
