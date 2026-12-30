.. -*- mode: rst -*-

.. _{{ data['name'] }}:

{{ data['name'] }}
-------------------------------------------------

{{ data['long_name'] }}

{{ data['description'] }}


How to Download
^^^^^^^^^^^^^^^

.. code-block:: python

    import pymovements as pm

    # Initialize the dataset object with its name
    # Specify your local directory for saving and loading data
    dataset = pm.Dataset('{{ data['name'] }}', path='path/to/your/data/directory')

    # Download the dataset and extract all archives.
    dataset.download()

    # Load the dataset into memory for processing
    dataset.load()

{% if data.get('citations') %}

How to Cite
^^^^^^^^^^^

.. dataset-citations:: {{ data['name'] }}

.. code-block:: bibtex

    {{ data['citations'] | map('trim') | join('\n\n') | indent(4, false) }}

{% endif %}
