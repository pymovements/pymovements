============================
 Contributing Documentation
============================

To generate documentation pages, you can install the necessary dependencies using:

.. code:: bash

    pip install -e '.[docs]'

`Sphinx <https://www.sphinx-doc.org>`_ generates the API documentation from the
numpydoc-style docstring of the respective modules/classes/functions.
You can build the documentation locally using the respective tox environment:

.. code:: bash

    tox -e docs

It will appear in the ``build/docs`` directory`.
Please note that in order to reproduce the documentation locally, you may need to install
``pandoc``.
If necessary, please refer to the `installation guide <https://pandoc.org/installing.html>`_ for
detailed instructions.

To rebuild the full documentation use

.. code:: bash

    tox -e docs -- -aE

The GAN tutorial (``docs/source/tutorials/gan-gaze-generation.ipynb``) is committed with its
outputs, as executing it needs TensorFlow, which the documentation build does not install. After
changing it, rerun it on Python 3.13 or older and commit it with the new outputs:

.. code:: bash

    pip install -e '.[docs,tensorflow]'
    jupyter nbconvert --to notebook --execute --inplace docs/source/tutorials/gan-gaze-generation.ipynb

The run downloads the ToyDataset into ``docs/source/tutorials/data``. Delete that folder before you
build the documentation, or Sphinx warns about its README.
