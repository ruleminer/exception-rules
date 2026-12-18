Automated testing
=================

The `test suite <https://github.com/ruleminer/exception-rules/tree/main/tests>`_
checks whether fitting a model produces the expected rule set. Each test loads
an ARFF dataset, fits the model, and compares the resulting rule set with a
reference rule set loaded from JSON. These checks cover rule induction.
They do not measure predictive accuracy or runtime.

The five tests use the following datasets.

* `Classification <https://github.com/ruleminer/exception-rules/blob/main/tests/classification/test_ruleset.py>`_
  uses Iris and Mushroom.
* `Regression <https://github.com/ruleminer/exception-rules/blob/main/tests/regression/test_ruleset.py>`_
  uses Concrete and Body Fat.
* `Survival analysis <https://github.com/ruleminer/exception-rules/blob/main/tests/survival/test_ruleset.py>`_
  uses BHS.

The repository includes the
`datasets and reference rule sets <https://github.com/ruleminer/exception-rules/tree/main/tests/resources>`_
and the `loading functions <https://github.com/ruleminer/exception-rules/blob/main/tests/loaders.py>`_.

Continuous integration and compatibility
----------------------------------------

On each push, the
`GitHub Actions workflow <https://github.com/ruleminer/exception-rules/blob/main/.github/workflows/unittests-on-push.yml>`_
installs the package and runs the suite on ``ubuntu-latest``.
The `compatibility matrix <https://github.com/ruleminer/exception-rules/blob/main/.github/workflows/unittests-on-push.yml#L8-L11>`_
defines separate jobs for Python 3.10, 3.11, 3.12, 3.13, and 3.14.
See the `workflow runs <https://github.com/ruleminer/exception-rules/actions/workflows/unittests-on-push.yml>`_
for the results of each job.

Running the tests locally
-------------------------

From the repository root, run the same installation and test commands as CI
in a virtual environment. The package dependencies are listed in
`setup.py <https://github.com/ruleminer/exception-rules/blob/main/setup.py>`_.

.. code-block:: console

   $ python -m pip install .
   $ python -m unittest discover ./tests
