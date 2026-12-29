Splitters
=========
DeepChem :code:`dc.splits.Splitter` objects are a tool to meaningfully
split DeepChem datasets for machine learning testing. The core idea is
that when evaluating a machine learning model, it's useful to creating
training, validation and test splits of your source data. The training
split is used to train models, the validation is used to benchmark
different model architectures. The test is ideally held out till the
very end when it's used to gauge a final estimate of the model's
performance.

The :code:`dc.splits` module contains a collection of scientifically
aware splitters. In many cases, we want to evaluate scientific deep
learning models more rigorously than standard deep models since we're
looking for the ability to generalize to new domains. Some of the
implemented splitters here may help.

.. contents:: Contents
    :local:

General Splitters
-----------------

RandomSplitter
^^^^^^^^^^^^^^

.. autoclass:: deepchem.splits.RandomSplitter
  :members:
  :inherited-members:
  :exclude-members: __init__


RandomGroupSplitter
^^^^^^^^^^^^^^^^^^^

**Checking for overlap between splits**

Suppose each molecule has two measurements and you want to predict
properties of **new molecules**. A random split of rows can put one
measurement in training and the other in the test set. Checking row
indices alone will miss this overlap.

Assign one molecule identifier to each row, in dataset order. In this
example, both measurements of molecule A have the same identifier.

.. doctest::

   >>> import deepchem as dc
   >>> import numpy as np
   >>> groups = np.repeat(["A", "B", "C", "D", "E"], 2)
   >>> dataset = dc.data.NumpyDataset(np.arange(10).reshape(-1, 1))
   >>> def shared_groups(splitter):
   ...     train, valid, test = splitter.split(
   ...         dataset, frac_train=0.6, frac_valid=0.2, frac_test=0.2, seed=0)
   ...     a, b, c = (set(groups[rows]) for rows in (train, valid, test))
   ...     return (a & b) | (a & c) | (b & c)
   >>> sorted(shared_groups(dc.splits.RandomSplitter()))
   ['A', 'B', 'C', 'D']
   >>> shared_groups(dc.splits.RandomGroupSplitter(groups))
   set()

The empty set means no molecule appears in more than one split.
The splitter applies the fractions to groups, so unequal group sizes
can give different proportions of rows.

.. autoclass:: deepchem.splits.RandomGroupSplitter
  :members:
  :inherited-members:

RandomStratifiedSplitter
^^^^^^^^^^^^^^^^^^^^^^^^

.. autoclass:: deepchem.splits.RandomStratifiedSplitter
  :members:
  :inherited-members:
  :exclude-members: __init__

SingletaskStratifiedSplitter
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autoclass:: deepchem.splits.SingletaskStratifiedSplitter
  :members:
  :inherited-members:

IndexSplitter
^^^^^^^^^^^^^

.. autoclass:: deepchem.splits.IndexSplitter
  :members:
  :inherited-members:
  :exclude-members: __init__

SpecifiedSplitter
^^^^^^^^^^^^^^^^^

.. autoclass:: deepchem.splits.SpecifiedSplitter
  :members:
  :inherited-members:

TaskSplitter
^^^^^^^^^^^^

.. autoclass:: deepchem.splits.TaskSplitter
  :members:
  :inherited-members:


Molecule Splitters
------------------

ScaffoldSplitter
^^^^^^^^^^^^^^^^

.. autoclass:: deepchem.splits.ScaffoldSplitter
  :members:
  :inherited-members:
  :exclude-members: __init__

MolecularWeightSplitter
^^^^^^^^^^^^^^^^^^^^^^^

.. autoclass:: deepchem.splits.MolecularWeightSplitter
  :members:
  :inherited-members:
  :exclude-members: __init__

MaxMinSplitter
^^^^^^^^^^^^^^

.. autoclass:: deepchem.splits.MaxMinSplitter
  :members:
  :inherited-members:
  :exclude-members: __init__

ButinaSplitter
^^^^^^^^^^^^^^

.. autoclass:: deepchem.splits.ButinaSplitter
  :members:
  :inherited-members:

FingerprintSplitter
^^^^^^^^^^^^^^^^^^^

.. autoclass:: deepchem.splits.FingerprintSplitter
  :members:
  :inherited-members:
  :exclude-members: __init__

Base Splitter (for develop)
----------------------------

The :code:`dc.splits.Splitter` class is the abstract parent class for
all splitters. This class should never be directly instantiated.

.. autoclass:: deepchem.splits.Splitter
  :members:
