.. Generated from docs/supplementary/latex/sections/computational_efficiency.tex; edit the LaTeX source.

Computational efficiency
========================

.. _supplement-computational-efficiency:

This section presents a computational evaluation of exception rule induction
for classification, regression, and survival analysis. For each task, the
comparison includes the exception-enabled learner, its counterpart without
exception search, RuleKit, and a task-specific decision tree. Classification
additionally includes a separate parameter-sensitivity study.

Experimental environment and timing methodology
-----------------------------------------------

The comparative experiments were conducted on a Dell PowerEdge R7525 server
equipped with two AMD EPYC 7H12 processors, providing a total of 128 physical
CPU cores, 1 TiB of DDR4-3200 RAM, and two NVIDIA A100 PCIe GPUs, each with
80 GB of GPU memory. The server was equipped with a 6.4 TB NVMe SSD and
operated under Ubuntu Server.

The comparative evaluation used 10-fold cross-validation, with fitting times
recorded separately for each fold. Each model was therefore fitted on a
training partition comprising approximately 90% of the corresponding dataset.
Timing measurements from the individual folds capture variation associated
with different training partitions as well as variation in execution;
they are not independent repeated measurements of an identical training set. The experiments were executed concurrently. To reduce the influence of
concurrent execution on the reported timings, the evaluation uses CPU process
time (``process_time``) rather than elapsed wall-clock time
(``raw_time``) or calling-thread CPU time (``thread_time``).

The timing interval covers the model wrapper's ``fit`` call, including
preprocessing inside the tree wrappers and estimator construction,
fitting, and conversion to package rules inside the RuleKit wrapper.
Dataset loading, fold creation, subsequent prediction or evaluation, and
result export are excluded.

The comparisons use dataset--fold pairs for which fitting times are
available for all four methods. The four prediction variants of the
exception-enabled classification learner share a single model fit, whose
CPU time is counted once per dataset and fold. The evaluation comprises
1956 classification, 1920 regression, and 976 survival fitting-time
observations across the four methods (4852 observations in total).

For each method, the mean, median, first and third quartiles (Q1 and Q3),
minimum, and maximum are calculated directly from the individual
retained fold measurements. Quartiles use linear interpolation.
Consequently, these statistics capture variability across datasets and
across folds. To separately characterise within-dataset variability,
the last column of each table (Med. IQR) reports the median across datasets
of their individual within-dataset interquartile ranges. All times are in
seconds. For the dataset-level analysis in :ref:`the section <runtime-by-size>`,
one representative fitting time per dataset and method is obtained by taking
the median over its retained folds.

Classification
--------------

Parameter sensitivity
~~~~~~~~~~~~~~~~~~~~~

The table below summarises median induction times across parameter settings.

.. _execution-times:

.. csv-table:: Median classification exception-rule generation times (seconds).
   :header: mincov,theta = 0.6,theta = 0.7,theta = 0.8,theta = 0.9
   :widths: 1, 1, 1, 1, 1

   5,66,86,23,4
   0.1,22,9,3,2

The absolute-coverage setting is slower at every tested threshold. Within a
setting the runtime is not monotonic in theta: with mincov 5, the median rises
from 66 to 86 seconds before falling. The number of candidate refinements and
early stopping affect runtime in addition to dataset dimensions.

Comparison with other induction methods
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Four methods are compared on the same 49 classification datasets, with 489
matched folds per method (1956 fitting-time observations). RulesClassifier
and ExceptionRulesClassifier denote the learners without and with exception
search, respectively. The comparison uses a minimum new coverage of five,
C2 induction quality, and a five-condition rule-growth limit; the
classification tree has maximum depth five.

.. _tab:classification-fitting-times:

.. csv-table:: Classification: fitting CPU times in seconds
   :header: Method,Mean,Median,Q1,Q3,Min,Max,Med. IQR
   :widths: 1, 1, 1, 1, 1, 1, 1, 1

   DecisionTreeClassifier,0.029,0.015,0.008,0.023,0.005,0.218,0.0001
   RuleKit,0.768,0.396,0.202,0.894,0.019,10.556,0.1487
   RulesClassifier,7.863,0.935,0.339,3.903,0.004,121.693,0.0958
   ExceptionRulesClassifier,53.976,3.951,1.216,28.077,0.004,1590.694,1.0819

The median fitting CPU time rises from 0.935 seconds without exception
search to 3.951 seconds with it, corresponding to a ratio of approximately
4.23 between the aggregate medians. The median within-dataset IQR is
0.096 seconds without exception search and 1.082 seconds with it. The
classification tree and RuleKit have lower aggregate median fitting CPU
times than both learners. The largest exception-enabled fitting CPU time
is 1590.694 seconds on fold 1 of ``segment``. The large difference
between the mean and median indicates markedly heterogeneous computational
costs across the retained folds and datasets.

Regression
----------

.. _training-times:

The regression comparison covers 48 datasets, with all ten folds available
for each of the four methods (480 fitting-time measurements per method;
1920 in total). The timed methods are the regression learner with and
without exception search, RuleKit, and DecisionTreeRegressor. Rule growth
and tree depth are limited to five.

.. _tab:regression-fitting-times:

.. csv-table:: Regression: fitting CPU times in seconds
   :header: Method,Mean,Median,Q1,Q3,Min,Max,Med. IQR
   :widths: 1, 1, 1, 1, 1, 1, 1, 1

   DecisionTreeRegressor,0.009,0.008,0.006,0.010,0.004,0.121,0.0003
   RuleKit,2.092,0.417,0.124,1.360,0.013,22.851,0.1365
   RulesRegressor,24.991,1.482,0.400,12.181,0.030,295.360,0.1461
   ExceptionRulesRegressor,54.384,3.865,1.049,33.863,0.062,778.041,0.3669

Exception search increases the median fitting CPU time from 1.482 to
3.865 seconds, corresponding to a ratio of approximately 2.61 between the
aggregate medians. The median within-dataset IQR increases from 0.146 to
0.367 seconds. The tree and RuleKit have lower aggregate median fitting CPU
times. The maximum CPU time for the exception-enabled learner is 778.041
seconds on fold 4 of ``treasury``. The differences in computational
cost reflect the additional candidate search and statistical checks
associated with exception induction, together with implementation
differences; they should not be read as an isolated measurement of
algorithmic complexity.

Survival analysis
-----------------

.. _execution-times-1:

:ref:`the table <tab:survival-fitting-times>` summarises 976 fitting-time records
from 25 datasets. A total of 244 matched folds is retained per method.
Rule growth and survival-tree depth are limited to five.

.. _tab:survival-fitting-times:

.. csv-table:: Survival analysis: fitting CPU times in seconds
   :header: Method,Mean,Median,Q1,Q3,Min,Max,Med. IQR
   :widths: 1, 1, 1, 1, 1, 1, 1, 1

   SurvivalTree,0.024,0.017,0.013,0.027,0.007,0.097,0.0003
   RuleKit,1.843,0.867,0.409,1.624,0.134,20.782,0.2446
   RulesSurvival,87.771,25.779,14.565,70.161,3.083,999.889,3.7627
   ExceptionRulesSurvival,289.969,114.448,63.101,241.102,6.795,3168.669,26.6673

Exception search increases the median fitting CPU time from 25.779 to
114.448 seconds. The ratio of the unrounded medians is approximately 4.44.
The median within-dataset IQR is 3.763 seconds without exception search and
26.667 seconds with it, indicating greater variability across folds for
the exception-enabled learner. The survival tree and RuleKit have lower
aggregate median fitting CPU times than the two rule learners.

Exception rule induction can be computationally demanding on individual
datasets. The longest survival fit occurred on fold 10 of ``TRACE``.
It required 3168.669 CPU seconds (52.8 CPU minutes) with exception search
and 646.337 CPU seconds (10.8 CPU minutes) without it. On this fold,
enabling exception search added approximately 42 CPU minutes to a single
fit. The maximum fitting times with exception search also reached
26.5 CPU minutes for classification and 13.0 CPU minutes for regression.
The additional cost of searching for and evaluating candidate exceptions
can limit the feasibility of repeated fitting, particularly during
cross-validation or hyperparameter tuning.

Across the three tasks, differences between means and medians reflect
substantial variability in computational costs across datasets and folds.
The reported median ratios are ratios of aggregate medians, not medians
of individual paired slowdowns. In particular, CPU times should not be
interpreted as end-to-end elapsed training times.

.. include:: runtime_by_size.inc
