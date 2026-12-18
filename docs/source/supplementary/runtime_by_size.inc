.. Generated from docs/supplementary/latex/sections/runtime_by_size.tex; edit the LaTeX source.

Dataset size and induction time
-------------------------------

.. _runtime-by-size:

The dataset-level analysis combines fitting CPU times with the dimensions
of the 49 classification, 48 regression, and 25 survival benchmark datasets.
For each dataset and method, the median CPU time across the retained matched
cross-validation folds serves as its representative fitting time.

:math:`M` is the number of rows (observations) in the full dataset, while :math:`N`
is the number of descriptive columns before encoding. For classification
and regression, :math:`N` excludes the target column. For survival analysis,
:math:`N` excludes survival_time, survival_status, and the optional group column,
in accordance with the induction pipeline. The comparison uses training
partitions containing approximately 90% of the full dataset per fold,
rather than the full dataset. Tree denotes the task-specific decision tree,
Rules the learner without exception search, and Exceptions the
exception-enabled learner. Results are sorted by :math:`M`, then :math:`N`.

.. csv-table:: Spearman rank correlations between dataset-level median fitting CPU time and dataset dimensions.
   :header: Task,Method,Datasets,":math:`\rho(t,M)`",":math:`\rho(t,N)`"
   :widths: 1, 1, 1, 1, 1

   Classification,Tree,49,0.557,0.843
   Classification,RuleKit,49,0.674,0.519
   Classification,Rules,49,0.658,0.461
   Classification,Exceptions,49,0.571,0.367
   Regression,Tree,48,0.362,0.825
   Regression,RuleKit,48,0.897,0.390
   Regression,Rules,48,0.864,0.302
   Regression,Exceptions,48,0.849,0.326
   Survival analysis,Tree,25,0.290,0.540
   Survival analysis,RuleKit,25,0.293,0.385
   Survival analysis,Rules,25,0.333,0.222
   Survival analysis,Exceptions,25,0.317,0.198

Spearman correlations use average ranks for ties and quantify separate
associations with :math:`M` and :math:`N` within each task and method. They do not adjust
for the other dimension, attribute cardinality, rule-search complexity, or
censoring. These are descriptive comparisons across different datasets,
rather than a controlled scaling experiment or an estimate of algorithmic
complexity.

For the exception-enabled learner, the association with row count is
strongest in regression (:math:`\rho=0.849`), followed by classification
(:math:`\rho=0.571`) and survival analysis (:math:`\rho=0.317`). The associations
with the number of descriptive attributes are weaker in the corresponding
tasks (0.326, 0.367, and 0.198, respectively). The following tables present
the dataset-level median CPU times used in the correlation calculations
and the number of retained folds for each dataset.

Classification datasets
~~~~~~~~~~~~~~~~~~~~~~~

.. csv-table:: Classification: dataset dimensions, number of retained matched folds, and median fitting CPU times in seconds.
   :header: Dataset,:math:`M`,:math:`N`,Folds,Tree,RuleKit,Rules,Exceptions
   :widths: 1, 1, 1, 1, 1, 1, 1, 1

   ``contact-lenses``,24,4,10,0.006,0.021,0.005,0.006
   ``labor``,57,16,10,0.012,0.085,0.033,0.094
   ``zoo``,101,16,10,0.013,0.100,0.034,0.037
   ``echocardiogram``,131,11,10,0.008,0.105,0.179,1.263
   ``hayes-roth``,132,4,10,0.006,0.397,0.019,0.042
   ``lymph``,148,18,10,0.015,0.134,0.107,0.250
   ``iris``,150,4,10,0.005,0.070,0.041,0.304
   ``hepatitis``,155,19,10,0.015,0.294,0.268,1.096
   ``wine``,178,13,10,0.007,0.097,0.354,2.605
   ``flag``,194,28,10,0.018,0.303,0.564,1.729
   ``autos``,205,25,10,0.016,0.352,1.975,13.112
   ``sonar``,208,60,10,0.021,0.310,7.687,46.535
   ``glass``,214,9,9,0.007,0.266,1.375,7.319
   ``audiology``,226,69,10,0.041,0.635,0.514,1.457
   ``prnn-synth``,250,2,10,0.005,0.105,0.197,1.368
   ``heart-statlog``,270,13,10,0.008,0.492,0.886,3.220
   ``breast-cancer``,286,9,10,0.014,0.159,0.182,0.395
   ``hungarian-heart-disease``,294,13,10,0.010,0.322,0.571,3.822
   ``cleveland``,303,13,10,0.010,0.338,1.721,6.234
   ``heart-c``,303,13,10,0.013,0.818,1.113,5.299
   ``ecoli``,336,7,10,0.006,0.217,0.925,8.645
   ``primary-tumor``,339,17,10,0.016,0.249,0.431,0.918
   ``bupa-liver-disorders``,345,6,10,0.006,0.310,1.685,7.025
   ``ionosphere``,351,34,10,0.015,0.319,3.188,20.769
   ``horse-colic``,368,22,10,0.020,0.657,1.046,4.200
   ``auto-mpg``,398,7,10,0.008,0.449,1.605,11.637
   ``vote``,435,16,10,0.016,0.134,0.061,0.244
   ``cylinder-bands``,540,35,10,0.030,0.836,6.131,29.442
   ``kdd-synthetic-control``,600,60,10,0.034,3.054,52.129,348.796
   ``balance-scale``,625,4,10,0.006,0.312,0.386,3.185
   ``soybean``,683,35,10,0.041,0.357,0.642,3.126
   ``credit-a``,690,15,10,0.019,0.628,3.412,22.325
   ``breast-w``,699,9,10,0.007,0.298,0.363,2.289
   ``diabetes``,768,8,10,0.008,0.942,12.233,47.967
   ``vehicle``,846,18,10,0.012,0.785,20.038,122.145
   ``anneal``,898,38,10,0.047,1.650,1.178,2.892
   ``tic-tac-toe``,958,9,10,0.016,0.219,0.629,2.809
   ``mammographic-masses``,961,5,10,0.009,0.206,0.922,7.668
   ``credit-g``,1000,20,10,0.029,1.289,10.375,53.133
   ``yeast``,1484,8,10,0.009,1.067,21.904,88.366
   ``car``,1728,6,10,0.019,0.412,0.725,1.175
   ``titanic``,2201,3,10,0.014,0.124,0.126,0.297
   ``segment``,2310,19,10,0.022,3.220,106.671,1481.175
   ``seismic-bumps``,2584,18,10,0.030,2.978,77.595,116.268
   ``splice``,3190,60,10,0.214,0.597,9.281,53.545
   ``kr-vs-kp``,3196,36,10,0.124,1.372,2.808,5.811
   ``hypothyroid``,3772,29,10,0.101,1.388,8.016,42.634
   ``sick-euthyroid``,3772,29,10,0.105,1.772,16.982,57.576
   ``mushroom``,8124,22,10,0.179,1.555,1.714,2.385

Regression datasets
~~~~~~~~~~~~~~~~~~~

.. csv-table:: Regression: dataset dimensions, number of retained matched folds, and median fitting CPU times in seconds.
   :header: Dataset,:math:`M`,:math:`N`,Folds,Tree,RuleKit,Rules,Exceptions
   :widths: 1, 1, 1, 1, 1, 1, 1, 1

   ``longley``,16,6,10,0.005,0.023,0.038,0.078
   ``gascons``,27,4,10,0.004,0.027,0.082,0.192
   ``bolts``,40,7,10,0.005,0.051,0.100,0.250
   ``diabetes``,43,2,10,0.004,0.032,0.109,0.285
   ``elusage``,55,2,10,0.005,0.021,0.062,0.142
   ``pollution``,60,15,10,0.009,0.116,1.043,2.888
   ``mbagrade``,61,2,10,0.006,0.029,0.058,0.140
   ``pyrim``,74,27,10,0.011,0.125,0.194,0.458
   ``kidney``,76,5,10,0.006,0.092,0.234,0.631
   ``auto93``,93,22,10,0.013,0.535,1.251,3.423
   ``concrete``,103,9,10,0.006,0.124,1.534,2.278
   ``cloud``,108,6,10,0.008,0.107,0.793,2.248
   ``fruitfly``,125,4,10,0.006,0.121,0.275,0.719
   ``echomonths``,130,9,10,0.008,0.149,1.308,3.929
   ``veteran``,137,7,10,0.007,0.129,0.376,1.009
   ``fishcatch``,158,7,10,0.007,0.131,1.396,4.164
   ``auto-price``,159,15,10,0.009,0.315,1.679,4.214
   ``servo``,167,4,10,0.008,0.071,0.086,0.181
   ``triazines``,186,60,10,0.017,0.427,0.905,2.340
   ``lowbwt``,189,9,10,0.009,0.136,0.453,1.084
   ``pharynx``,195,11,10,0.010,0.411,0.835,1.957
   ``pwlinear``,200,10,10,0.007,0.163,0.319,0.696
   ``machine``,209,6,10,0.005,0.119,0.590,1.475
   ``cpu``,209,7,10,0.009,0.170,0.911,2.219
   ``bodyfat``,252,14,10,0.009,0.604,10.237,30.774
   ``breasttumor``,286,9,10,0.012,0.758,0.900,2.275
   ``cholesterol``,303,13,10,0.010,0.836,2.869,7.382
   ``ozone``,330,8,10,0.007,0.731,3.977,10.530
   ``baseball``,337,16,10,0.009,0.960,11.906,29.952
   ``dee``,365,6,10,0.007,0.396,13.259,38.048
   ``auto-mpg``,398,7,10,0.008,1.859,3.940,10.540
   ``pbc``,418,18,10,0.013,1.695,21.100,62.006
   ``ele-1``,495,2,10,0.006,0.240,3.253,8.068
   ``housing``,506,13,10,0.010,1.599,24.289,76.137
   ``forestFires``,517,12,10,0.008,1.006,8.661,20.968
   ``meta``,528,21,10,0.015,0.643,1.939,4.736
   ``sensory``,576,11,10,0.012,0.769,1.180,2.688
   ``strike``,625,6,10,0.007,1.170,6.707,17.125
   ``stock``,950,9,10,0.009,3.096,41.378,91.006
   ``laser``,993,4,10,0.007,2.363,25.122,61.090
   ``compressive``,1030,8,10,0.008,4.008,54.825,60.177
   ``mortgage``,1049,15,10,0.014,18.912,241.801,681.207
   ``treasury``,1049,15,10,0.014,19.969,266.977,709.363
   ``ele-2``,1056,4,10,0.006,0.243,1.890,4.099
   ``friedman``,1200,5,10,0.008,17.954,273.031,254.302
   ``wizmir``,1461,9,10,0.009,4.529,61.728,143.621
   ``wankara``,1609,9,10,0.010,6.976,89.597,203.113
   ``plastic``,1650,2,10,0.006,1.985,17.022,41.060

Survival analysis datasets
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. csv-table:: Survival analysis: dataset dimensions, number of retained matched folds, and median fitting CPU times in seconds.
   :header: Dataset,:math:`M`,:math:`N`,Folds,Tree,RuleKit,Rules,Exceptions
   :widths: 1, 1, 1, 1, 1, 1, 1, 1

   ``BHS``,75,12,10,0.008,1.624,5.269,25.496
   ``lac_selected``,86,113,10,0.045,4.658,280.926,424.924
   ``bmt-ch``,187,35,10,0.025,0.523,23.590,114.490
   ``przeszczepy``,187,37,10,0.026,0.612,23.676,114.931
   ``Melanoma``,205,7,10,0.012,0.275,13.760,64.761
   ``cancer``,228,7,10,0.008,0.312,20.988,109.159
   ``mgus``,241,9,10,0.012,0.443,33.323,91.739
   ``csb-ch07-halibut``,294,5,10,0.009,0.247,9.513,24.865
   ``unemployed``,300,6,10,0.012,0.524,15.022,74.268
   ``pbc``,418,17,10,0.029,0.953,141.452,541.958
   ``zinc``,431,55,10,0.031,1.166,35.646,228.608
   ``Rossi``,432,60,10,0.054,1.316,14.326,28.683
   ``whas1``,481,7,10,0.012,0.299,33.891,115.321
   ``whas500``,500,13,6,0.019,0.603,69.397,211.131
   ``follic``,541,4,8,0.014,1.109,30.788,129.835
   ``uis``,575,13,10,0.015,1.563,26.571,89.725
   ``GBSG2``,686,8,10,0.025,1.102,92.894,255.032
   ``hd``,865,6,10,0.017,0.332,14.833,71.521
   ``std``,877,21,10,0.020,1.315,44.363,130.096
   ``csb-ch15-lung``,1032,7,10,0.014,0.369,3.101,7.693
   ``lung``,1032,7,10,0.014,0.343,3.107,8.666
   ``actg320``,1151,11,10,0.019,2.996,153.105,637.107
   ``csb-ch12-nursing``,1601,5,10,0.017,1.543,52.732,230.671
   ``TRACE``,1878,6,10,0.067,3.852,466.552,2151.481
   ``wcgs``,3154,10,10,0.052,13.478,452.988,680.596
