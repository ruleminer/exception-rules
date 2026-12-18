.. Generated from docs/supplementary/latex/sections/exception_rules_comparison.tex; edit the LaTeX source.

Comparison with existing exception rule mining approaches
=========================================================

.. _sec:related_exception_approaches:

Existing exception rule mining approaches differ in the strategies employed to explore the search space and in the criteria used to assess the interestingness or reliability of exceptions. Although exception rule mining has also been extensively studied in the context of association rules, where exceptions may be identified without a predefined target variable, the comparison below focuses on approaches applicable to decision rules, i.e., rules whose conclusions refer to a designated target variable.  Conventional rule learners that do not explicitly represent exceptions are excluded from the comparison.

Several of the reviewed publications describe experimental implementations of their algorithms. However, the reviewed publications do not identify publicly accessible and reusable implementations of these specific algorithms that would enable a reproducible head-to-head comparison with ``exception-rules``. Reimplementing the algorithms from their published descriptions would require implementation choices that could affect the results. Moreover, differences in the definitions of exceptions and in the supported learning tasks complicate the design of a common evaluation protocol. We therefore provide a qualitative comparison based on the original publications rather than a quantitative benchmark. :ref:`the table <tab:exception_capabilities>` summarizes the supported learning tasks, data handling capabilities, experimental scope, and software availability. :ref:`the table <tab:exception_methodology>` compares the rule definitions, search strategies, evaluation criteria, and methodological limitations.

.. _tab:exception_capabilities:

.. csv-table:: Comparison of supported tasks, data handling, empirical evaluation, and software availability.
   :header: Method,Supported tasks Cl.,Supported tasks Reg.,Supported tasks Surv.,Data handling Nom.,Data handling Numerical attributes,Data handling Missing values,Datasets,Public code
   :widths: 1, 1, 1, 1, 1, 1, 1, 1, 1

   MEPRO [suzukiShimura1996]_,X,--,--,X,Discrete input,NR,1,NR
   MEPROUX [suzuki1996unexpected]_,X,--,--,X,Discretization,Encoded as category†,2,NR
   PEDRE [suzuki1997pedre]_,X,--,--,X,Discrete input,Encoded as category†,1,NR
   Relative interestingness [hussain2000relative]_,X,--,--,X,Discrete input,Encoded as category†,2,NR
   Evolutionary exception discovery [vashishtha2013evolutionary]_,X,--,--,X,Discrete input,NR,4,NR
   ACO-based exception discovery [ratnoo2018aco]_,X,--,--,X,MDL discretization,NR,10,NR
   ``exception-rules`` (this work),**X**,**X**,**X**,**X**,Yes (native),Yes,**122**,Yes (MIT)

Cl.: classification; Reg.: regression; Surv.: survival analysis;
Nom.: nominal attributes. X: supported within the stated scope;
--: outside the stated scope; NR: not reported in the reviewed
publication (not evidence of lack of support or nonexistence of code).
†Published examples contain the missing-value marker
as an attribute value; general missing-data handling is not established.
Dataset counts refer to the datasets explicitly identified in the
experimental results of the cited publications. The 122 datasets
for exception-rules comprise 49 classification, 48 regression,
and 25 survival analysis datasets.

.. _tab:exception_methodology:

.. csv-table:: Comparison of exception rule definitions, search strategies, rule evaluation criteria, and methodological limitations. Limitations include both those discussed in the original publications and restrictions implied by the stated formulation or algorithm.
   :header: Method,Exception rule definition,Search strategy,Rule evaluation criteria,Main limitations
   :widths: 1, 1, 1, 1, 1

   MEPRO [suzukiShimura1996]_,":math:`A\to X`, :math:`A\land B\to Y`, :math:`Y\ne X`.",Depth-first search with branch-and-bound.,Average compressed entropy product (ACEP).,Discrete input; bounded search depth; no explicit constraint on the reference rule.
   MEPROUX [suzuki1996unexpected]_,CR--ER pair with constraints on :math:`B\to Y`.,Depth-first search with branch-and-bound.,ACEP and stochastic unexpectedness constraints.,Discrete input; depth and number of pairs specified by the user.
   PEDRE [suzuki1997pedre]_,CR--ER pair with a probabilistic upper bound on the confidence of :math:`B\to Y`.,Depth-first search with statistically derived stopping criteria.,Probabilistic support and confidence bounds using normal approximations.,Discrete input; relies on distributional approximations and specified thresholds.
   Relative interestingness [hussain2000relative]_,":math:`A\to X`, :math:`A\land B\to\neg X`, :math:`B\to\neg X`; candidates generated from :math:`A\to X` and :math:`B\to X`.",Apriori followed by pairing commonsense rules and evaluating candidate exceptions.,"Support, confidence, relative interestingness.",Candidate space depends on mined frequent patterns; discrete itemsets.
   Evolutionary approach [vashishtha2013evolutionary]_,Intra-class and inter-class exceptions to default rules.,Two-stage genetic algorithm: rule induction and exception discovery by mutation.,"Precision, coverage and exception-specific thresholds.",Stochastic search; parameter sensitivity; constrained exception precision.
   ACO-based approach [ratnoo2018aco]_,IF--THEN--UNLESS classification rules with alternative class conclusions.,Ant colony optimization and sequential covering with exception-term evaluation.,Classification rule quality and exception-specific thresholds.,Stochastic search; discretization; individual exception terms.
   ``exception-rules``,":math:`A\to X`, :math:`B\to X`, :math:`A\land B\to Y`; extended to numerical and survival outcomes.",Separate-and-conquer with integrated reference and exception search.,"Precision, C2, variability bands, Mann--Whitney U and log-rank criteria, depending on task.",Non-exhaustive search; restricted triplet structure; parameter sensitivity; exploratory statistical screening.

CR: commonsense rule; ER: exception rule; RR: reference rule. :math:`A` and :math:`B` denote premises, and :math:`X` and :math:`Y` denote different categorical outcomes in the classification formulation. The regression and survival formulations use the outcome-specific criteria defined in the preceding sections.

Exception rule definitions
--------------------------

Early approaches represent exceptions as pairs consisting of a commonsense rule :math:`A\to X` and a more specific rule :math:`A\land B\to Y`, where :math:`Y\ne X`. Suzuki and Shimura [suzukiShimura1996]_ introduced an information-theoretic criterion for assessing such pairs. MEPROUX [suzuki1996unexpected]_ additionally constrains the probability of :math:`Y` given :math:`B` to avoid easily predictable exceptions, whereas PEDRE [suzuki1997pedre]_ evaluates their reliability using probabilistic estimates of support and confidence.

The approach of Hussain et al. [hussain2000relative]_ is particularly related to the classification formulation considered in this work. Its formal definition includes the reference rule :math:`B\to\neg X`, which should have low support and/or low confidence. In the proposed mining algorithm, this requirement is operationalized by searching for two commonsense rules, :math:`A\to X` and :math:`B\to X`, from which candidate exceptions are constructed. Thus, the use of two rules sharing the same conclusion has a precedent in the literature. In ``exception-rules``, the compatible outcomes of the two parent rules and the deviation of their intersection are explicit components of the rule definition across all three learning tasks.

Other classification-oriented approaches permit different types of exceptions. Vashishtha et al. [vashishtha2013evolutionary]_ distinguish intra-class exceptions, which describe unusual characteristics without changing the predicted class, from inter-class exceptions, which change the class conclusion. Ratnoo et al. [ratnoo2018aco]_ represent classification rules and their exceptions using the IF--THEN--UNLESS framework.

In contrast to methods that also admit intra-class exceptions, ``exception-rules`` focuses on a particular interaction-oriented structure. The CR and RR describe compatible outcomes under the task-specific criteria, whereas their intersection exhibits different behavior. This requirement makes the resulting structure interpretable in a consistent manner across the supported tasks, but restricts the range of discoverable exceptional patterns. In particular, it does not establish a causal interaction.

Search strategies and data handling
-----------------------------------

The reviewed methods employ different search strategies. Information-theoretic and probabilistic approaches use depth-first search with pruning [suzukiShimura1996]_ [suzuki1996unexpected]_ [suzuki1997pedre]_. The relative interestingness approach generates candidate exceptions by pairing previously discovered commonsense rules [hussain2000relative]_. Evolutionary and swarm intelligence approaches use stochastic optimization to induce classification rules and discover their exceptions [vashishtha2013evolutionary]_ [ratnoo2018aco]_. The related study of Pathak and Vashistha [pathak2015nature]_ discusses nature-inspired rule mining and proposes a modification of cAnt-MinerPB for exception discovery; it is not counted as a separately evaluated algorithm in the tables.

The algorithms implemented in ``exception-rules`` employ separate-and-conquer induction. During the growth of a commonsense rule, the algorithm searches for an additional premise satisfying the reference and exception rule criteria. Unlike approaches that first enumerate frequent itemsets or candidate commonsense rules, this strategy integrates exception discovery into rule induction. Candidate conditions are generated from nominal attribute values and numerical thresholds between adjacent distinct observed values. Consequently, global discretization of numerical attributes is not required. The search is heuristic, however, and does not guarantee discovery of every triplet satisfying the definition.

Supported learning tasks and related approaches
-----------------------------------------------

The earlier exception rule mining methods reviewed in Tables :ref:`tab:exception_capabilities` and :ref:`tab:exception_methodology` address categorical outcomes. Some discover descriptive patterns with categorical conclusions, whereas others induce classification models with explicit exceptions. ``exception-rules`` applies a common triplet representation to classification, regression, and survival analysis. For classification, exceptions change the class conclusion. For regression, exceptions are identified through deviations of subgroup means from the descriptive variability bands of the two parent rules, together with additional statistical screening. For survival analysis, exceptions concern differences in empirical survival distributions, with right-censored observations accounted for by Kaplan--Meier estimation.

Exception rule mining is related to subgroup discovery, contrast set mining, emerging pattern mining, and exceptional model mining [kraljNovak2009survey]_ [lemmerich2014]_ [furnkranzKliegr2015]_. These approaches seek descriptions of subsets exhibiting unusual or contrasting target characteristics or model properties. Some support numerical targets and more complex target models, and implementations such as VIKAMINE are described in the literature [lemmerich2014]_. Their existence should therefore be distinguished from software availability for the dedicated exception rule mining algorithms listed in :ref:`the table <tab:exception_capabilities>`. The distinguishing objective of the present formulation is to identify an exceptional intersection of two parent subgroups with compatible outcomes, rather than merely a subgroup that deviates from a selected reference population or model.

Software availability and reproducibility
-----------------------------------------

To the best of our knowledge, no publicly available implementations
of the reviewed exception rule mining algorithms could be identified.
Furthermore, the original publications do not provide sufficient
algorithmic and implementation details to enable their faithful
reimplementation. Consequently, independently reconstructed
implementations would require additional assumptions and design
decisions that could affect the experimental results and the fairness
of the comparison.

For these reasons, we provide a qualitative comparison based on
the original publications, focusing on supported learning tasks,
exception rule definitions, search strategies, rule evaluation
criteria, data handling capabilities, and the scope of empirical
evaluation.
