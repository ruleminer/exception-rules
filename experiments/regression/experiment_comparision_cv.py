import os
import re
import sys


BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

sys.path.append(BASE_DIR)
sys.path.append(os.path.join(BASE_DIR, "exception_rules"))
sys.path.append(os.path.join(BASE_DIR, "exception_rules", "decision_rules"))
sys.path.append(os.path.join(BASE_DIR, "experiments", "rulekit-algorithm"))
sys.path.append(os.path.join(BASE_DIR, "experiments", "scikit-algorithm"))


import numpy as np
import pandas as pd
import time
from sklearn.metrics import balanced_accuracy_score, accuracy_score
import psutil
from scipy.io import arff

from exception_rules.decision_rules.measures import *


import warnings
warnings.filterwarnings('ignore')


from exception_rules.regression.algorithm import ExceptionRulesRegressor

import logging

from exception_rules.measures import *
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from regression_tree_algorithm import DecisionTreeAlgorithm

from rulekit_algorithm_regression import RuleKitAlgorithm

class Experiment:


    def __init__(self):
        self.logger = logging.getLogger("my_logger")
        self.logger.setLevel(logging.INFO)

    def _get_models(self):

      
        algorithm_rer = ExceptionRulesRegressor(mincov=5, induction_measure="c2", max_growing = 5, find_exceptions=False)
        algorithm_rer_with_exceptions = ExceptionRulesRegressor(mincov=5, induction_measure="c2", max_growing = 5, find_exceptions=True)
        algorithm_rulekit = RuleKitAlgorithm(minsupp_new = 5, max_growing = 5)
        decision_tree = DecisionTreeAlgorithm(max_depth=5)


        return {
                "algorithm_rulekit": algorithm_rulekit,
                "algorithm_rer": algorithm_rer,
                "algorithm_rer_with_exceptions": algorithm_rer_with_exceptions,
                "decision_tree": decision_tree

                }


    
    def _get_stats(self, model, model_name):

        rules = model.rules
        stats = dict()

        liczb_wyjatkow = 0
        for rule in rules:
            if rule.exception_rule is not None:
                liczb_wyjatkow += 1
        stats["liczba_wyjatkow"] = liczb_wyjatkow



        conditions_sum = 0
        for rule in rules:
            rule = str(rule)
            preimse, consequence = rule.split("THEN")
            conditions = preimse.split("AND")
            conditions_sum += len(conditions)

        stats["liczba_regul"] = len(rules)
        stats["suma_warunkow"] = conditions_sum

        if len(rules) == 0:
            # brak reguł: średnie są nieokreślone, NaN jest pomijany przy uśrednianiu po foldach
            self.logger.warning(f"{model_name}: model nie znalazł żadnej reguły")
            stats["srednia_dlugosc_reguly"] = np.nan
            stats["avg_precision"] = np.nan
            stats["avg_coverage"] = np.nan
            return stats

        stats["srednia_dlugosc_reguly"] = conditions_sum / len(rules)

        model_stats = model.calculate_ruleset_stats()
        stats["avg_precision"] = model_stats["avg_precision"]
        stats["avg_coverage"] = model_stats["avg_coverage"]

        return stats



    def _save_rules(self, model, model_name, dataset, fold, X_train, y_train, type=None):
        if type is None:
            path = self.results_path + f"{dataset}/{model_name}/fold_{fold}/"
        else:
            path = self.results_path + f"{dataset}/{model_name}_{type}/fold_{fold}/"
        os.makedirs(path, exist_ok=True)
        if model_name == "decision_tree":
                    rules = model.get_rules_text()
                    with open(path + "rules.txt", "w+") as file:
                        for i, rule in enumerate(rules):
                            file.write(f"\nCR {i}: {str(rule)}\n")

        else:
            rules = model.rules
            with open(path + "rules.txt", "w+") as file:
                for i, rule in enumerate(rules):
                    file.write(f"\nCR {i}: {str(rule)}\n")
                    if rule.exception_rule is not None:
                        file.write(f"RR {i}: {rule.reference_rule}\n")
                        file.write(f"ER {i}: {rule.exception_rule}\n")
                        self._draw_histograms(rule, i, path, X_train, y_train)

    def _draw_histograms(self, rule, i, path, X, y):    
        
        X = X.to_numpy()
        y = y.to_numpy()
    
        er_covered = np.where(rule.exception_rule.premise._calculate_covered_mask(X) == 1)[0]
        cr_covered = np.where(rule.premise._calculate_covered_mask(X) == 1)[0]
        rr_covered = np.where(rule.reference_rule.premise._calculate_covered_mask(X) == 1)[0]

        y_er = y[er_covered]
        y_cr = y[cr_covered]
        y_rr = y[rr_covered]

        # Liczba binów dobrana na podstawie liczby elementów w y
        bins = int(np.sqrt(len(y)))

        # Tworzenie histogramu
        plt.figure(figsize=(10, 6))
        plt.hist(y, bins=bins, alpha=0.5, label='y', color='blue', edgecolor='black')
        plt.hist(y_cr, bins=bins, alpha=0.5, label='y_cr', color='green', edgecolor='black')
        plt.hist(y_rr, bins=bins, alpha=0.5, label='y_rr', color='purple', edgecolor='black')
        plt.hist(y_er, bins=bins, alpha=1, label='y_er', color='red', edgecolor='black')


        self.plot_stats(y, 'blue', 'y')
        self.plot_stats(y_er, 'red', 'y_er')
        self.plot_stats(y_cr, 'green', 'y_cr')
        self.plot_stats(y_rr, 'purple', 'y_rr')

        text_er_cr = self.mann_whitney_test(y_er, y_cr, 'y_er', 'y_cr')
        text_er_rr = self.mann_whitney_test(y_er, y_rr, 'y_er', 'y_rr')
        text_cr_rr = self.mann_whitney_test(y_cr, y_rr, 'y_cr', 'y_rr')

        # plt.figtext(0, 0.06, text_cr_rr, fontsize=10)
        # plt.figtext(0, 0.03, text_er_cr, fontsize=10)
        # plt.figtext(0, 0.00, text_er_rr, fontsize=10)


        plt.legend()
        plt.xlabel('Wartości')
        plt.ylabel('Częstość')
        plt.title(text_cr_rr + ", " + text_er_cr + ", " + text_er_rr)
        plt.savefig(path + f"histogram_{i}.png")
        plt.close()

    # Obliczanie i oznaczanie średniej oraz odchylenia standardowego
    def plot_stats(self, data, color, label):
        mean = np.mean(data)
        std = np.std(data)
        plt.axvline(mean, color=color, linestyle='dashed', linewidth=2, label=f'{label} mean')
        plt.axvline(mean - std, color=color, linestyle='dotted', linewidth=1, label=f'{label} ± std')
        plt.axvline(mean + std, color=color, linestyle='dotted', linewidth=1)


    # Testy statystyczne Manna-Whitneya
    def mann_whitney_test(self, sample1, sample2, label1, label2):
        stat, p_value = mannwhitneyu(sample1, sample2)
        significance = 'statistically insignificant'
        if p_value < 0.05:
            significance = 'statistically significant'
        # if p_value < 0.01:
        #     significance = '**'
        # if p_value < 0.001:
        #     significance = '***'
        return f'{label1} vs {label2}: p_val = {p_value:.5f}'

    def _evaluate_rules(self, ruleset, dataset, X, y):

        rules = ruleset.rules

        evaluation_df = pd.DataFrame()

        rules_dict = dict()
        CR_number = 0
        for rule in rules:
            if rule.exception_rule is not None: 
                
                rules_dict["dataset"] = dataset
                rules_dict["CR_number"] = CR_number

                rules_dict["CR"] = str(rule)
                rules_dict["RR"] = str(rule.reference_rule)
                rules_dict["ER"] = str(rule.exception_rule)


                er_covered = np.where(rule.exception_rule.premise._calculate_covered_mask(X) == 1)[0]
                cr_covered = np.where(rule.premise._calculate_covered_mask(X) == 1)[0]
                rr_covered = np.where(rule.reference_rule.premise._calculate_covered_mask(X) == 1)[0]
 
                cr_filtered = cr_covered[~np.isin(cr_covered, er_covered)]
                rr_filtered = rr_covered[~np.isin(rr_covered, er_covered)]
 
                y_er = y[er_covered]
                y_cr = y[cr_filtered]
                y_rr = y[rr_filtered]
 
                stat, p_cr_rr = mannwhitneyu(y_cr, y_rr)
                stat, p_er_cr = mannwhitneyu(y_er, y_cr)
                stat, p_er_rr = mannwhitneyu(y_er, y_rr)
 
                rules_dict["CR_vs_RR_p_value"] = p_cr_rr
                rules_dict["ER_vs_CR_p_value"] = p_er_cr
                rules_dict["ER_vs_RR_p_value"] = p_er_rr

                evaluation_df_tmp = pd.DataFrame(rules_dict, index=[0])

                evaluation_df = pd.concat([evaluation_df, evaluation_df_tmp], axis=0)
              
                CR_number+=1

        if evaluation_df.shape[0] == 0:
            return None
        
        return evaluation_df
    

    def _get_folds(self, dataset_path: str) -> list:
        """Zwraca posortowane numery foldów na podstawie plików <n>-train.arff / <n>-test.arff."""
        files = os.listdir(dataset_path)
        train_folds = {int(m.group(1)) for f in files if (m := re.fullmatch(r"(\d+)-train\.arff", f))}
        test_folds = {int(m.group(1)) for f in files if (m := re.fullmatch(r"(\d+)-test\.arff", f))}

        if not train_folds and not test_folds:
            raise FileNotFoundError(f"Brak plików <n>-train.arff / <n>-test.arff w {dataset_path}")
        if train_folds != test_folds:
            raise FileNotFoundError(
                f"Niekompletne pary train/test w {dataset_path}, foldy: {sorted(train_folds ^ test_folds)}"
            )
        return sorted(train_folds)

    def _load_arff(self, path: str):
        df = pd.DataFrame(arff.loadarff(path)[0])
        # code to change encoding of the file
        tmp_df = df.select_dtypes([object])
        if len(tmp_df.columns) > 0:
            tmp_df = tmp_df.stack().str.decode("utf-8").unstack()
            for col in tmp_df:
                df[col] = tmp_df[col].replace({'?': None})
        return df.drop(columns=["class"]), df["class"]

    def _summarize_folds(self, results: pd.DataFrame) -> pd.DataFrame:
        """Średnia i odchylenie standardowe po foldach dla każdej pary (zbiór, model)."""
        grouped = results.groupby(["dataset", "model"], sort=False)
        metrics = [c for c in results.columns if c not in ("dataset", "model", "fold")]
        summary = grouped[metrics].agg(["mean", "std"])
        summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
        summary.insert(0, "n_folds", grouped["fold"].nunique())
        return summary.reset_index()

    def run_experiments(self, datasets_path: str, results_path: str):

        self.results_path = results_path
        self.datasets_path = datasets_path

        datasets = sorted(
            d for d in os.listdir(datasets_path) if os.path.isdir(os.path.join(datasets_path, d))
        )
        # sprawdzamy komplet plików dla wszystkich zbiorów przed startem obliczeń
        folds = {dataset: self._get_folds(os.path.join(datasets_path, dataset)) for dataset in datasets}

        results = pd.DataFrame()
        for dataset in datasets:
            for fold in folds[dataset]:
                # nowe instancje modeli dla każdego foldu
                for model_name, model in self._get_models().items():
                    experiment_result = self._run_experiment(dataset, fold, model_name, model)
                    results = pd.concat([results, experiment_result], axis=0, ignore_index=True)

        # wyniki dla każdego foldu osobno
        results.to_csv(results_path + "exceptions_folds_ALL.csv", index=False)
        # wyniki uśrednione po foldach
        self._summarize_folds(results).to_csv(results_path + "exceptions_summary_ALL.csv", index=False)

    def _run_experiment(self, dataset: str, fold: int, model_name: str, model) -> pd.DataFrame:

        logging_path = self.results_path + dataset
        os.makedirs(logging_path, exist_ok=True)
        # Tworzymy i konfigurujemy FileHandler
        file_handler = logging.FileHandler(logging_path +'/log.log')
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))

        self.logger.addHandler(file_handler)


        self.logger.info(f"**********Starting experiment for {dataset} (fold {fold}) with {model_name}**********")

        fold_path = os.path.join(self.datasets_path, dataset, str(fold))
        self.X_train, self.y_train = self._load_arff(f"{fold_path}-train.arff")
        self.X_test, self.y_test = self._load_arff(f"{fold_path}-test.arff")

        results = dict()

        print(f"{dataset} [fold {fold}]: {model_name}")
        start_time_process = time.process_time()
        start_time_thread = time.thread_time()
        start_time_raw = time.time()
        model = model.fit(self.X_train, self.y_train)
        end_time_process = time.process_time()
        end_time_thread = time.thread_time()
        end_time_raw = time.time()

        results["dataset"] = dataset
        results["model"] = model_name
        results["fold"] = fold
        results["thread_time"] = end_time_thread - start_time_thread
        results["process_time"] = end_time_process - start_time_process
        results["raw_time"] = end_time_raw - start_time_raw

        if model_name== "algorithm_rulekit":
            ruleset = model 
        elif model_name == "decision_tree":
            ruleset = model
        else:
            ruleset = model.ruleset


        results_df = self._get_results_for_algorithm(ruleset, model_name, results,self.X_train, self.y_train, self.X_test, self.y_test, dataset, fold)

        results_df.to_csv(
            self.results_path + "exceptions_folds.csv", index=False, header=False, mode="a"
        )

        self.logger.info(f"************************Finished experiment for {dataset} (fold {fold}) with {model_name}************************")
        self.logger.info(f"*************************************************************************************************************************")
        self.logger.info(f"*************************************************************************************************************************")
        self.logger.info(f"*************************************************************************************************************************")
        self.logger.removeHandler(file_handler)
        return results_df
    


    def _get_results_for_algorithm(self, ruleset, model_name, results, X_train, y_train, X_test, y_test, dataset, fold):

        if model_name == "decision_tree":
            stats = ruleset.get_rules_statistics(simplify_onehot=True)
            results["liczba_regul"] = stats["liczba_regul"]
            results["liczba_wyjatkow"] = 0
            results["srednia_dlugosc_reguly"] = stats["srednia_dlugosc_reguly"]
            results["suma_warunkow"] = stats["suma_warunkow"]
            results["avg_precision"] = 0
            results["avg_coverage"] = 0

        else:
            stats = self._get_stats(ruleset, model_name) 
            results["liczba_regul"] = stats["liczba_regul"]
            results["liczba_wyjatkow"] = stats["liczba_wyjatkow"]
            results["srednia_dlugosc_reguly"] = stats["srednia_dlugosc_reguly"]
            results["suma_warunkow"] = stats["suma_warunkow"]
            results["avg_precision"] = stats["avg_precision"]
            results["avg_coverage"] = stats["avg_coverage"]



        train_predictions = ruleset.predict(X_train)
        test_predictions = ruleset.predict(X_test)

        results["rmse_train"] = root_mean_squared_error(y_train, train_predictions)
        results["rmse_test"] = root_mean_squared_error(y_test, test_predictions)
        results["mae_train"] = mean_absolute_error(y_train, train_predictions)
        results["mae_test"] = mean_absolute_error(y_test, test_predictions)

        self._save_rules(ruleset, model_name, dataset, fold, X_train, y_train)

        results_df = pd.DataFrame(results, index=[0])

        return results_df

if __name__ == "__main__":


    datasets_path = "./experiments/data/regression/cv-10/"
    results_path = "./experiments/regression/results/comparision_cv10/"

    os.makedirs(results_path, exist_ok=True)

    experiment = Experiment()


    experiment.run_experiments(datasets_path, results_path)
