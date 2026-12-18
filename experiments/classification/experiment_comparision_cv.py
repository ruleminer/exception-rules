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
from sklearn.metrics import balanced_accuracy_score, accuracy_score, f1_score, precision_score, recall_score
import psutil
from scipy.io import arff

from exception_rules.decision_rules.measures import *


import warnings
warnings.filterwarnings('ignore')


from exception_rules.classification.algorithm import ExceptionRulesClassifier


import logging

from exception_rules.measures import *
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from classification_tree_algorithm import DecisionTreeClassificationAlgorithm

from rulekit_algorithm_classification import RuleKitAlgorithm

class Experiment:


    def __init__(self):
        self.logger = logging.getLogger("my_logger")
        self.logger.setLevel(logging.INFO)

    def _get_models(self):

      
        algorithm_cer = ExceptionRulesClassifier(mincov=5, induction_measure="c2", max_growing = 5, find_exceptions=False)
        algorithm_cer_with_exceptions = ExceptionRulesClassifier(mincov=5, induction_measure="c2", max_growing = 5, find_exceptions=True)
        algorithm_rulekit = RuleKitAlgorithm(minsupp_new = 5, max_growing = 5)
        decision_tree = DecisionTreeClassificationAlgorithm(max_depth=5)


        return {
                "algorithm_rulekit": algorithm_rulekit,
                "algorithm_cer": algorithm_cer,
                "algorithm_cer_with_exceptions": algorithm_cer_with_exceptions,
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

    def _load_arff(self, path: str, dataset: str):
        df = pd.DataFrame(arff.loadarff(path)[0])
        # code to change encoding of the file
        tmp_df = df.select_dtypes([object])
        if len(tmp_df.columns) > 0:
            tmp_df = tmp_df.stack().str.decode("utf-8").unstack()
            for col in tmp_df:
                if dataset != "anneal":
                    df[col] = tmp_df[col].replace({'?': None})
                else:
                    df[col] = tmp_df[col]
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

        datasets = datasets[19:]  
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
        self.X_train, self.y_train = self._load_arff(f"{fold_path}-train.arff", dataset)
        self.X_test, self.y_test = self._load_arff(f"{fold_path}-test.arff", dataset)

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



        results_df = self._get_results_for_algorithm(model, model_name, results,self.X_train, self.y_train, self.X_test, self.y_test, dataset, fold)

        results_df.to_csv(
            self.results_path + "exceptions_folds.csv", index=False, header=False, mode="a"
        )

        self.logger.info(f"************************Finished experiment for {dataset} (fold {fold}) with {model_name}************************")
        self.logger.info(f"*************************************************************************************************************************")
        self.logger.info(f"*************************************************************************************************************************")
        self.logger.info(f"*************************************************************************************************************************")
        self.logger.removeHandler(file_handler)
        return results_df
    


    def _get_results_for_algorithm(self, model, model_name, results, X_train, y_train, X_test, y_test, dataset, fold):

        if model_name == "decision_tree" or model_name == "algorithm_rulekit":
            if model_name == "decision_tree":
                stats = model.get_rules_statistics(simplify_onehot=True)
                results["liczba_regul"] = stats["liczba_regul"]
                results["liczba_wyjatkow"] = 0
                results["srednia_dlugosc_reguly"] = stats["srednia_dlugosc_reguly"]
                results["suma_warunkow"] = stats["suma_warunkow"]
                results["avg_precision"] = 0
                results["avg_coverage"] = 0

            elif model_name == "algorithm_rulekit":
                stats = self._get_stats(model, model_name) 
                results["liczba_regul"] = stats["liczba_regul"]
                results["liczba_wyjatkow"] = stats["liczba_wyjatkow"]
                results["srednia_dlugosc_reguly"] = stats["srednia_dlugosc_reguly"]
                results["suma_warunkow"] = stats["suma_warunkow"]
                results["avg_precision"] = stats["avg_precision"]
                results["avg_coverage"] = stats["avg_coverage"]

            train_predictions = model.predict(X_train)
            test_predictions = model.predict(X_test)

            results["balanced_accuracy__train"] = balanced_accuracy_score(y_train, train_predictions)
            results["accuracy__train"] = accuracy_score(y_train, train_predictions)
            results["recall__train"] = recall_score(y_train, train_predictions, average="macro")
            results["precision__train"] = precision_score(y_train, train_predictions, average="macro")
            results["f1_score__train"] = f1_score(y_train, train_predictions, average="macro")

            results["balanced_accuracy__test"] = balanced_accuracy_score(y_test, test_predictions)
            results["accuracy__test"] = accuracy_score(y_test, test_predictions)
            results["recall__test"] = recall_score(y_test, test_predictions, average="macro")
            results["precision__test"] = precision_score(y_test, test_predictions, average="macro")
            results["f1_score__test"] = f1_score(y_test, test_predictions, average="macro")

            self._save_rules(model, model_name, dataset, fold, X_train, y_train)

            results_df = pd.DataFrame(results, index=[0])


        else:
            stats = self._get_stats(model.ruleset, model_name) 
            results["liczba_regul"] = stats["liczba_regul"]
            results["liczba_wyjatkow"] = stats["liczba_wyjatkow"]
            results["srednia_dlugosc_reguly"] = stats["srednia_dlugosc_reguly"]
            results["suma_warunkow"] = stats["suma_warunkow"]
            results["avg_precision"] = stats["avg_precision"]
            results["avg_coverage"] = stats["avg_coverage"]

            self._save_rules(model.ruleset, model_name, dataset, fold, X_train, y_train)

            model_name = results["model"]


            if model_name == "algorithm_cer_with_exceptions":

                for prediction_type in ["0", "1", "2", "3"]:
                    train_predictions = model.predict(X_train, type = prediction_type)
                    test_predictions = model.predict(X_test, type = prediction_type)
                    results["balanced_accuracy__train"] = balanced_accuracy_score(y_train, train_predictions)
                    results["accuracy__train"] = accuracy_score(y_train, train_predictions)
                    results["recall__train"] = recall_score(y_train, train_predictions, average="macro")
                    results["precision__train"] = precision_score(y_train, train_predictions, average="macro")
                    results["f1_score__train"] = f1_score(y_train, train_predictions, average="macro")

                    results["balanced_accuracy__test"] = balanced_accuracy_score(y_test, test_predictions)
                    results["accuracy__test"] = accuracy_score(y_test, test_predictions)
                    results["recall__test"] = recall_score(y_test, test_predictions, average="macro")
                    results["precision__test"] = precision_score(y_test, test_predictions, average="macro")
                    results["f1_score__test"] = f1_score(y_test, test_predictions, average="macro")

                    
                    if prediction_type == "0":
                        results["model"] = model_name + "_prediction_type_" + prediction_type
                        results_df = pd.DataFrame(results, index=[0])
                    else:
                        results["model"] = model_name + "_prediction_type_" + prediction_type
                        temp_df = pd.DataFrame(results, index=[0])
                        results_df = pd.concat([results_df, temp_df], axis=0)
                    
            else:
                    train_predictions = model.ruleset.predict(X_train)
                    test_predictions = model.ruleset.predict(X_test)
                    results["balanced_accuracy__train"] = balanced_accuracy_score(y_train, train_predictions)
                    results["accuracy__train"] = accuracy_score(y_train, train_predictions)
                    results["recall__train"] = recall_score(y_train, train_predictions, average="macro")
                    results["precision__train"] = precision_score(y_train, train_predictions, average="macro")
                    results["f1_score__train"] = f1_score(y_train, train_predictions, average="macro")

                    results["balanced_accuracy__test"] = balanced_accuracy_score(y_test, test_predictions)
                    results["accuracy__test"] = accuracy_score(y_test, test_predictions)
                    results["recall__test"] = recall_score(y_test, test_predictions, average="macro")
                    results["precision__test"] = precision_score(y_test, test_predictions, average="macro")
                    results["f1_score__test"] = f1_score(y_test, test_predictions, average="macro")

                    results_df = pd.DataFrame(results, index=[0])

        

        return results_df

if __name__ == "__main__":


    datasets_path = "./experiments/data/classification/cv-10/"
    results_path = "./experiments/classification/results/comparision_cv10/"

    os.makedirs(results_path, exist_ok=True)

    experiment = Experiment()


    experiment.run_experiments(datasets_path, results_path)