from pathlib import Path

import pandas as pd
from scipy.io import arff
from sklearn.model_selection import StratifiedKFold


INPUT_DIR = Path("./experiments/data/classification/train_test")

N_FOLDS = 10
SEED = 42

OUTPUT_DIR = INPUT_DIR.parent / f"cv-{N_FOLDS}"


def load_dataset(path):

    df = pd.DataFrame(arff.loadarff(str(path))[0])

    # Decode nominal attributes
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].map(
            lambda value: value.decode("utf-8")
            if isinstance(value, bytes) else value
        ).replace("?", None)

    return df


def save_arff(path, header, rows, indices):

    path.write_text(
        "\n".join(header + [rows[i] for i in indices]) + "\n",
        encoding="utf-8"
    )


def create_folds(path):

    # Load dataset
    df = load_dataset(path)

    X = df.drop(columns=["class"])
    y = df["class"]

    # Get original ARFF header and rows for saving
    lines = path.read_text(encoding="utf-8-sig").splitlines()

    data_start = next(
        i for i, line in enumerate(lines)
        if line.strip().lower() == "@data"
    )

    header = lines[:data_start + 1]

    rows = [
        line for line in lines[data_start + 1:]
        if line.strip()
        and not line.lstrip().startswith("%")
    ]

    # Create output directory
    dataset_dir = OUTPUT_DIR / path.stem
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # Stratified cross-validation
    cv = StratifiedKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=SEED
    )

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(X, y), 1
    ):

        save_arff(
            dataset_dir / f"{fold}-train.arff",
            header,
            rows,
            train_idx
        )

        save_arff(
            dataset_dir / f"{fold}-test.arff",
            header,
            rows,
            test_idx
        )

        print(
            f"{path.stem} | Fold {fold}: "
            f"train={len(train_idx)}, "
            f"test={len(test_idx)}"
        )


if __name__ == "__main__":

    for path in sorted(INPUT_DIR.glob("*.arff")):
        create_folds(path)