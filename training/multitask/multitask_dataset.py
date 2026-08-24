# ============================================================
# MindAdapt-XAI
# Multi-Task Dataset Loader
# ============================================================

from pathlib import Path
from typing import Dict

import pandas as pd
from torch.utils.data import Dataset

DSM5_LABEL_NAMES = [
    "DEPRESSED_MOOD",
    "ANHEDONIA",
    "APPETITE_CHANGE",
    "SLEEP_ISSUES",
    "PSYCHOMOTOR",
    "FATIGUE",
    "WORTHLESSNESS",
    "COGNITIVE_ISSUES",
    "SUICIDAL_THOUGHTS",
]

# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "downstream"
)


# ============================================================
# DATASET PATHS
# ============================================================

DEPRESSION_DIR = (
    DATA_ROOT
    / "depression_detection"
    / "processed"
)

SEVERITY_DIR = (
    DATA_ROOT
    / "depression_severity"
    / "processed"
)

DSM5_DIR = (
    DATA_ROOT
    / "dsm5_symptoms"
    / "splits"
)


# ============================================================
# FILE PATHS
# ============================================================

DEPRESSION_FILES = {
    "train":
        DEPRESSION_DIR
        / "depression_detection_train.csv",

    "validation":
        DEPRESSION_DIR
        / "depression_detection_validation.csv",

    "test":
        DEPRESSION_DIR
        / "depression_detection_test.csv",
}


SEVERITY_FILES = {
    "train":
        SEVERITY_DIR
        / "depression_severity_train.csv",

    "validation":
        SEVERITY_DIR
        / "depression_severity_validation.csv",

    "test":
        SEVERITY_DIR
        / "depression_severity_test.csv",
}


# ============================================================
# DSM-5 FILE DETECTION
# ============================================================

def find_dsm5_file(split: str):

    possible_names = [

        f"dsm5_{split}.csv",

        f"dsm5_symptoms_{split}.csv",

        f"dsm5_processed_{split}.csv",

        f"dsm5_{split}_processed.csv",

    ]

    for name in possible_names:

        path = DSM5_DIR / name

        if path.exists():

            return path

    return None


# ============================================================
# LOAD CSV
# ============================================================

def load_csv(path: Path):

    if not path.exists():

        raise FileNotFoundError(
            f"\nDataset file not found:\n"
            f"{path}"
        )

    df = pd.read_csv(
        path
    )

    if df.empty:

        raise ValueError(
            f"\nDataset is empty:\n"
            f"{path}"
        )

    return df


# ============================================================
# COLUMN HELPERS
# ============================================================

def find_column(
    dataframe,
    candidates,
    dataset_name,
):

    columns = {
        str(column).lower():
        column
        for column in dataframe.columns
    }

    for candidate in candidates:

        if candidate.lower() in columns:

            return columns[
                candidate.lower()
            ]

    raise ValueError(
        f"\nCould not find required "
        f"column for {dataset_name}.\n"
        f"Expected one of:\n"
        f"{candidates}\n"
        f"Available columns:\n"
        f"{list(dataframe.columns)}"
    )


# ============================================================
# DEPRESSION DATASET
# ============================================================

def prepare_depression_dataframe(
    dataframe,
):

    text_column = find_column(
        dataframe,
        [
            "text",
            "clean_text",
        ],
        "Depression Detection",
    )

    label_column = find_column(
        dataframe,
        [
            "label",
            "is_depression",
            "depression",
        ],
        "Depression Detection",
    )

    result = pd.DataFrame()

    result["text"] = (
        dataframe[
            text_column
        ]
        .astype(str)
        .str.strip()
    )

    result["label"] = (
        pd.to_numeric(
            dataframe[
                label_column
            ],
            errors="coerce",
        )
    )

    result = result.dropna(
        subset=[
            "text",
            "label",
        ]
    )

    result["label"] = (
        result["label"]
        .astype(int)
    )

    result["task"] = (
        "depression_detection"
    )

    return result.reset_index(
        drop=True
    )


# ============================================================
# SEVERITY DATASET
# ============================================================

def prepare_severity_dataframe(
    dataframe,
):

    text_column = find_column(
        dataframe,
        [
            "text",
        ],
        "Depression Severity",
    )

    label_column = find_column(
        dataframe,
        [
            "severity_id",
            "label",
            "severity",
        ],
        "Depression Severity",
    )

    result = pd.DataFrame()

    result["text"] = (
        dataframe[
            text_column
        ]
        .astype(str)
        .str.strip()
    )

    result["label"] = (
        pd.to_numeric(
            dataframe[
                label_column
            ],
            errors="coerce",
        )
    )

    result = result.dropna(
        subset=[
            "text",
            "label",
        ]
    )

    result["label"] = (
        result["label"]
        .astype(int)
    )

    result["task"] = (
        "depression_severity"
    )

    return result.reset_index(
        drop=True
    )


# ============================================================
# DSM-5 COLUMN DETECTION
# ============================================================

DSM5_LABELS = [
    "DEPRESSED_MOOD",
    "ANHEDONIA",
    "APPETITE_CHANGE",
    "SLEEP_ISSUES",
    "PSYCHOMOTOR",
    "FATIGUE",
    "WORTHLESSNESS",
    "COGNITIVE_ISSUES",
    "SUICIDAL_THOUGHTS",
]


def prepare_dsm5_dataframe(
    dataframe,
):

    text_column = find_column(
        dataframe,
        [
            "sentence_text",
            "text",
            "clean_text"
        ],
        "DSM-5",
    )

    result = pd.DataFrame()

    result["text"] = (
        dataframe[
            text_column
        ]
        .astype(str)
        .str.strip()
    )

    # --------------------------------------------------------
    # Locate all DSM-5 symptom columns
    # --------------------------------------------------------

    lower_columns = {
        str(column).lower():
        column
        for column in dataframe.columns
    }

    missing_labels = []

    for label in DSM5_LABELS:

        key = label.lower()

        if key not in lower_columns:

            missing_labels.append(
                label
            )

    if missing_labels:

        raise ValueError(
            "\nDSM-5 label columns missing:\n"
            f"{missing_labels}\n\n"
            f"Available columns:\n"
            f"{list(dataframe.columns)}"
        )

    # --------------------------------------------------------
    # Convert labels
    # --------------------------------------------------------

    for label in DSM5_LABELS:

        original_column = (
            lower_columns[
                label.lower()
            ]
        )

        result[label] = (
            pd.to_numeric(
                dataframe[
                    original_column
                ],
                errors="coerce",
            )
            .fillna(0)
            .astype(int)
        )

    result["task"] = (
        "dsm5_symptoms"
    )

    return result.reset_index(
        drop=True
    )


# ============================================================
# LOAD ALL TASKS
# ============================================================

def load_multitask_split(
    split: str,
):

    print()
    print("=" * 70)
    print(
        f"LOADING MULTI-TASK SPLIT: "
        f"{split.upper()}"
    )
    print("=" * 70)

    # ========================================================
    # DEPRESSION
    # ========================================================

    depression_path = (
        DEPRESSION_FILES[
            split
        ]
    )

    depression_df = (
        prepare_depression_dataframe(
            load_csv(
                depression_path
            )
        )
    )

    print(
        "\nDepression Detection:"
    )

    print(
        f"  Records: "
        f"{len(depression_df):,}"
    )

    print(
        f"  Path: "
        f"{depression_path}"
    )

    # ========================================================
    # SEVERITY
    # ========================================================

    severity_path = (
        SEVERITY_FILES[
            split
        ]
    )

    severity_df = (
        prepare_severity_dataframe(
            load_csv(
                severity_path
            )
        )
    )

    print(
        "\nDepression Severity:"
    )

    print(
        f"  Records: "
        f"{len(severity_df):,}"
    )

    print(
        f"  Path: "
        f"{severity_path}"
    )

    # ========================================================
    # DSM-5
    # ========================================================

    dsm5_path = find_dsm5_file(
        split
    )

    if dsm5_path is None:

        raise FileNotFoundError(
            "\nDSM-5 processed dataset "
            f"for '{split}' was not found.\n\n"
            f"Expected directory:\n"
            f"{DSM5_DIR}\n\n"
            "Files found:"
        )

    dsm5_df = (
        prepare_dsm5_dataframe(
            load_csv(
                dsm5_path
            )
        )
    )

    print(
        "\nDSM-5 Symptoms:"
    )

    print(
        f"  Records: "
        f"{len(dsm5_df):,}"
    )

    print(
        f"  Path: "
        f"{dsm5_path}"
    )

    # ========================================================
    # RETURN
    # ========================================================

    return {

        "depression_detection":
            depression_df,

        "depression_severity":
            severity_df,

        "dsm5_symptoms":
            dsm5_df,
    }


# ============================================================
# MULTI-TASK DATASET CLASS
# ============================================================

class MultiTaskDataset(
    Dataset
):

    """
    Unified task-aware dataset.

    Each item contains:

        text
        task
        label

    For DSM-5, label is a 9-dimensional vector.
    """

    def __init__(
        self,
        dataframe,
        task_name,
    ):

        self.dataframe = (
            dataframe
            .reset_index(
                drop=True
            )
        )

        self.task_name = (
            task_name
        )

        if (
            task_name
            == "depression_detection"
        ):

            self.label_columns = [
                "label"
            ]

        elif (
            task_name
            == "depression_severity"
        ):

            self.label_columns = [
                "label"
            ]

        elif (
            task_name
            == "dsm5_symptoms"
        ):

            self.label_columns = (
                DSM5_LABELS
            )

        else:

            raise ValueError(
                f"Unknown task: "
                f"{task_name}"
            )

    def __len__(self):

        return len(
            self.dataframe
        )

    def __getitem__(
        self,
        index,
    ):

        row = (
            self.dataframe.iloc[
                index
            ]
        )

        text = str(
            row["text"]
        )

        if (
            self.task_name
            == "dsm5_symptoms"
        ):

            labels = [
                int(
                    row[column]
                )
                for column
                in self.label_columns
            ]

        else:

            labels = int(
                row["label"]
            )

        return {

            "text":
                text,

            "task":
                self.task_name,

            "labels":
                labels,
        }


# ============================================================
# VALIDATE MULTI-TASK DATA
# ============================================================

def validate_multitask_data(
    datasets,
):

    print()
    print("=" * 70)
    print(
        "MULTI-TASK DATASET VALIDATION"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Depression
    # --------------------------------------------------------

    depression = (
        datasets[
            "depression_detection"
        ]
    )

    assert (
        depression["label"]
        .isin([0, 1])
        .all()
    )

    print(
        "\nDepression Detection: PASS"
    )

    print(
        depression[
            "label"
        ]
        .value_counts()
        .sort_index()
        .to_string()
    )

    # --------------------------------------------------------
    # Severity
    # --------------------------------------------------------

    severity = (
        datasets[
            "depression_severity"
        ]
    )

    assert (
        severity["label"]
        .isin([0, 1, 2, 3])
        .all()
    )

    print(
        "\nDepression Severity: PASS"
    )

    print(
        severity[
            "label"
        ]
        .value_counts()
        .sort_index()
        .to_string()
    )

    # --------------------------------------------------------
    # DSM-5
    # --------------------------------------------------------

    dsm5 = (
        datasets[
            "dsm5_symptoms"
        ]
    )

    for label in DSM5_LABELS:

        assert (
            dsm5[label]
            .isin([0, 1])
            .all()
        )

    print(
        "\nDSM-5 Symptoms: PASS"
    )

    for label in DSM5_LABELS:

        positives = int(
            dsm5[label].sum()
        )

        print(
            f"  {label:<25}"
            f"{positives:,}"
        )

    print(
        "\nAll multi-task validation checks passed."
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print(
        "MindAdapt-XAI"
    )
    print(
        "Multi-Task Dataset Loader Validation"
    )
    print("=" * 70)

    print(
        f"\nProject root:"
    )

    print(
        PROJECT_ROOT
    )

    # ========================================================
    # LOAD EACH SPLIT
    # ========================================================

    all_splits = {}

    for split in [
        "train",
        "validation",
        "test",
    ]:

        datasets = (
            load_multitask_split(
                split
            )
        )

        validate_multitask_data(
            datasets
        )

        all_splits[
            split
        ] = datasets

    # ========================================================
    # SUMMARY
    # ========================================================

    print()
    print("=" * 70)
    print(
        "MULTI-TASK DATASET SUMMARY"
    )
    print("=" * 70)

    for split, datasets in (
        all_splits.items()
    ):

        print(
            f"\n{split.upper()}"
        )

        for task, dataframe in (
            datasets.items()
        ):

            print(
                f"  "
                f"{task:<25}"
                f"{len(dataframe):,}"
            )

    print()
    print("=" * 70)
    print(
        "MULTI-TASK DATASET LOADER READY"
    )
    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()