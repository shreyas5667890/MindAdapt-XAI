import hashlib
import json
from pathlib import Path

import pandas as pd


# ============================================================
# MindAdapt-XAI
# Depression Severity Dataset
# Cross-Dataset Overlap Inspection
#
# IMPORTANT:
# This script is INSPECTION ONLY.
# No source dataset is modified.
# ============================================================


BASE_DIR = Path(
    "data/downstream/depression_severity"
)

RESULTS_DIR = Path(
    "results/downstream_analysis/depression_severity"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


DATASETS = {
    "siyangliu": (
        "siyangliu_Depression_Severity_Dataset"
    ),

    "jordanfan": (
        "jordanfan_depression_severity_all"
    ),

    "luyen_sang": (
        "paper-Luyen-Sang_Depression_Severity_Dataset_pred"
    ),

    "gaurkumarsoni": (
        "gaurkumarsoni_Depression_Severity_Dataset"
    ),
}


VALID_EXTENSIONS = {
    ".csv",
    ".json",
    ".jsonl",
}


# ============================================================
# PRINTING
# ============================================================

def print_section(title):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(text):

    if pd.isna(text):

        return ""

    text = str(text)

    # Basic normalization only for comparison.
    text = " ".join(
        text.strip().split()
    )

    return text.lower()


# ============================================================
# TEXT HASH
# ============================================================

def text_hash(text):

    normalized = normalize_text(text)

    return hashlib.sha256(
        normalized.encode(
            "utf-8"
        )
    ).hexdigest()


# ============================================================
# LABEL NORMALIZATION
# ============================================================

def normalize_label(label):

    if pd.isna(label):

        return None

    return str(label).strip().lower()


# ============================================================
# FIND DATA FILES
# ============================================================

def find_data_files(dataset_dir):

    files = []

    if not dataset_dir.exists():

        return files

    for path in dataset_dir.rglob("*"):

        if (
            path.is_file()
            and path.suffix.lower()
            in VALID_EXTENSIONS
        ):

            # Ignore metadata files.
            if path.name.lower() == "metadata.json":
                continue

            files.append(path)

    return sorted(files)


# ============================================================
# LOAD FILE
# ============================================================

def load_file(file_path):

    try:

        suffix = file_path.suffix.lower()

        if suffix == ".csv":

            return pd.read_csv(
                file_path
            )

        if suffix == ".jsonl":

            return pd.read_json(
                file_path,
                lines=True,
            )

        if suffix == ".json":

            with open(
                file_path,
                "r",
                encoding="utf-8",
            ) as f:

                data = json.load(f)

            if isinstance(
                data,
                list,
            ):

                return pd.DataFrame(
                    data
                )

            if isinstance(
                data,
                dict,
            ):

                # Hugging Face exports sometimes
                # contain a data list.

                if "data" in data:

                    return pd.DataFrame(
                        data["data"]
                    )

                return pd.DataFrame(
                    data
                )

    except Exception as e:

        print(
            f"ERROR loading {file_path}"
        )

        print(
            f"Reason: {e}"
        )

    return None


# ============================================================
# DETECT TEXT COLUMN
# ============================================================

def detect_text_column(df):

    candidates = [
        "text",
        "clean_text",
        "sentence",
        "content",
        "input",
        "post",
        "body",
    ]

    for column in candidates:

        if column in df.columns:

            return column

    # Fallback:
    # choose object/string column with
    # highest average length.

    string_columns = []

    for column in df.columns:

        try:

            if (
                df[column].dtype
                == "object"
            ):

                avg_length = (
                    df[column]
                    .dropna()
                    .astype(str)
                    .str.len()
                    .mean()
                )

                string_columns.append(
                    (
                        column,
                        avg_length,
                    )
                )

        except Exception:
            continue

    if string_columns:

        string_columns.sort(
            key=lambda x: x[1],
            reverse=True,
        )

        return string_columns[0][0]

    return None


# ============================================================
# DETECT LABEL COLUMN
# ============================================================

def detect_label_column(df):

    candidates = [
        "label",
        "labels",
        "severity",
        "class",
        "target",
        "score",
    ]

    for column in candidates:

        if column in df.columns:

            return column

    return None


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset_collection(
    dataset_key,
    dataset_folder,
):

    dataset_dir = (
        BASE_DIR / dataset_folder
    )

    print_section(
        f"DATASET: {dataset_key}"
    )

    print(
        f"Path: {dataset_dir}"
    )

    files = find_data_files(
        dataset_dir
    )

    if not files:

        print(
            "No data files found."
        )

        return None

    frames = []

    for file_path in files:

        print(
            f"\nLoading:"
            f"\n  {file_path}"
        )

        df = load_file(
            file_path
        )

        if df is None:

            continue

        print(
            f"Records: {len(df):,}"
        )

        print(
            "Columns:"
        )

        print(
            "  "
            + ", ".join(
                str(c)
                for c in df.columns
            )
        )

        text_column = (
            detect_text_column(df)
        )

        label_column = (
            detect_label_column(df)
        )

        print(
            f"Text column  : "
            f"{text_column}"
        )

        print(
            f"Label column : "
            f"{label_column}"
        )

        if (
            text_column is None
            or label_column is None
        ):

            print(
                "WARNING: Could not "
                "identify text/label columns."
            )

            continue

        temp = pd.DataFrame()

        temp["text"] = (
            df[text_column]
            .astype(str)
        )

        temp["severity"] = (
            df[label_column]
            .apply(
                normalize_label
            )
        )

        temp["source_file"] = (
            str(file_path)
        )

        temp["dataset"] = (
            dataset_key
        )

        temp["text_normalized"] = (
            temp["text"]
            .apply(
                normalize_text
            )
        )

        temp["text_hash"] = (
            temp["text"]
            .apply(
                text_hash
            )
        )

        frames.append(
            temp
        )

    if not frames:

        return None

    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    return combined


# ============================================================
# DATASET-LEVEL ANALYSIS
# ============================================================

def analyze_dataset(
    dataset_key,
    df,
):

    print_section(
        f"ANALYSIS: {dataset_key}"
    )

    print(
        f"Total records: "
        f"{len(df):,}"
    )

    print(
        f"Unique texts: "
        f"{df['text_hash'].nunique():,}"
    )

    duplicate_records = (
        len(df)
        - df["text_hash"].nunique()
    )

    print(
        f"Duplicate text records: "
        f"{duplicate_records:,}"
    )

    print(
        "\nSeverity distribution:"
    )

    print(
        df["severity"]
        .value_counts(
            dropna=False
        )
        .to_string()
    )

    print(
        "\nMissing text:"
    )

    print(
        (
            df["text_normalized"]
            .str.len()
            == 0
        ).sum()
    )

    print(
        "\nMissing labels:"
    )

    print(
        df["severity"]
        .isna()
        .sum()
    )


# ============================================================
# PAIRWISE OVERLAP
# ============================================================

def analyze_pairwise_overlap(
    name_a,
    df_a,
    name_b,
    df_b,
):

    hashes_a = set(
        df_a["text_hash"]
    )

    hashes_b = set(
        df_b["text_hash"]
    )

    overlap = (
        hashes_a
        & hashes_b
    )

    print_section(
        f"OVERLAP: {name_a} <-> {name_b}"
    )

    print(
        f"{name_a} unique texts:"
        f" {len(hashes_a):,}"
    )

    print(
        f"{name_b} unique texts:"
        f" {len(hashes_b):,}"
    )

    print(
        f"Exact normalized-text overlap:"
        f" {len(overlap):,}"
    )

    # --------------------------------------------------------
    # Check labels for overlapping texts
    # --------------------------------------------------------

    if overlap:

        a_overlap = (
            df_a[
                df_a["text_hash"]
                .isin(overlap)
            ][
                [
                    "text_hash",
                    "severity",
                ]
            ]
            .drop_duplicates()
        )

        b_overlap = (
            df_b[
                df_b["text_hash"]
                .isin(overlap)
            ][
                [
                    "text_hash",
                    "severity",
                ]
            ]
            .drop_duplicates()
        )

        merged = a_overlap.merge(
            b_overlap,
            on="text_hash",
            suffixes=(
                "_a",
                "_b",
            ),
        )

        conflicts = merged[
            merged["severity_a"]
            != merged["severity_b"]
        ]

        print(
            f"Overlapping texts with "
            f"conflicting labels:"
            f" {len(conflicts):,}"
        )

        if len(conflicts) > 0:

            print(
                "\nExample conflicting "
                "labels:"
            )

            print(
                conflicts.head(10)
                .to_string(
                    index=False
                )
            )

    return {
        "dataset_a": name_a,
        "dataset_b": name_b,
        "unique_texts_a": len(
            hashes_a
        ),
        "unique_texts_b": len(
            hashes_b
        ),
        "overlap": len(
            overlap
        ),
    }


# ============================================================
# IDENTICAL DATASET CHECK
# ============================================================

def compare_dataset_signatures(
    datasets
):

    print_section(
        "DATASET SIMILARITY CHECK"
    )

    names = list(
        datasets.keys()
    )

    for i in range(
        len(names)
    ):

        for j in range(
            i + 1,
            len(names)
        ):

            name_a = names[i]
            name_b = names[j]

            df_a = datasets[
                name_a
            ]

            df_b = datasets[
                name_b
            ]

            hashes_a = set(
                df_a[
                    "text_hash"
                ]
            )

            hashes_b = set(
                df_b[
                    "text_hash"
                ]
            )

            if not hashes_a:

                continue

            overlap = (
                hashes_a
                & hashes_b
            )

            smaller_size = min(
                len(hashes_a),
                len(hashes_b),
            )

            if smaller_size > 0:

                percentage = (
                    len(overlap)
                    / smaller_size
                    * 100
                )

            else:

                percentage = 0

            print(
                f"\n{name_a} vs "
                f"{name_b}"
            )

            print(
                f"Overlap: "
                f"{len(overlap):,}"
            )

            print(
                f"Overlap relative "
                f"to smaller dataset: "
                f"{percentage:.2f}%"
            )

            if percentage >= 95:

                print(
                    "WARNING: These datasets "
                    "appear to be essentially "
                    "duplicates."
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
        "Depression Severity Dataset "
        "Cross-Dataset Inspection"
    )
    print("=" * 70)

    print(
        "\nIMPORTANT:"
    )

    print(
        "This script performs inspection only."
    )

    print(
        "No source dataset will be modified."
    )

    datasets = {}

    # --------------------------------------------------------
    # Load datasets
    # --------------------------------------------------------

    for dataset_key, folder in DATASETS.items():

        df = load_dataset_collection(
            dataset_key,
            folder,
        )

        if df is not None:

            datasets[
                dataset_key
            ] = df

            analyze_dataset(
                dataset_key,
                df,
            )

    # --------------------------------------------------------
    # Dataset similarity
    # --------------------------------------------------------

    compare_dataset_signatures(
        datasets
    )

    # --------------------------------------------------------
    # Pairwise overlap
    # --------------------------------------------------------

    print_section(
        "PAIRWISE CROSS-DATASET OVERLAP"
    )

    overlap_results = []

    names = list(
        datasets.keys()
    )

    for i in range(
        len(names)
    ):

        for j in range(
            i + 1,
            len(names)
        ):

            result = (
                analyze_pairwise_overlap(
                    names[i],
                    datasets[names[i]],
                    names[j],
                    datasets[names[j]],
                )
            )

            overlap_results.append(
                result
            )

    # --------------------------------------------------------
    # Save report
    # --------------------------------------------------------

    report = {
        "datasets_inspected": names,
        "dataset_statistics": {},
        "pairwise_overlap": overlap_results,
    }

    for name, df in datasets.items():

        report[
            "dataset_statistics"
        ][name] = {

            "records": int(
                len(df)
            ),

            "unique_texts": int(
                df[
                    "text_hash"
                ].nunique()
            ),

            "duplicate_records": int(
                len(df)
                - df[
                    "text_hash"
                ].nunique()
            ),

            "missing_text": int(
                (
                    df[
                        "text_normalized"
                    ].str.len()
                    == 0
                ).sum()
            ),

            "missing_labels": int(
                df[
                    "severity"
                ].isna().sum()
            ),

            "severity_distribution": {
                str(k): int(v)
                for k, v in
                df[
                    "severity"
                ]
                .value_counts(
                    dropna=False
                )
                .items()
            },
        }

    report_path = (
        RESULTS_DIR
        / "severity_cross_dataset_inspection.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            report,
            f,
            indent=2,
        )

    # --------------------------------------------------------
    # Final
    # --------------------------------------------------------

    print_section(
        "INSPECTION COMPLETE"
    )

    print(
        f"Datasets successfully inspected:"
        f" {len(datasets)}"
    )

    print(
        "\nReport saved to:"
    )

    print(
        report_path
    )

    print(
        "\nNo source dataset was modified."
    )

    print("=" * 70)


if __name__ == "__main__":

    main()