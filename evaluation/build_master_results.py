import json
from pathlib import Path

import pandas as pd


# ============================================================
# MindAdapt-XAI
# FINAL MASTER RESULTS COMPARISON
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DOWNSTREAM = (
    PROJECT_ROOT / "results" / "downstream"
)

DOWNSTREAM_ANALYSIS = (
    PROJECT_ROOT / "results" / "downstream_analysis"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "results" / "final_comparison"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MASTER_CSV = OUTPUT_DIR / "master_results.csv"
MASTER_JSON = OUTPUT_DIR / "master_results.json"
ENCODER_JSON = OUTPUT_DIR / "encoder_comparison.json"


# ============================================================
# EXACT RESULT FILES
# ============================================================

RESULT_FILES = {

    # Depression Detection
    ("roberta", "depression_detection"):
        DOWNSTREAM_ANALYSIS
        / "depression_detection"
        / "roberta_depression_results.json",

    ("deberta", "depression_detection"):
        DOWNSTREAM_ANALYSIS
        / "depression_detection"
        / "deberta_depression_results.json",

    ("modernbert", "depression_detection"):
        DOWNSTREAM_ANALYSIS
        / "depression_detection"
        / "modernbert_depression_results.json",

    # Depression Severity
    ("roberta", "depression_severity"):
        DOWNSTREAM
        / "depression_severity"
        / "roberta"
        / "roberta_severity_dapt_results.json",

    ("deberta", "depression_severity"):
        DOWNSTREAM
        / "depression_severity"
        / "deberta"
        / "deberta_severity_dapt_results.json",

    ("modernbert", "depression_severity"):
        DOWNSTREAM
        / "depression_severity"
        / "modernbert"
        / "modernbert_severity_dapt_results.json",

    # DSM-5
    ("roberta", "dsm5_symptoms"):
        DOWNSTREAM
        / "dsm5"
        / "roberta"
        / "roberta_dsm5_weighted_results.json",

    ("deberta", "dsm5_symptoms"):
        DOWNSTREAM
        / "dsm5"
        / "deberta"
        / "deberta_dsm5_base_results.json",

    ("modernbert", "dsm5_symptoms"):
        DOWNSTREAM
        / "dsm5"
        / "modernbert"
        / "modernbert_dsm5_weighted_results.json",
}


MODELS = [
    "roberta",
    "deberta",
    "modernbert",
]

TASKS = [
    "depression_detection",
    "depression_severity",
    "dsm5_symptoms",
]


MODEL_NAMES = {
    "roberta": "RoBERTa",
    "deberta": "DeBERTa-v3",
    "modernbert": "ModernBERT",
}


TASK_NAMES = {
    "depression_detection":
        "Depression Detection",

    "depression_severity":
        "Depression Severity",

    "dsm5_symptoms":
        "DSM-5 Symptoms",
}


# ============================================================
# PRINT
# ============================================================

def section(title):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# LOAD JSON
# ============================================================

def load_json(path):

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as f:

        return json.load(f)


# ============================================================
# RECURSIVE JSON SEARCH
# ============================================================

def find_metric_recursive(
    obj,
    metric_names,
):
    """
    Recursively searches the complete JSON structure.

    This is necessary because your three training scripts
    save metrics using different JSON structures.
    """

    if isinstance(obj, dict):

        # First check keys at this level
        for key, value in obj.items():

            key_lower = str(
                key
            ).lower()

            if (
                key_lower in metric_names
                and isinstance(
                    value,
                    (int, float),
                )
            ):

                return float(value)

        # Then search children
        for value in obj.values():

            result = find_metric_recursive(
                value,
                metric_names,
            )

            if result is not None:

                return result

    elif isinstance(obj, list):

        for item in obj:

            result = find_metric_recursive(
                item,
                metric_names,
            )

            if result is not None:

                return result

    return None


# ============================================================
# EXTRACT METRICS
# ============================================================

def extract_metrics(data):

    aliases = {

        "accuracy": {
            "accuracy",
            "test_accuracy",
            "eval_accuracy",
        },

        "macro_f1": {
            "macro_f1",
            "f1_macro",
            "macro-f1",
            "macro f1",
        },

        "micro_f1": {
            "micro_f1",
            "f1_micro",
            "micro-f1",
            "micro f1",
        },

        "weighted_f1": {
            "weighted_f1",
            "f1_weighted",
            "weighted-f1",
            "weighted f1",
        },

        "macro_precision": {
            "macro_precision",
            "precision_macro",
            "macro-precision",
        },

        "micro_precision": {
            "micro_precision",
            "precision_micro",
            "micro-precision",
        },

        "macro_recall": {
            "macro_recall",
            "recall_macro",
            "macro-recall",
        },

        "micro_recall": {
            "micro_recall",
            "recall_micro",
            "micro-recall",
        },

        "hamming_loss": {
            "hamming_loss",
            "hamming-loss",
        },

        "exact_match_accuracy": {
            "exact_match_accuracy",
            "exact_match",
            "exact_accuracy",
        },
    }

    result = {}

    for metric, names in aliases.items():

        result[metric] = (
            find_metric_recursive(
                data,
                names,
            )
        )

    return result


# ============================================================
# CONVERT NAN / INF
# ============================================================

def clean_for_json(value):

    if isinstance(value, dict):

        return {
            key: clean_for_json(val)
            for key, val in value.items()
        }

    if isinstance(value, list):

        return [
            clean_for_json(item)
            for item in value
        ]

    if isinstance(value, float):

        if pd.isna(value):

            return None

        if value == float("inf"):

            return None

        if value == float("-inf"):

            return None

    return value


# ============================================================
# MAIN
# ============================================================

def main():

    section(
        "MindAdapt-XAI"
    )

    print(
        "Final Master Downstream Results Comparison"
    )

    section(
        "CHECKING MODEL-TASK RESULTS"
    )

    rows = []

    detailed_results = {}

    missing_results = []

    # ========================================================
    # PROCESS 9 COMBINATIONS
    # ========================================================

    for task in TASKS:

        print()
        print(
            f"TASK: {TASK_NAMES[task]}"
        )
        print(
            "-" * 70
        )

        for model in MODELS:

            path = RESULT_FILES[
                (model, task)
            ]

            print(
                f"\n{MODEL_NAMES[model]}"
            )

            print(
                f"File: {path}"
            )

            if not path.exists():

                print(
                    "STATUS: NOT FOUND"
                )

                missing_results.append(
                    {
                        "model": model,
                        "task": task,
                    }
                )

                continue

            print(
                "STATUS: FOUND"
            )

            try:

                data = load_json(
                    path
                )

            except Exception as error:

                print(
                    f"STATUS: ERROR - {error}"
                )

                missing_results.append(
                    {
                        "model": model,
                        "task": task,
                        "error": str(error),
                    }
                )

                continue

            metrics = extract_metrics(
                data
            )

            print(
                f"Accuracy       : "
                f"{metrics['accuracy']}"
            )

            print(
                f"Macro-F1       : "
                f"{metrics['macro_f1']}"
            )

            print(
                f"Weighted-F1    : "
                f"{metrics['weighted_f1']}"
            )

            # ------------------------------------------------
            # Relative path
            # ------------------------------------------------

            try:

                relative_path = str(
                    path.relative_to(
                        PROJECT_ROOT
                    )
                )

            except ValueError:

                relative_path = str(
                    path
                )

            # ------------------------------------------------
            # Row
            # ------------------------------------------------

            row = {

                "model":
                    model,

                "model_name":
                    MODEL_NAMES[model],

                "task":
                    task,

                "task_name":
                    TASK_NAMES[task],

                "result_file":
                    relative_path,

            }

            row.update(
                metrics
            )

            rows.append(
                row
            )

            detailed_results[
                f"{model}_{task}"
            ] = {

                "model":
                    model,

                "task":
                    task,

                "result_file":
                    relative_path,

                "metrics":
                    metrics,

                "raw_result":
                    data,
            }

    # ========================================================
    # SUMMARY
    # ========================================================

    section(
        "RESULT COLLECTION SUMMARY"
    )

    expected = (
        len(MODELS)
        * len(TASKS)
    )

    print(
        f"Expected combinations : {expected}"
    )

    print(
        f"Result files found     : {len(rows)}"
    )

    print(
        f"Missing files          : "
        f"{len(missing_results)}"
    )

    if missing_results:

        print(
            "\nMissing:"
        )

        for item in missing_results:

            print(
                f"  - "
                f"{MODEL_NAMES[item['model']]} / "
                f"{TASK_NAMES[item['task']]}"
            )

    # ========================================================
    # DATAFRAME
    # ========================================================

    df = pd.DataFrame(
        rows
    )

    if df.empty:

        raise RuntimeError(
            "No result files were found."
        )

    # ========================================================
    # SORT
    # ========================================================

    task_order = {
        "depression_detection": 0,
        "depression_severity": 1,
        "dsm5_symptoms": 2,
    }

    model_order = {
        "roberta": 0,
        "deberta": 1,
        "modernbert": 2,
    }

    df["_task_order"] = (
        df["task"].map(
            task_order
        )
    )

    df["_model_order"] = (
        df["model"].map(
            model_order
        )
    )

    df = (
        df.sort_values(
            [
                "_task_order",
                "_model_order",
            ]
        )
        .drop(
            columns=[
                "_task_order",
                "_model_order",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    # ========================================================
    # MASTER TABLE
    # ========================================================

    section(
        "MASTER RESULTS TABLE"
    )

    display_columns = [
        "model_name",
        "task_name",
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "macro_precision",
        "macro_recall",
    ]

    display_df = df[
        display_columns
    ].copy()

    for column in display_columns[2:]:

        display_df[
            column
        ] = display_df[
            column
        ].apply(
            lambda x:
            (
                "N/A"
                if x is None
                or pd.isna(x)
                else f"{float(x):.4f}"
            )
        )

    print(
        display_df.to_string(
            index=False
        )
    )

    # ========================================================
    # SAVE CSV
    # ========================================================

    df.to_csv(
        MASTER_CSV,
        index=False,
    )

    print(
        f"\nMaster CSV saved:"
    )

    print(
        MASTER_CSV
    )

    # ========================================================
    # ENCODER COMPARISON
    # ========================================================

    section(
        "ENCODER COMPARISON"
    )

    comparison = {}

    for model in MODELS:

        comparison[model] = {

            "model_name":
                MODEL_NAMES[model],

            "complete":
                False,

            "tasks": {},

            "mean_macro_f1":
                None,

            "mean_weighted_f1":
                None,
        }

        print(
            f"\n{MODEL_NAMES[model]}"
        )

        macro_scores = []
        weighted_scores = []

        complete = True

        for task in TASKS:

            matching = df[
                (df["model"] == model)
                &
                (df["task"] == task)
            ]

            if matching.empty:

                print(
                    f"  "
                    f"{TASK_NAMES[task]:<25}"
                    f"MISSING"
                )

                comparison[
                    model
                ]["tasks"][task] = None

                complete = False

                continue

            row = matching.iloc[0]

            macro = row[
                "macro_f1"
            ]

            weighted = row[
                "weighted_f1"
            ]

            accuracy = row[
                "accuracy"
            ]

            if (
                macro is None
                or pd.isna(macro)
            ):

                complete = False

            else:

                macro = float(
                    macro
                )

                macro_scores.append(
                    macro
                )

            if (
                weighted is not None
                and not pd.isna(
                    weighted
                )
            ):

                weighted = float(
                    weighted
                )

                weighted_scores.append(
                    weighted
                )

            else:

                weighted = None

            if (
                accuracy is not None
                and not pd.isna(
                    accuracy
                )
            ):

                accuracy = float(
                    accuracy
                )

            else:

                accuracy = None

            comparison[
                model
            ]["tasks"][task] = {

                "macro_f1":
                    macro,

                "weighted_f1":
                    weighted,

                "accuracy":
                    accuracy,
            }

            print(
                f"  "
                f"{TASK_NAMES[task]:<25}"
                f"Macro-F1: "
                f"{macro}"
            )

        # ----------------------------------------------------
        # Only complete 3-task models
        # ----------------------------------------------------

        if (
            complete
            and len(macro_scores)
            == len(TASKS)
        ):

            comparison[
                model
            ]["complete"] = True

            comparison[
                model
            ]["mean_macro_f1"] = (
                sum(macro_scores)
                / len(macro_scores)
            )

            if (
                len(weighted_scores)
                == len(TASKS)
            ):

                comparison[
                    model
                ]["mean_weighted_f1"] = (
                    sum(weighted_scores)
                    / len(weighted_scores)
                )

            print(
                "\n  ✓ COMPLETE 3-TASK MODEL"
            )

            print(
                f"  Mean Macro-F1: "
                f"{comparison[model]['mean_macro_f1']:.4f}"
            )

        else:

            print(
                "\n  ✗ INCOMPLETE"
            )

            print(
                "  Cannot use this encoder "
                "for shared-encoder selection."
            )

    # ========================================================
    # SELECT SHARED ENCODER
    # ========================================================

    section(
        "SHARED ENCODER SELECTION"
    )

    candidates = []

    for model in MODELS:

        if comparison[
            model
        ]["complete"]:

            candidates.append(
                {
                    "model":
                        model,

                    "model_name":
                        MODEL_NAMES[model],

                    "mean_macro_f1":
                        comparison[
                            model
                        ]["mean_macro_f1"],

                    "mean_weighted_f1":
                        comparison[
                            model
                        ]["mean_weighted_f1"],
                }
            )

    candidates.sort(
        key=lambda x:
        x["mean_macro_f1"],
        reverse=True,
    )

    selected_encoder = None

    if candidates:

        print(
            "Complete encoder candidates:"
        )

        for rank, candidate in enumerate(
            candidates,
            start=1,
        ):

            print(
                f"{rank}. "
                f"{candidate['model_name']}"
            )

            print(
                f"   Mean Macro-F1: "
                f"{candidate['mean_macro_f1']:.4f}"
            )

            if (
                candidate[
                    "mean_weighted_f1"
                ]
                is not None
            ):

                print(
                    f"   Mean Weighted-F1: "
                    f"{candidate['mean_weighted_f1']:.4f}"
                )

        selected_encoder = (
            candidates[0]["model"]
        )

        print(
            "\n"
            + "=" * 70
        )

        print(
            "SELECTED SHARED ENCODER"
        )

        print(
            "=" * 70
        )

        print(
            MODEL_NAMES[
                selected_encoder
            ]
        )

    else:

        print(
            "No complete 3-task encoder "
            "is available yet."
        )

    # ========================================================
    # SAVE ENCODER COMPARISON
    # ========================================================

    encoder_output = {

        "project":
            "MindAdapt-XAI",

        "selection_method":
            "Mean Macro-F1 across all three downstream tasks",

        "comparison":
            comparison,

        "complete_candidates":
            candidates,

        "selected_encoder":
            (
                None
                if selected_encoder is None
                else {
                    "model":
                        selected_encoder,

                    "model_name":
                        MODEL_NAMES[
                            selected_encoder
                        ],

                    "mean_macro_f1":
                        candidates[0][
                            "mean_macro_f1"
                        ],
                }
            ),

        "missing_results":
            missing_results,
    }

    # Clean NaN before saving
    encoder_output = clean_for_json(
        encoder_output
    )

    with open(
        ENCODER_JSON,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            encoder_output,
            f,
            indent=4,
        )

    # ========================================================
    # SAVE MASTER JSON
    # ========================================================

    master_output = {

        "project":
            "MindAdapt-XAI",

        "expected_combinations":
            expected,

        "results_found":
            len(rows),

        "results_missing":
            len(missing_results),

        "results":
            detailed_results,

        "missing_results":
            missing_results,

        "encoder_comparison":
            encoder_output,
    }

    master_output = clean_for_json(
        master_output
    )

    with open(
        MASTER_JSON,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            master_output,
            f,
            indent=4,
        )

    # ========================================================
    # FINAL
    # ========================================================

    section(
        "MASTER COMPARISON COMPLETE"
    )

    print(
        f"Expected runs : {expected}"
    )

    print(
        f"Found         : {len(rows)}"
    )

    print(
        f"Missing       : {len(missing_results)}"
    )

    print(
        "\nFiles:"
    )

    print(
        f"  {MASTER_CSV}"
    )

    print(
        f"  {MASTER_JSON}"
    )

    print(
        f"  {ENCODER_JSON}"
    )

    print(
        "\nShared encoder:"
    )

    if selected_encoder:

        print(
            MODEL_NAMES[
                selected_encoder
            ]
        )

    else:

        print(
            "NOT SELECTED YET"
        )

    print(
        "\n" + "=" * 70
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()