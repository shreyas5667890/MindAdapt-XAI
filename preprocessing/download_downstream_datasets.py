import json
from pathlib import Path

from datasets import load_dataset


# ============================================================
# MindAdapt-XAI
# Downstream Dataset Downloader
# ============================================================
#
# Downloads the candidate datasets for:
#
#   1. Depression Detection
#   2. Depression Severity Prediction
#   3. DSM-5 Symptom Detection
#
# IMPORTANT:
# This script PRESERVES the original Hugging Face datasets.
# No cleaning, merging, deduplication, or relabeling is
# performed at this stage.
#
# ============================================================


# ============================================================
# BASE DIRECTORY
# ============================================================

BASE_DIR = Path("data/downstream")


DEPRESSION_DIR = (
    BASE_DIR / "depression_detection"
)

SEVERITY_DIR = (
    BASE_DIR / "depression_severity"
)

DSM5_DIR = (
    BASE_DIR / "dsm5_symptoms"
)


# ============================================================
# DATASET CONFIGURATION
# ============================================================

DEPRESSION_DATASETS = {

    "Jillian_Depression_detection_reddit":
        "Jillian/Depression_detection_reddit",

    "ShreyaR_DepressionDetection":
        "ShreyaR/DepressionDetection",

    "thePixel42_depression_detection":
        "thePixel42/depression-detection",

    "Moriacrafter_test_DepressionDetection_json":
        "Moriacrafter/test_DepressionDetection_json",
}


SEVERITY_DATASETS = {

    "siyangliu_Depression_Severity_Dataset":
        "siyangliu/Depression_Severity_Dataset",

    "jordanfan_depression_severity_all":
        "jordanfan/depression_severity_all",

    "paper_Luyen_Sang_Depression_Severity_Dataset_pred":
        "paper-Luyen-Sang/Depression_Severity_Dataset_pred",

    "gaurkumarsoni_Depression_Severity_Dataset":
        "gaurkumarsoni/Depression_Severity_Dataset",
}


DSM5_DATASETS = {

    "Jeol0519_redsm5_depression":
        "Jeol0519/redsm5_depression",

    "irlab_udc_redsm5":
        "irlab-udc/redsm5",
}


# ============================================================
# CREATE DIRECTORIES
# ============================================================

def create_directories():

    print("\nCreating directories...")

    DEPRESSION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    SEVERITY_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    DSM5_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Directories ready.")


# ============================================================
# SAVE DATASET
# ============================================================

def save_dataset(
    dataset,
    output_directory,
    dataset_name,
):

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        f"\nSaving dataset: "
        f"{dataset_name}"
    )

    # --------------------------------------------------------
    # DatasetDict
    # --------------------------------------------------------

    if hasattr(
        dataset,
        "keys",
    ):

        metadata = {
            "dataset_name": dataset_name,
            "splits": {},
        }

        for split_name in dataset.keys():

            split_dataset = (
                dataset[split_name]
            )

            split_file = (
                output_directory
                / f"{split_name}.jsonl"
            )

            print(
                f"  Saving split: "
                f"{split_name}"
            )

            split_dataset.to_json(
                split_file,
                orient="records",
                lines=True,
                force_ascii=False,
            )

            metadata["splits"][
                split_name
            ] = {
                "records": len(
                    split_dataset
                ),
                "file": str(
                    split_file
                ),
                "columns": (
                    split_dataset.column_names
                ),
            }

        # ----------------------------------------------------
        # Metadata
        # ----------------------------------------------------

        metadata_file = (
            output_directory
            / "metadata.json"
        )

        with open(
            metadata_file,
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                metadata,
                f,
                indent=4,
                ensure_ascii=False,
            )

        return

    # --------------------------------------------------------
    # Single Dataset
    # --------------------------------------------------------

    output_file = (
        output_directory
        / "data.jsonl"
    )

    dataset.to_json(
        output_file,
        orient="records",
        lines=True,
        force_ascii=False,
    )

    metadata = {
        "dataset_name": dataset_name,
        "records": len(dataset),
        "file": str(output_file),
        "columns": dataset.column_names,
    }

    metadata_file = (
        output_directory
        / "metadata.json"
    )

    with open(
        metadata_file,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            metadata,
            f,
            indent=4,
            ensure_ascii=False,
        )


# ============================================================
# DOWNLOAD ONE DATASET
# ============================================================

def download_dataset(
    dataset_name,
    hf_dataset,
    category_directory,
):

    print("\n" + "=" * 70)

    print(
        f"Downloading: {dataset_name}"
    )

    print(
        f"Hugging Face: {hf_dataset}"
    )

    print("=" * 70)

    output_directory = (
        category_directory
        / dataset_name
    )

    try:

        dataset = load_dataset(
            hf_dataset,
        )

        print(
            "\nDataset loaded successfully."
        )

        # ----------------------------------------------------
        # Dataset information
        # ----------------------------------------------------

        if hasattr(
            dataset,
            "keys",
        ):

            print(
                "\nAvailable splits:"
            )

            for split_name in (
                dataset.keys()
            ):

                split = dataset[
                    split_name
                ]

                print(
                    f"  {split_name}: "
                    f"{len(split):,} rows"
                )

                print(
                    f"  Columns: "
                    f"{split.column_names}"
                )

        else:

            print(
                f"\nRows: "
                f"{len(dataset):,}"
            )

            print(
                f"Columns: "
                f"{dataset.column_names}"
            )

        # ----------------------------------------------------
        # Save
        # ----------------------------------------------------

        save_dataset(
            dataset=dataset,
            output_directory=(
                output_directory
            ),
            dataset_name=(
                hf_dataset
            ),
        )

        print(
            "\nDownload completed."
        )

        print(
            f"Saved to: "
            f"{output_directory}"
        )

        return True

    except Exception as error:

        print(
            "\nDOWNLOAD FAILED"
        )

        print(
            f"Dataset: {hf_dataset}"
        )

        print(
            f"Error: {error}"
        )

        print(
            "\nThe script will continue "
            "with the remaining datasets."
        )

        return False


# ============================================================
# DOWNLOAD CATEGORY
# ============================================================

def download_category(
    category_name,
    datasets,
    output_directory,
):

    print("\n\n")

    print("#" * 70)

    print(
        f"# {category_name}"
    )

    print("#" * 70)

    successful = 0

    failed = 0

    for dataset_name, hf_dataset in (
        datasets.items()
    ):

        success = download_dataset(
            dataset_name=dataset_name,
            hf_dataset=hf_dataset,
            category_directory=(
                output_directory
            ),
        )

        if success:

            successful += 1

        else:

            failed += 1

    print("\n" + "-" * 70)

    print(
        f"{category_name} summary"
    )

    print(
        f"Successful : {successful}"
    )

    print(
        f"Failed     : {failed}"
    )

    print("-" * 70)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)

    print(
        "MindAdapt-XAI"
    )

    print(
        "Downstream Dataset Downloader"
    )

    print("=" * 70)

    create_directories()

    # --------------------------------------------------------
    # Depression Detection
    # --------------------------------------------------------

    download_category(
        category_name=(
            "DEPRESSION DETECTION"
        ),
        datasets=DEPRESSION_DATASETS,
        output_directory=(
            DEPRESSION_DIR
        ),
    )

    # --------------------------------------------------------
    # Depression Severity
    # --------------------------------------------------------

    download_category(
        category_name=(
            "DEPRESSION SEVERITY"
        ),
        datasets=SEVERITY_DATASETS,
        output_directory=(
            SEVERITY_DIR
        ),
    )

    # --------------------------------------------------------
    # DSM-5
    # --------------------------------------------------------

    download_category(
        category_name=(
            "DSM-5 SYMPTOM DETECTION"
        ),
        datasets=DSM5_DATASETS,
        output_directory=(
            DSM5_DIR
        ),
    )

    # --------------------------------------------------------
    # Complete
    # --------------------------------------------------------

    print(
        "\n\n" + "=" * 70
    )

    print(
        "DOWNLOAD PROCESS COMPLETED"
    )

    print(
        "=" * 70
    )

    print(
        "\nDownloaded datasets are stored under:"
    )

    print(
        "data/downstream/"
    )

    print(
        "\nNo cleaning or merging has been performed."
    )

    print(
        "The next step is dataset inspection."
    )

    print(
        "=" * 70
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()