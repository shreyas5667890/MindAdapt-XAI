from pathlib import Path
import requests


# ============================================================
# MindAdapt-XAI
# DSM-5 Dataset Downloader
# ============================================================
#
# Downloads:
#
#   1. Jeol0519/redsm5_depression
#   2. irlab-udc/redsm5
#
# The files are downloaded directly from Hugging Face.
#
# This is intentional because Jeol0519/redsm5_depression
# contains separate posts and annotation CSV files that cannot
# be loaded correctly as one Hugging Face dataset configuration.
# ============================================================


# ============================================================
# PATHS
# ============================================================

OUTPUT_DIR = Path(
    "data/downstream/dsm5_symptoms"
)


# ============================================================
# DATASET FILES
# ============================================================

DATASETS = {

    "Jeol0519_redsm5_depression": {

        "base_url": (
            "https://huggingface.co/datasets/"
            "Jeol0519/redsm5_depression/"
            "resolve/main/"
        ),

        "files": [
            "redsm5_posts.csv",
            "redsm5_annotations.csv",
        ],
    },

    "irlab_udc_redsm5": {

        "base_url": (
            "https://huggingface.co/datasets/"
            "irlab-udc/redsm5/"
            "resolve/main/"
        ),

        "files": [
            "redsm5_posts.csv",
            "redsm5_annotations.csv",
        ],
    },
}


# ============================================================
# DOWNLOAD FUNCTION
# ============================================================

def download_file(
    url,
    output_file,
    headers=None,
):

    print(
        f"\nDownloading:"
    )

    print(
        f"  URL: {url}"
    )

    print(
        f"  Destination: {output_file}"
    )

    try:

        response = requests.get(
            url,
            headers=headers,
            stream=True,
            timeout=60,
        )

        # ----------------------------------------------------
        # Check response
        # ----------------------------------------------------

        if response.status_code != 200:

            print(
                f"\nDownload failed."
            )

            print(
                f"HTTP status: "
                f"{response.status_code}"
            )

            if response.status_code == 401:

                print(
                    "\nThis dataset probably "
                    "requires authentication "
                    "or gated access."
                )

            elif response.status_code == 403:

                print(
                    "\nAccess denied."
                )

            return False

        # ----------------------------------------------------
        # Save
        # ----------------------------------------------------

        output_file.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        total_size = (
            int(
                response.headers.get(
                    "content-length",
                    0,
                )
            )
        )

        downloaded = 0

        with open(
            output_file,
            "wb",
        ) as file:

            for chunk in response.iter_content(
                chunk_size=1024 * 1024
            ):

                if not chunk:

                    continue

                file.write(
                    chunk
                )

                downloaded += len(
                    chunk
                )

                if total_size:

                    percentage = (
                        downloaded
                        / total_size
                        * 100
                    )

                    print(
                        f"\rProgress: "
                        f"{percentage:6.2f}%",
                        end="",
                    )

        print()

        print(
            "Download successful."
        )

        return True

    except Exception as error:

        print(
            "\nDownload error:"
        )

        print(
            error
        )

        return False


# ============================================================
# DOWNLOAD DATASET
# ============================================================

def download_dataset(
    dataset_name,
    config,
):

    print(
        "\n" + "=" * 70
    )

    print(
        f"DATASET: {dataset_name}"
    )

    print(
        "=" * 70
    )

    dataset_directory = (
        OUTPUT_DIR
        / dataset_name
    )

    dataset_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    successful = 0

    failed = 0

    for filename in (
        config["files"]
    ):

        url = (
            config["base_url"]
            + filename
        )

        output_file = (
            dataset_directory
            / filename
        )

        # ----------------------------------------------------
        # Skip existing file
        # ----------------------------------------------------

        if output_file.exists():

            print(
                f"\nAlready exists:"
            )

            print(
                output_file
            )

            successful += 1

            continue

        # ----------------------------------------------------
        # Download
        # ----------------------------------------------------

        success = download_file(
            url=url,
            output_file=output_file,
        )

        if success:

            successful += 1

        else:

            failed += 1

    print(
        "\n" + "-" * 70
    )

    print(
        f"Successful files: "
        f"{successful}"
    )

    print(
        f"Failed files: "
        f"{failed}"
    )

    print(
        "-" * 70
    )

    return (
        failed == 0
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "=" * 70
    )

    print(
        "MindAdapt-XAI"
    )

    print(
        "DSM-5 Dataset Downloader"
    )

    print(
        "=" * 70
    )

    print(
        "\nOutput directory:"
    )

    print(
        OUTPUT_DIR
    )

    results = {}

    # --------------------------------------------------------
    # Download all DSM-5 datasets
    # --------------------------------------------------------

    for dataset_name, config in (
        DATASETS.items()
    ):

        results[
            dataset_name
        ] = download_dataset(
            dataset_name,
            config,
        )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print(
        "\n\n" + "=" * 70
    )

    print(
        "DSM-5 DOWNLOAD SUMMARY"
    )

    print(
        "=" * 70
    )

    for dataset_name, success in (
        results.items()
    ):

        status = (
            "SUCCESS"
            if success
            else "PARTIAL / FAILED"
        )

        print(
            f"{dataset_name}: "
            f"{status}"
        )

    print(
        "\nFiles are stored under:"
    )

    print(
        OUTPUT_DIR
    )

    print(
        "=" * 70
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()