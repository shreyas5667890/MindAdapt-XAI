import json
from pathlib import Path
import hashlib


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    "data/processed/domain_adaptation/mentalreddit_clean.jsonl"
)

TRAIN_FILE = Path(
    "data/processed/domain_adaptation/mentalreddit_train.jsonl"
)

VALIDATION_FILE = Path(
    "data/processed/domain_adaptation/mentalreddit_validation.jsonl"
)

VALIDATION_RATIO = 0.01


# ============================================================
# DETERMINISTIC SPLIT
# ============================================================

def assign_split(record_id):

    """
    Deterministically assign a record to train/validation.

    Using the record ID ensures that the same comment always
    receives the same split if this script is run again.
    """

    hash_value = hashlib.md5(
        str(record_id).encode("utf-8")
    ).hexdigest()

    numeric_value = int(
        hash_value[:8],
        16
    )

    normalized = numeric_value / 0xFFFFFFFF

    if normalized < VALIDATION_RATIO:
        return "validation"

    return "train"


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("MindAdapt-XAI")
    print("MentalReddit DAPT Train/Validation Split")
    print("=" * 70)

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Input file not found:\n{INPUT_FILE}"
        )

    TRAIN_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    total = 0
    train_count = 0
    validation_count = 0

    print()
    print("Creating deterministic split...")
    print()

    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8"
    ) as source, \
        open(
            TRAIN_FILE,
            "w",
            encoding="utf-8"
        ) as train_file, \
        open(
            VALIDATION_FILE,
            "w",
            encoding="utf-8"
        ) as validation_file:

        for line in source:

            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError:

                print(
                    "Warning: skipping invalid JSON."
                )

                continue

            record_id = record.get("id")

            if record_id is None:

                print(
                    "Warning: record without ID skipped."
                )

                continue

            split = assign_split(record_id)

            output_line = (
                json.dumps(
                    record,
                    ensure_ascii=False
                )
                + "\n"
            )

            if split == "validation":

                validation_file.write(
                    output_line
                )

                validation_count += 1

            else:

                train_file.write(
                    output_line
                )

                train_count += 1

            total += 1

            if total % 500_000 == 0:

                print(
                    f"Processed: {total:,}"
                )

    # ========================================================
    # Statistics
    # ========================================================

    train_percentage = (
        train_count / total * 100
        if total
        else 0
    )

    validation_percentage = (
        validation_count / total * 100
        if total
        else 0
    )

    print()
    print("=" * 70)
    print("SPLIT COMPLETE")
    print("=" * 70)

    print(
        f"\nTotal records       : "
        f"{total:,}"
    )

    print(
        f"Training records    : "
        f"{train_count:,}"
    )

    print(
        f"Validation records  : "
        f"{validation_count:,}"
    )

    print(
        f"\nTraining percentage : "
        f"{train_percentage:.4f}%"
    )

    print(
        f"Validation percentage: "
        f"{validation_percentage:.4f}%"
    )

    print(
        f"\nTraining file:\n"
        f"{TRAIN_FILE}"
    )

    print(
        f"\nValidation file:\n"
        f"{VALIDATION_FILE}"
    )

    print("\n" + "=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()