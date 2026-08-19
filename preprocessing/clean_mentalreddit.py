import hashlib
import json
import re
import sqlite3
import time
from datetime import datetime
from pathlib import Path

from datasets import load_dataset


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_NAME = "dlb/mentalreddit"

OUTPUT_DIR = Path("data/processed/domain_adaptation")

OUTPUT_FILE = OUTPUT_DIR / "mentalreddit_clean.jsonl"

HASH_DB = OUTPUT_DIR / "deduplication.db"

MIN_CHAR_LENGTH = 10
MAX_CHAR_LENGTH = 5000

SAVE_EVERY = 100_000


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text):
    """
    Perform minimal cleaning while preserving
    mental-health-related linguistic information.
    """

    if text is None:
        return None

    text = str(text).strip()

    # Remove deleted/removed comments
    if text.lower() in {"[deleted]", "[removed]"}:
        return None

    # Remove control characters
    text = re.sub(
        r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]",
        " ",
        text
    )

    # Replace URLs with a placeholder
    text = re.sub(
        r"https?://\S+|www\.\S+",
        "<URL>",
        text,
        flags=re.IGNORECASE
    )

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Length filtering
    if len(text) < MIN_CHAR_LENGTH:
        return None

    if len(text) > MAX_CHAR_LENGTH:
        text = text[:MAX_CHAR_LENGTH]

    return text


# ============================================================
# HASH
# ============================================================

def get_hash(text):
    """
    Generate SHA256 hash for exact duplicate detection.
    """

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


# ============================================================
# DATABASE
# ============================================================

def initialize_database():

    connection = sqlite3.connect(HASH_DB)

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS text_hashes (
            hash TEXT PRIMARY KEY
        )
    """)

    connection.commit()

    return connection


def is_duplicate(connection, text_hash):

    cursor = connection.cursor()

    cursor.execute(
        "SELECT 1 FROM text_hashes WHERE hash = ?",
        (text_hash,)
    )

    return cursor.fetchone() is not None


def add_hash(connection, text_hash):

    cursor = connection.cursor()

    cursor.execute(
        "INSERT OR IGNORE INTO text_hashes(hash) VALUES (?)",
        (text_hash,)
    )


# ============================================================
# FORMAT TIME
# ============================================================

def format_elapsed_time(seconds):
    """
    Convert seconds into HH:MM:SS format.
    """

    hours = int(seconds // 3600)

    minutes = int(
        (seconds % 3600) // 60
    )

    secs = seconds % 60

    return (
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{secs:05.2f}"
    )


# ============================================================
# MAIN PROCESSING
# ============================================================

def process_dataset():

    # --------------------------------------------------------
    # START TIMER
    # --------------------------------------------------------

    start_time = time.perf_counter()

    start_timestamp = datetime.now()

    # --------------------------------------------------------
    # CREATE OUTPUT DIRECTORY
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)
    print("MindAdapt-XAI - MentalReddit Cleaning")
    print("=" * 70)

    print(
        f"\nStart time : "
        f"{start_timestamp.strftime('%Y-%m-%d %H:%M:%S')}"
    )

    print("\nLoading MentalReddit in streaming mode...")

    # --------------------------------------------------------
    # LOAD DATASET
    # --------------------------------------------------------

    dataset = load_dataset(
        DATASET_NAME,
        split="train",
        streaming=True
    )

    print("Dataset loaded successfully.")

    # --------------------------------------------------------
    # CHECK DATASET SCHEMA
    # --------------------------------------------------------

    print("\nChecking dataset structure...")

    first_example = next(iter(dataset))

    print("\nExample fields available:")

    print(
        list(first_example.keys())
    )

    # --------------------------------------------------------
    # VERIFY TEXT COLUMN
    # --------------------------------------------------------

    if "body" in first_example:

        TEXT_COLUMN = "body"

    elif "comment" in first_example:

        TEXT_COLUMN = "comment"

    else:

        raise ValueError(
            "\nCould not find the Reddit text column.\n"
            f"Available columns: {list(first_example.keys())}"
        )

    print(
        f"\nText column detected: "
        f"'{TEXT_COLUMN}'"
    )

    # --------------------------------------------------------
    # IMPORTANT
    # --------------------------------------------------------
    # We consumed one example using next().
    #
    # Re-create the streaming dataset so that the first
    # record is not skipped.
    # --------------------------------------------------------

    dataset = load_dataset(
        DATASET_NAME,
        split="train",
        streaming=True
    )

    # --------------------------------------------------------
    # INITIALIZE DATABASE
    # --------------------------------------------------------

    connection = initialize_database()

    # --------------------------------------------------------
    # COUNTERS
    # --------------------------------------------------------

    total = 0

    saved = 0

    deleted = 0

    empty = 0

    duplicates = 0

    # --------------------------------------------------------
    # START PROCESSING
    # --------------------------------------------------------

    print("\nStarting preprocessing...\n")

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as output:

        for example in dataset:

            total += 1

            # ------------------------------------------------
            # GET TEXT
            # ------------------------------------------------

            original_text = example.get(
                TEXT_COLUMN
            )

            # ------------------------------------------------
            # MISSING TEXT
            # ------------------------------------------------

            if original_text is None:

                empty += 1

                continue

            original_text = str(
                original_text
            ).strip()

            # ------------------------------------------------
            # DELETED / REMOVED
            # ------------------------------------------------

            if original_text.lower() in {
                "[deleted]",
                "[removed]"
            }:

                deleted += 1

                continue

            # ------------------------------------------------
            # CLEAN TEXT
            # ------------------------------------------------

            text = clean_text(
                original_text
            )

            if text is None:

                empty += 1

                continue

            # ------------------------------------------------
            # DUPLICATE DETECTION
            # ------------------------------------------------

            text_hash = get_hash(
                text
            )

            if is_duplicate(
                connection,
                text_hash
            ):

                duplicates += 1

                continue

            # ------------------------------------------------
            # STORE HASH
            # ------------------------------------------------

            add_hash(
                connection,
                text_hash
            )

            # ------------------------------------------------
            # CREATE RECORD
            # ------------------------------------------------

            record = {
                "id": example.get("id"),
                "subreddit": example.get("subreddit"),
                "text": text
            }

            # ------------------------------------------------
            # WRITE JSONL
            # ------------------------------------------------

            output.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

            saved += 1

            # ------------------------------------------------
            # PERIODIC COMMIT + PROGRESS
            # ------------------------------------------------

            if saved % SAVE_EVERY == 0:

                connection.commit()

                current_time = time.perf_counter()

                elapsed = (
                    current_time -
                    start_time
                )

                processing_speed = (
                    total / elapsed
                    if elapsed > 0
                    else 0
                )

                print(
                    f"Processed       : "
                    f"{total:,}"
                )

                print(
                    f"Saved           : "
                    f"{saved:,}"
                )

                print(
                    f"Duplicates      : "
                    f"{duplicates:,}"
                )

                print(
                    f"Deleted/removed : "
                    f"{deleted:,}"
                )

                print(
                    f"Invalid/empty   : "
                    f"{empty:,}"
                )

                print(
                    f"Elapsed time    : "
                    f"{format_elapsed_time(elapsed)}"
                )

                print(
                    f"Processing speed: "
                    f"{processing_speed:,.2f} "
                    f"records/sec"
                )

                print("-" * 70)

    # --------------------------------------------------------
    # FINAL DATABASE COMMIT
    # --------------------------------------------------------

    connection.commit()

    connection.close()

    # --------------------------------------------------------
    # END TIMER
    # --------------------------------------------------------

    end_time = time.perf_counter()

    end_timestamp = datetime.now()

    total_time = (
        end_time -
        start_time
    )

    # --------------------------------------------------------
    # FINAL SPEED
    # --------------------------------------------------------

    average_speed = (
        total / total_time
        if total_time > 0
        else 0
    )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print("\n" + "=" * 70)
    print("PREPROCESSING COMPLETE")
    print("=" * 70)

    print(
        f"\nStart time              : "
        f"{start_timestamp.strftime('%Y-%m-%d %H:%M:%S')}"
    )

    print(
        f"End time                : "
        f"{end_timestamp.strftime('%Y-%m-%d %H:%M:%S')}"
    )

    print("\n" + "-" * 70)
    print("DATASET STATISTICS")
    print("-" * 70)

    print(
        f"Total records processed : "
        f"{total:,}"
    )

    print(
        f"Saved clean comments    : "
        f"{saved:,}"
    )

    print(
        f"Deleted/removed         : "
        f"{deleted:,}"
    )

    print(
        f"Empty/invalid           : "
        f"{empty:,}"
    )

    print(
        f"Duplicates removed      : "
        f"{duplicates:,}"
    )

    print("\n" + "-" * 70)
    print("EXECUTION PERFORMANCE")
    print("-" * 70)

    print(
        f"Total execution time    : "
        f"{format_elapsed_time(total_time)}"
    )

    print(
        f"Average processing rate : "
        f"{average_speed:,.2f} records/sec"
    )

    if total_time > 0:

        records_per_minute = (
            total / total_time
        ) * 60

        print(
            f"Average processing rate : "
            f"{records_per_minute:,.2f} records/min"
        )

    print("\n" + "-" * 70)
    print("OUTPUT")
    print("-" * 70)

    print(
        f"\nClean dataset saved to:"
        f"\n{OUTPUT_FILE}"
    )

    print(
        f"\nDeduplication database:"
        f"\n{HASH_DB}"
    )

    print("\n" + "=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    process_dataset()