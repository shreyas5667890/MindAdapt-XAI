import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    "data/processed/domain_adaptation/mentalreddit_clean.jsonl"
)

OUTPUT_FILE = Path(
    "data/processed/domain_adaptation/corpus_statistics.json"
)

# Number of samples used for approximate percentile calculation
RESERVOIR_SIZE = 100_000

# Number of top subreddits to display
TOP_SUBREDDITS = 30


# ============================================================
# RESERVOIR SAMPLING
# ============================================================

class ReservoirSampler:

    def __init__(self, size):
        self.size = size
        self.samples = []
        self.count = 0

    def add(self, value):

        self.count += 1

        if len(self.samples) < self.size:
            self.samples.append(value)
            return

        # Reservoir sampling
        index = random.randint(0, self.count - 1)

        if index < self.size:
            self.samples[index] = value


# ============================================================
# PERCENTILE
# ============================================================

def percentile(values, p):

    if not values:
        return 0

    values = sorted(values)

    index = (len(values) - 1) * p

    lower = math.floor(index)
    upper = math.ceil(index)

    if lower == upper:
        return values[lower]

    return (
        values[lower]
        + (values[upper] - values[lower]) * (index - lower)
    )


# ============================================================
# MAIN ANALYSIS
# ============================================================

def analyze():

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Input file not found:\n{INPUT_FILE}"
        )

    print("=" * 70)
    print("MindAdapt-XAI - MentalReddit Corpus Analysis")
    print("=" * 70)

    print(f"\nInput file:")
    print(INPUT_FILE)

    print("\nReading clean corpus...\n")

    # --------------------------------------------------------
    # Counters
    # --------------------------------------------------------

    total_records = 0

    missing_id = 0
    missing_subreddit = 0
    missing_text = 0

    url_records = 0

    very_short = 0
    short = 0
    medium = 0
    long = 0
    very_long = 0

    total_characters = 0
    total_words = 0

    min_chars = None
    max_chars = 0

    min_words = None
    max_words = 0

    subreddit_counter = Counter()

    # --------------------------------------------------------
    # Reservoir samplers
    # --------------------------------------------------------

    character_sampler = ReservoirSampler(
        RESERVOIR_SIZE
    )

    word_sampler = ReservoirSampler(
        RESERVOIR_SIZE
    )

    # --------------------------------------------------------
    # Read JSONL
    # --------------------------------------------------------

    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError:

                print(
                    "Warning: invalid JSON record encountered."
                )

                continue

            total_records += 1

            # ------------------------------------------------
            # ID
            # ------------------------------------------------

            if record.get("id") is None:
                missing_id += 1

            # ------------------------------------------------
            # Subreddit
            # ------------------------------------------------

            subreddit = record.get("subreddit")

            if not subreddit:

                missing_subreddit += 1

            else:

                subreddit_counter[
                    str(subreddit)
                ] += 1

            # ------------------------------------------------
            # Text
            # ------------------------------------------------

            text = record.get("text")

            if not text:

                missing_text += 1
                continue

            text = str(text)

            # ------------------------------------------------
            # Character statistics
            # ------------------------------------------------

            char_length = len(text)

            total_characters += char_length

            character_sampler.add(char_length)

            if min_chars is None:
                min_chars = char_length

            else:
                min_chars = min(
                    min_chars,
                    char_length
                )

            max_chars = max(
                max_chars,
                char_length
            )

            # ------------------------------------------------
            # Word statistics
            # ------------------------------------------------

            words = text.split()

            word_count = len(words)

            total_words += word_count

            word_sampler.add(word_count)

            if min_words is None:
                min_words = word_count

            else:
                min_words = min(
                    min_words,
                    word_count
                )

            max_words = max(
                max_words,
                word_count
            )

            # ------------------------------------------------
            # Length categories
            # ------------------------------------------------

            if char_length < 20:

                very_short += 1

            elif char_length < 100:

                short += 1

            elif char_length < 500:

                medium += 1

            elif char_length < 1000:

                long += 1

            else:

                very_long += 1

            # ------------------------------------------------
            # URL
            # ------------------------------------------------

            if "<URL>" in text:

                url_records += 1

            # ------------------------------------------------
            # Progress
            # ------------------------------------------------

            if total_records % 500_000 == 0:

                print(
                    f"Processed: "
                    f"{total_records:,}"
                )

    # ========================================================
    # Calculate statistics
    # ========================================================

    avg_characters = (
        total_characters / total_records
        if total_records
        else 0
    )

    avg_words = (
        total_words / total_records
        if total_records
        else 0
    )

    char_percentiles = {
        "p50": percentile(
            character_sampler.samples,
            0.50
        ),
        "p75": percentile(
            character_sampler.samples,
            0.75
        ),
        "p90": percentile(
            character_sampler.samples,
            0.90
        ),
        "p95": percentile(
            character_sampler.samples,
            0.95
        ),
        "p99": percentile(
            character_sampler.samples,
            0.99
        ),
    }

    word_percentiles = {
        "p50": percentile(
            word_sampler.samples,
            0.50
        ),
        "p75": percentile(
            word_sampler.samples,
            0.75
        ),
        "p90": percentile(
            word_sampler.samples,
            0.90
        ),
        "p95": percentile(
            word_sampler.samples,
            0.95
        ),
        "p99": percentile(
            word_sampler.samples,
            0.99
        ),
    }

    # ========================================================
    # Results
    # ========================================================

    statistics_report = {

        "dataset": {
            "name": "MentalReddit",
            "processed_file": str(INPUT_FILE),
            "total_records": total_records
        },

        "data_quality": {
            "missing_id": missing_id,
            "missing_subreddit": missing_subreddit,
            "missing_text": missing_text,
            "records_containing_url": url_records
        },

        "character_statistics": {
            "minimum": min_chars,
            "maximum": max_chars,
            "average": avg_characters,
            "percentiles": char_percentiles
        },

        "word_statistics": {
            "minimum": min_words,
            "maximum": max_words,
            "average": avg_words,
            "percentiles": word_percentiles
        },

        "length_distribution": {
            "under_20_chars": very_short,
            "20_to_99_chars": short,
            "100_to_499_chars": medium,
            "500_to_999_chars": long,
            "1000_plus_chars": very_long
        },

        "subreddits": {
            "unique_count": len(
                subreddit_counter
            ),
            "top_subreddits": [
                {
                    "subreddit": name,
                    "count": count
                }
                for name, count
                in subreddit_counter.most_common(
                    TOP_SUBREDDITS
                )
            ]
        }
    }

    # ========================================================
    # Save report
    # ========================================================

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            statistics_report,
            file,
            indent=4
        )

    # ========================================================
    # Display results
    # ========================================================

    print("\n")
    print("=" * 70)
    print("CORPUS ANALYSIS COMPLETE")
    print("=" * 70)

    print(
        f"\nTotal records       : "
        f"{total_records:,}"
    )

    print(
        f"Average characters : "
        f"{avg_characters:.2f}"
    )

    print(
        f"Average words      : "
        f"{avg_words:.2f}"
    )

    print(
        f"Minimum characters : "
        f"{min_chars}"
    )

    print(
        f"Maximum characters : "
        f"{max_chars}"
    )

    print("\nCharacter percentiles:")

    for key, value in char_percentiles.items():

        print(
            f"  {key}: {value:.2f}"
        )

    print("\nWord percentiles:")

    for key, value in word_percentiles.items():

        print(
            f"  {key}: {value:.2f}"
        )

    print("\nLength distribution:")

    print(
        f"  < 20 characters     : "
        f"{very_short:,}"
    )

    print(
        f"  20-99 characters    : "
        f"{short:,}"
    )

    print(
        f"  100-499 characters  : "
        f"{medium:,}"
    )

    print(
        f"  500-999 characters  : "
        f"{long:,}"
    )

    print(
        f"  1000+ characters    : "
        f"{very_long:,}"
    )

    print(
        f"\nUnique subreddits    : "
        f"{len(subreddit_counter):,}"
    )

    print("\nTop subreddits:")

    for subreddit, count in subreddit_counter.most_common(
        TOP_SUBREDDITS
    ):

        print(
            f"  {subreddit:<30} "
            f"{count:,}"
        )

    print("\nData quality:")

    print(
        f"  Missing IDs         : "
        f"{missing_id:,}"
    )

    print(
        f"  Missing subreddits  : "
        f"{missing_subreddit:,}"
    )

    print(
        f"  Missing text        : "
        f"{missing_text:,}"
    )

    print(
        f"  Records with URLs   : "
        f"{url_records:,}"
    )

    print(
        f"\nStatistics saved to:"
        f"\n{OUTPUT_FILE}"
    )

    print("\n" + "=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    analyze()