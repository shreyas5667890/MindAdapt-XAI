from datasets import load_dataset


DATASET_NAME = "dlb/mentalreddit"


def inspect_dataset():
    print("Loading MentalReddit in streaming mode...")

    dataset = load_dataset(
        DATASET_NAME,
        split="train",
        streaming=True
    )

    print("\nDataset loaded successfully.")
    print("Reading first 5 examples...\n")

    for i, example in enumerate(dataset):
        print(f"Example {i + 1}")
        print("-" * 60)
        print(example)
        print()

        if i == 4:
            break


if __name__ == "__main__":
    inspect_dataset()