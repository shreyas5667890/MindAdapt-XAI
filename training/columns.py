from datasets import load_from_disk

dataset = load_from_disk(
    r"D:\Shreyas\MindAdapt-XAI\data\processed\tokenized\roberta\train"
)

print(dataset)
print(dataset["train"].column_names)