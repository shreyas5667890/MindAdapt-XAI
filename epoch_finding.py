import torch

checkpoint = torch.load(
    "models/multitask/roberta/best/multitask_training_state.pt",
    map_location="cpu"
)

print("Saved epoch:", checkpoint["epoch"])
print("Seed:", checkpoint["seed"])