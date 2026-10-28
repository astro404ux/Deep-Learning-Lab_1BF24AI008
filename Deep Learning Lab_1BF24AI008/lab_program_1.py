from datasets import load_dataset

print("=== 1. Loading Dataset from Hugging Face Hub ===")
# Loading a small subset of the CIFAR-10 dataset for exploration
dataset = load_dataset("uoft-cs/cifar10", split="train[:1%]")

print("\nDataset Structure:")
print(dataset)

print("\nSample Data Point:")
print(dataset[0])

print("\n=== 2. Dataset & Model Card Information ===")
print("Hugging Face Hub hosts datasets and models with 'Model Cards' and 'Dataset Cards'")
print("that provide documentation on intended use, limitations, and data collection procedures.")