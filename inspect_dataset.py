from datasets import load_dataset

print("Loading CoNLL-2003 dataset...")
dataset = load_dataset("conll2003", trust_remote_code=True)
print("Dataset loaded.")
print("Available splits:", list(dataset.keys()))
for split in dataset.keys():
    print(f"{split}: {len(dataset[split])} examples")
    # Show first example
    example = dataset[split][0]
    print(f"  First example tokens: {example['tokens']}")
    print(f"  First example ner_tags: {example['ner_tags']}")
    # Map ner tag ids to labels
    label_list = dataset[split].features["ner_tags"].feature.names
    labels = [label_list[i] for i in example["ner_tags"]]
    print(f"  First example ner_labels: {labels}")
    break  # just show train split
