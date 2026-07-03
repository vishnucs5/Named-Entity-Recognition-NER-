import torch
from datasets import Dataset, DatasetDict, ClassLabel, Sequence, Value
from transformers import AutoTokenizer, AutoModelForTokenClassification, TrainingArguments, Trainer
import numpy as np
from seqeval.metrics import classification_report, f1_score

# Define label list (BIO format)
label_list = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]
label2id = {label: i for i, label in enumerate(label_list)}
id2label = {i: label for label, i in label2id.items()}

# Sample data: list of sentences with tokens and NER tags
# We'll create a tiny dataset from our sample sentences
sentences = [
    "Apple Inc. is planning to open a new store in Cupertino next month.",
    "Timothy Cook, the CEO of Apple, announced the partnership with IBM.",
    "The conference will be held in New York City on July 15.",
    "Scientists at Stanford University published a paper about climate change.",
    "Microsoft Corporation reported higher earnings than expected this quarter."
]

# We need to manually label these sentences for demonstration.
# Let's create a simple labeling function (for demo only, not accurate)
def simple_label(sentence):
    # Very naive rule-based labeling for demo
    tokens = sentence.split()
    labels = []
    for token in tokens:
        # Remove punctuation
        clean = token.strip(",.!")
        if "Apple" in token or "IBM" in token or "Microsoft" in token or "Stanford" in token:
            labels.append("B-ORG")
        elif "Cupertino" in token or "New" in token or "York" in token or "City" in token or "July" in token:
            # Handle multi-word: we need to adjust for B-I
            # For simplicity, we'll treat each token separately (not ideal)
            labels.append("B-LOC")
        elif "Cook" in token:
            labels.append("B-PER")
        else:
            labels.append("O")
    return tokens, labels

# Prepare data
token_lists = []
label_lists = []
for sent in sentences:
    tokens, labels = simple_label(sent)
    token_lists.append(tokens)
    label_lists.append([label2id[l] for l in labels])

# Create dataset
dataset = Dataset.from_dict({"tokens": token_lists, "labels": label_lists})
# Split into train and eval (80/20)
dataset = dataset.train_test_split(test_size=0.2, seed=42)
dataset = DatasetDict({"train": dataset["train"], "test": dataset["test"]})

# Load tokenizer and model
model_name = "dslim/bert-base-NER"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForTokenClassification.from_pretrained(
    model_name,
    num_labels=len(label_list),
    id2label=id2label,
    label2id=label2id
)

# Tokenize and align labels
def tokenize_and_align_labels(examples):
    tokenized_inputs = tokenizer(
        examples["tokens"],
        is_split_into_words=True,
        truncation=True,
        is_pretokenized=True,
    )
    labels = []
    for i, label in enumerate(examples["labels"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                label_ids.append(label[word_idx])
            else:
                label_ids.append(-100)  # For subtokens, we ignore loss
            previous_word_idx = word_idx
        labels.append(label_ids)
    tokenized_inputs["labels"] = labels
    return tokenized_inputs

tokenized_dataset = dataset.map(tokenize_and_align_labels, batched=True)

# Define compute_metrics function
def compute_metrics(p):
    predictions, labels = p
    predictions = np.argmax(predictions, axis=2)

    # Remove ignored index (special tokens)
    true_predictions = [
        [label_list[p] for (p, l) in zip(pred, lab) if l != -100]
        for pred, lab in zip(predictions, labels)
    ]
    true_labels = [
        [label_list[l] for (p, l) in zip(pred, lab) if l != -100]
        for pred, lab in zip(predictions, labels)
    ]

    results = {
        "precision": precision_score(true_labels, true_predictions),
        "recall": recall_score(true_labels, true_predictions),
        "f1": f1_score(true_labels, true_predictions),
    }
    return results

# We need to import sklearn metrics
from sklearn.metrics import precision_score, recall_score, f1_score

# Training arguments
training_args = TrainingArguments(
    output_dir="./ner_model",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    push_to_hub=False,
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["test"],
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

# Train
trainer.train()

# Save model
trainer.save_model("./ner_model_finetuned")
tokenizer.save_pretrained("./ner_model_finetuned")

print("Fine-tuning complete. Model saved to ./ner_model_finetuned")
