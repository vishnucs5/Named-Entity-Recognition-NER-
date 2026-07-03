# NER Demo (spaCy + Hugging Face)

This folder contains a small end-to-end demo for **Named Entity Recognition (NER)** on English text using two popular approaches:

- **spaCy** (`en_core_web_sm`): classic pipeline-based NER.
- **Hugging Face Transformers** (`dslim/bert-base-NER`): a transformer-based token classification model.

The scripts load both models and print detected entities for sample inputs.

---

## Contents

- `ner_demo.py`
  - Main script that reads text from `sample_data.txt`, runs NER with **spaCy** and **Hugging Face**, and prints entities.

- `download_spacy_model.py`
  - Helper to download the spaCy model (`en_core_web_sm`) once.

- `evaluate_ner.py`
  - Example/illustrative evaluation script. It creates a small rule-based “pseudo ground truth” and compares it to spaCy predictions.
  - Not intended as a rigorous benchmark.

- `fine_tune_ner.py`
  - Template showing how to fine-tune a transformer NER model with a tiny demo dataset.
  - Uses BIO labels and aligns them to subword tokens.

- `inspect_dataset.py`
  - Utility to inspect the `conll2003` dataset (via Hugging Face `datasets`).

- `sample_data.txt` and `sample_data2.txt`
  - Example sentences used for running the demo.

- `test_sample2.py`
  - Runs the demo on `sample_data2.txt`.

- `requirements.txt`
  - Python dependencies for running the scripts.

---

## Setup

### 1) Create and activate a virtual environment (recommended)

```bash
python -m venv venv
.
venv\Scripts\activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

### 3) Download the spaCy model

```bash
python download_spacy_model.py
```

---

## Run the demo

```bash
python ner_demo.py
```

To run the demo on the second sample file:

```bash
python test_sample2.py
```

---

## Notes

- The Hugging Face pipeline uses `aggregation_strategy="simple"` to combine subword tokens into entity spans.
- The included evaluation and fine-tuning scripts are for learning/demonstration purposes.
- For real projects, you’ll want a properly annotated dataset and a rigorous train/eval split.

---

## License

Educational/demo project.

