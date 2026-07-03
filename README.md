# NER Demo: Named Entity Recognition with spaCy and Hugging Face Transformers

This mini-project demonstrates how to perform Named Entity Recognition (NER) on English text using:
- spaCy's pre-trained English model (`en_core_web_sm`)
- Hugging Face Transformers model (`dslim/bert-base-NER`)

## Files

- `sample_data.txt`: A few example sentences for demonstration.
- `ner_demo.py`: Main script that loads both models and prints detected entities.
- `download_spacy_model.py`: Helper to download the spaCy model (run once).
- `evaluate_ner.py`: (Optional) A simple evaluation script that compares spaCy predictions against a small rule-based label set (for demonstration only).
- `fine_tune_ner.py`: (Optional) A template for fine-tuning a transformer-based NER model (requires a labeled dataset).

## Setup

1. **Create a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download the spaCy model:**
   ```bash
   python download_spacy_model.py
   ```
   (This will download `en_core_web_sm` if not already present.)

## Usage

Run the demo:
```bash
python ner_demo.py
```

You will see output similar to:

```
=== Named Entity Recognition Demo ===

Loading spaCy model...
spaCy model loaded.

Loading Hugging Face model (this may take a moment)...
Hugging Face model loaded.

--- Sentence 1 ---
Text: Apple Inc. is planning to open a new store in Cupertino next month.

spaCy entities:
  - Apple Inc. (ORG) [0:10]
  - Cupertino (LOC) [41:50]

Hugging Face entities:
  - Apple Inc. (ORG) [score: 0.99]
  - Cupertino (LOC) [score: 0.98]

...
```

## Notes

- The Hugging Face model (`dslim/bert-base-NER`) uses the `aggregation_strategy="simple"` to merge subword tokens.
- The evaluation script (`evaluate_ner.py`) is for illustrative purposes only; it uses a very simple rule-based labeling to compute pseudo-metrics.
- For a real-world application, you would need a properly annotated dataset (e.g., CoNLL-2003) and consider fine-tuning the model on your domain.

## Next Steps

- Replace the sample data with your own news articles or documents.
- Experiment with different spaCy models (e.g., `en_core_web_trf` for transformer-based spaCy).
- Fine-tune the Hugging Face model on a domain-specific dataset using the `fine_tune_ner.py` template as a starting point.
- Build a simple web interface with Gradio or Streamlit for interactive use.

## License

This is a demo project for educational purposes.
