import spacy
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
import torch

def load_spacy_model():
    """Load spaCy's English NER model."""
    return spacy.load("en_core_web_sm")

def load_hf_model():
    """Load a Hugging Face NER model (DS BERT base NER)."""
    model_name = "dslim/bert-base-NER"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(model_name)
    nlp = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")
    return nlp

def extract_entities_spacy(doc):
    """Extract entities from a spaCy Doc object."""
    entities = []
    for ent in doc.ents:
        entities.append({
            "text": ent.text,
            "label": ent.label_,
            "start": ent.start_char,
            "end": ent.end_char
        })
    return entities

def extract_entities_hf(nlp_pipeline, text):
    """Extract entities from Hugging Face pipeline."""
    # The pipeline returns a list of dicts with keys: word, score, entity, index, start, end
    raw_entities = nlp_pipeline(text)
    entities = []
    for ent in raw_entities:
        entities.append({
            "text": ent["word"],
            "label": ent["entity_group"],  # Note: aggregation_strategy='simple' gives 'entity_group'
            "score": ent["score"],
            "start": ent["start"],
            "end": ent["end"]
        })
    return entities

def main():
    # Sample text
    with open("sample_data.txt", "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    
    print("=== Named Entity Recognition Demo ===\n")
    
    # Load spaCy model
    print("Loading spaCy model...")
    nlp_spacy = load_spacy_model()
    print("spaCy model loaded.\n")
    
    # Load Hugging Face model (optional, can be slow to download first time)
    print("Loading Hugging Face model (this may take a moment)...")
    try:
        nlp_hf = load_hf_model()
        print("Hugging Face model loaded.\n")
        hf_available = True
    except Exception as e:
        print(f"Could not load Hugging Face model: {e}")
        print("Skipping HF model.\n")
        hf_available = False
    
    for i, line in enumerate(lines):
        print(f"--- Sentence {i+1} ---")
        print(f"Text: {line}")
        
        # spaCy
        doc = nlp_spacy(line)
        spacy_ents = extract_entities_spacy(doc)
        print("\nspaCy entities:")
        for ent in spacy_ents:
            print(f"  - {ent['text']} ({ent['label']}) [{ent['start']}:{ent['end']}]")
        
        # Hugging Face
        if hf_available:
            hf_ents = extract_entities_hf(nlp_hf, line)
            print("\nHugging Face entities:")
            for ent in hf_ents:
                print(f"  - {ent['text']} ({ent['label']}) [score: {ent['score']:.2f}]")
        print("\n" + "="*50 + "\n")

if __name__ == "__main__":
    main()
