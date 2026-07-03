import spacy
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

def load_spacy_model():
    return spacy.load("en_core_web_sm")

def load_hf_model():
    model_name = "dslim/bert-base-NER"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(model_name)
    nlp = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")
    return nlp

def extract_entities_spacy(doc):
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
    raw_entities = nlp_pipeline(text)
    entities = []
    for ent in raw_entities:
        entities.append({
            "text": ent["word"],
            "label": ent["entity_group"],
            "score": ent["score"],
            "start": ent["start"],
            "end": ent["end"]
        })
    return entities

def main():
    with open("sample_data2.txt", "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    
    print("=== NER Demo on Sample Data 2 ===\n")
    
    nlp_spacy = load_spacy_model()
    nlp_hf = load_hf_model()
    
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
        hf_ents = extract_entities_hf(nlp_hf, line)
        print("\nHugging Face entities:")
        for ent in hf_ents:
            print(f"  - {ent['text']} ({ent['label']}) [score: {ent['score']:.2f}]")
        print("\n" + "="*50 + "\n")

if __name__ == "__main__":
    main()
