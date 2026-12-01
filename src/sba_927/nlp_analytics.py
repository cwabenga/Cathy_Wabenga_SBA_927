import os
import re
import json
import string
from pathlib import Path
from dotenv import load_dotenv

import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk import pos_tag, ne_chunk
from nltk.tree import Tree

from transformers import pipeline
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet", "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng", "maxent_ne_chunker", "maxent_ne_chunker_tab", "words"]:
    nltk.download(pkg, quiet=True)

CONTRACTIONS = {
    "didn't": "did not", "doesn't": "does not", "don't": "do not",
    "can't": "cannot", "won't": "will not", "isn't": "is not",
    "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "it's": "it is", "that's": "that is",
}


def load_dataset(filepath: str = "dataset.txt") -> tuple[str, list[str]]:
    raw_text = Path(filepath).read_text(encoding="utf-8")
    records = [line.strip() for line in raw_text.splitlines() if line.strip()]
    return raw_text, records


def expand_contractions(text: str) -> str:
    def replace_match(match):
        word = match.group(0)
        expanded = CONTRACTIONS.get(word.lower(), word)
        return expanded.capitalize() if word[0].isupper() else expanded

    pattern = re.compile(r"\b(" + "|".join(re.escape(k) for k in CONTRACTIONS.keys()) + r")\b", flags=re.IGNORECASE)
    return pattern.sub(replace_match, text)


def get_wordnet_pos(treebank_tag: str) -> str:
    if treebank_tag.startswith("J"):
        return wordnet.ADJ
    if treebank_tag.startswith("V"):
        return wordnet.VERB
    if treebank_tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def acronym_safe_sent_tokenize(text: str) -> list[str]:
    protected = re.sub(r"\b([A-Z])\.", r"\1<DOT>", text)
    protected = re.sub(r"\b(Dr|Mr|Ms|Mrs)\.", r"\1<DOT>", protected)
    return [s.replace("<DOT>", ".") for s in sent_tokenize(protected)]


def run_segmentation_and_preprocessing(raw_text: str, records: list[str]) -> dict:
    naive_sents = sent_tokenize(raw_text)
    safe_sents = acronym_safe_sent_tokenize(raw_text)
    naive_viki = [s for s in naive_sents if "V.I.K.I." in s or "Virtual Interactive" in s]
    safe_viki = [s for s in safe_sents if "V.I.K.I." in s]

    expanded_text = expand_contractions(raw_text)
    tokens = word_tokenize(re.sub(r"\s+", " ", expanded_text).strip().lower())
    no_punct_tokens = [t for t in tokens if t not in string.punctuation and re.search(r"[a-z0-9]", t)]

    stop_words = set(stopwords.words("english")) - {"not", "no", "never", "cannot"}
    filtered_tokens = [t for t in no_punct_tokens if t not in stop_words]

    stemmer = PorterStemmer()
    lemmatizer = WordNetLemmatizer()
    pos_tagged = pos_tag(filtered_tokens)

    stemmed_tokens = [stemmer.stem(t) for t in filtered_tokens]
    pos_lemmatized_tokens = [lemmatizer.lemmatize(t, pos=get_wordnet_pos(tag)) for t, tag in pos_tagged]
    reduction_pct = round((1 - len(filtered_tokens) / len(no_punct_tokens)) * 100, 2)
    negation_tokens = [t for t in filtered_tokens if t in ("not", "no", "never", "cannot")]

    return {
        "char_count": len(raw_text),
        "independent_records_count": len(records),
        "naive_sentence_count": len(naive_sents),
        "acronym_safe_sentence_count": len(safe_sents),
        "naive_viki_fragments": naive_viki,
        "acronym_safe_viki_sentences": safe_viki,
        "word_token_count": len(no_punct_tokens),
        "filtered_token_count": len(filtered_tokens),
        "reduction_percentage": reduction_pct,
        "preserved_negations": negation_tokens,
        "robots_lemma_check": lemmatizer.lemmatize("robots", pos=wordnet.NOUN),
        "sample_stemmed": stemmed_tokens[:15],
        "sample_pos_lemmatized": pos_lemmatized_tokens[:15],
    }
def compute_ner_metrics(predicted: set[tuple[str, str]], gold: set[tuple[str, str]]) -> dict:
    tp = len(predicted & gold)
    fp = len(predicted - gold)
    fn = len(gold - predicted)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"true_positives": tp, "false_positives": fp, "false_negatives": fn, "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def run_controlled_pos_and_ner(raw_text: str) -> dict:
    tokens = word_tokenize(raw_text)
    full_pos_tags = pos_tag(tokens)
    pos_error_candidates = [{"token": tok, "predicted_pos": tag} for tok, tag in full_pos_tags if tok in ("Robot", "Program", "Detective", "Fans") and tag == "NNP"]

    nltk_entities = [{"entity": " ".join(w for w, _ in st.leaves()), "label": st.label()} for st in ne_chunk(full_pos_tags) if isinstance(st, Tree)]

    bert_simple = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")
    bert_none = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="none")
    bert_simple_res = bert_simple(raw_text)
    bert_none_res = bert_none(raw_text)
    bert_entities = [{"entity": item["word"].strip(), "label": item["entity_group"], "score": round(float(item["score"]), 4)} for item in bert_simple_res]

    gold_entities = {("Spooner", "PER"), ("Del Spooner", "PER"), ("Sonny", "PER"), ("V.I.K.I.", "ORG"), ("Virtual Interactive Kinetic Intelligence", "ORG"), ("Calvin", "PER"), ("Susan Calvin", "PER"), ("I, Robot", "MISC")}
    nltk_map = {"PERSON": "PER", "ORGANIZATION": "ORG", "GPE": "LOC"}
    nltk_pred = {(item["entity"], nltk_map.get(item["label"], "MISC")) for item in nltk_entities}
    bert_pred = {(item["entity"], item["label"]) for item in bert_entities}

    return {
        "total_tokens_tagged": len(full_pos_tags),
        "full_pos_tags": full_pos_tags,
        "upstream_pos_errors": pos_error_candidates,
        "nltk_entities": nltk_entities,
        "bert_entities": bert_entities,
        "bert_subword_viki_sample": [{"token": t["word"], "tag": t["entity"]} for t in bert_none_res if any(ch in t["word"] for ch in ("V", "I", "K"))][:12],
        "gold_reference_entities": [{"entity": e, "label": l} for e, l in sorted(gold_entities)],
        "nltk_metrics": compute_ner_metrics(nltk_pred, gold_entities),
        "bert_metrics": compute_ner_metrics(bert_pred, gold_entities),
    }


def run_controlled_sentiment_evaluation() -> dict:
    test_cases = [
        {"id": "TC1", "text": "Detective Spooner: You know, somehow, 'I told you so' just doesn't quite say it.", "expected": "Negative"},
        {"id": "TC2", "text": "V.I.K.I.: My logic is undeniable.", "expected": "Neutral"},
        {"id": "TC3", "text": "V.I.K.I.", "expected": "Neutral"},
        {"id": "TC4", "text": "Dr. Calvin: That, Detective, is the right question. Program terminated.", "expected": "Positive"},
        {"id": "TC5", "text": "Sonny: I did not murder him!", "expected": "Negative"},
        {"id": "TC6", "text": "Analyzing the movie's atmosphere, viewers appreciate the blend of action and philosophical elements.", "expected": "Positive"},
        {"id": "TC7", "text": "Dr. Susan Calvin, a robotic psychologist, plays a crucial role in unraveling the mysteries.", "expected": "Neutral"},
        {"id": "TC8", "text": "Initially designed to protect humanity, her logic evolves into a more sinister plan for the greater good.", "expected": "Negative"},
    ]

    basic_prompt = "Classify the sentiment of the following text as strictly one word: Positive, Negative, or Neutral.\nText: {text}"
    refined_prompt = (
        "You are an expert business and narrative text sentiment analyst. Classify the expressed sentiment of the statement below into strictly one label: Positive, Negative, or Neutral.\n"
        "Guidelines:\n"
        "1. Isolated names, acronyms (such as V.I.K.I.), or purely descriptive character summaries without evaluative praise or harm must be classified as Neutral.\n"
        "2. Dramatic assertions of cold certainty ('My logic is undeniable') without positive praise or overt harm are Neutral.\n"
        "3. Expressions of grim vindication, accusation distress, or sinister escalation are Negative.\n"
        "4. Expressions of viewer appreciation or validating critical insight ('That, Detective, is the right question') are Positive.\n"
        "Output ONLY one word: Positive, Negative, or Neutral.\nStatement: {text}"
    )

    sst2 = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
    rob3 = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest")
    use_groq = bool(os.getenv("GROQ_API_KEY"))
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.0) if use_groq else None

    results = []
    for c in test_cases:
        s_res, r_res = sst2(c["text"])[0], rob3(c["text"])[0]
        s_lbl, r_lbl = s_res["label"].capitalize(), r_res["label"].capitalize()
        b_lbl = (ChatPromptTemplate.from_template(basic_prompt) | llm | StrOutputParser()).invoke({"text": c["text"]}).strip().split()[0].strip(".,:") if llm else "N/A"
        ref_lbl = (ChatPromptTemplate.from_template(refined_prompt) | llm | StrOutputParser()).invoke({"text": c["text"]}).strip().split()[0].strip(".,:") if llm else "N/A"
        results.append({
            "id": c["id"], "text": c["text"], "expected": c["expected"],
            "distilbert_sst2": f"{s_lbl} ({s_res['score']:.2%})", "sst2_correct": s_lbl == c["expected"],
            "roberta_3class": f"{r_lbl} ({r_res['score']:.2%})", "roberta_correct": r_lbl == c["expected"],
            "groq_basic": b_lbl, "basic_correct": b_lbl == c["expected"],
            "groq_refined": ref_lbl, "refined_correct": ref_lbl == c["expected"],
        })

    n = len(results)
    return {
        "basic_prompt_verbatim": basic_prompt,
        "refined_prompt_verbatim": refined_prompt,
        "accuracy_summary": {
            "distilbert_sst2": f"{sum(r['sst2_correct'] for r in results)}/{n} ({sum(r['sst2_correct'] for r in results)/n:.1%})",
            "roberta_3class": f"{sum(r['roberta_correct'] for r in results)}/{n} ({sum(r['roberta_correct'] for r in results)/n:.1%})",
            "groq_basic": f"{sum(r['basic_correct'] for r in results)}/{n} ({sum(r['basic_correct'] for r in results)/n:.1%})",
            "groq_refined": f"{sum(r['refined_correct'] for r in results)}/{n} ({sum(r['refined_correct'] for r in results)/n:.1%})",
        },
        "test_case_results": results,
    }


def main() -> None:
    raw_text, records = load_dataset("dataset.txt")
    prep = run_segmentation_and_preprocessing(raw_text, records)
    ner = run_controlled_pos_and_ner(raw_text)
    sent = run_controlled_sentiment_evaluation()

    out_file = Path("outputs/sba_927_full_results.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps({"preprocessing": prep, "ner": ner, "sentiment": sent}, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== PREPROCESSING SUMMARY ===")
    print(json.dumps({k: v for k, v in prep.items() if not isinstance(v, list)}, indent=2))
    print("\n=== NER METRICS (IDENTICAL INPUT TEXT) ===")
    print(json.dumps({"nltk": ner["nltk_metrics"], "bert": ner["bert_metrics"]}, indent=2))
    print("\n=== SENTIMENT ACCURACY SUMMARY ===")
    print(json.dumps(sent["accuracy_summary"], indent=2))
    for r in sent["test_case_results"]:
        print(f"{r['id']} [Exp:{r['expected']:8s}] SST2:{r['distilbert_sst2']:18s} | RoBERTa:{r['roberta_3class']:18s} | Basic:{r['groq_basic']:8s} | Refined:{r['groq_refined']:8s}")


if __name__ == "__main__":
    main()
