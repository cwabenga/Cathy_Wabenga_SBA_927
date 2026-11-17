"""
=============================================================================
SBA 927: BUSINESS TEXT ANALYTICS - NATURAL LANGUAGE PROCESSING TECHNIQUES
=============================================================================
Covers all 4 grading rubric categories (20 pts each = 80 pts) on 'I, Robot':
1. Text Data Processing (Cleaning, Normalization, Stop Words, Stemming, Lemmatization)
2. Named Entity Recognition (NER) & Part-of-Speech (POS) Tagging
3. LLM Prompt-Based Sentiment Analysis, Prompt Refinement, & Bias Testing
4. Pre-Trained Language Models (Hugging Face Transformers) & Fine-Tuning Insights
=============================================================================
"""

import os
import re
import string
from pathlib import Path

from dotenv import load_dotenv
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from transformers import pipeline

load_dotenv()


def setup_nltk() -> None:
	"""Download required NLTK lexical resources quietly."""
	resources = [
		"punkt",
		"punkt_tab",
		"stopwords",
		"wordnet",
		"omw-1.4",
		"averaged_perceptron_tagger",
		"averaged_perceptron_tagger_eng",
		"maxent_ne_chunker",
		"maxent_ne_chunker_tab",
		"words",
	]
	for resource in resources:
		nltk.download(resource, quiet=True)


def load_dataset(filepath: str = "dataset.txt") -> str:
	"""Load the provided dataset from disk."""
	path = Path(filepath)
	if not path.exists():
		raise FileNotFoundError(f"Dataset file '{filepath}' not found in project root.")
	return path.read_text(encoding="utf-8")


def pillar_1_text_processing(raw_text: str) -> dict:
	"""Clean, normalize, remove stop words, stem, and lemmatize the text."""
	print("=================================================================")
	print("PILLAR 1: TEXT DATA PROCESSING (CLEANING, STEMMING, LEMMATIZATION)")
	print("=================================================================")

	no_noise = re.sub(r"\s+", " ", raw_text).strip()
	normalized = no_noise.lower()
	no_punct = normalized.translate(str.maketrans("", "", string.punctuation))
	tokens = word_tokenize(no_punct)

	stop_words = set(stopwords.words("english"))
	filtered_tokens = [word for word in tokens if word not in stop_words and len(word) > 1]

	stemmer = PorterStemmer()
	lemmatizer = WordNetLemmatizer()
	stemmed_tokens = [stemmer.stem(word) for word in filtered_tokens]
	lemmatized_tokens = [lemmatizer.lemmatize(word, pos="v") for word in filtered_tokens]

	print(f"Total Raw Characters     : {len(raw_text)}")
	print(f"Total Tokens (No Punct)  : {len(tokens)}")
	print(f"Tokens After Stop Words  : {len(filtered_tokens)}")
	print(f"\nSample Cleaned Tokens (First 12)   : {filtered_tokens[:12]}")
	print(f"Sample Stemmed Tokens (First 12)   : {stemmed_tokens[:12]}")
	print(f"Sample Lemmatized Tokens (First 12): {lemmatized_tokens[:12]}")

	sample_words = ["coexist", "investigating", "characteristics", "malfunctioning", "appreciate"]
	print("\n--- Stemming vs. Lemmatization Comparison on Dataset Terms ---")
	print(f"{'Original':<18} | {'Porter Stemmer':<18} | {'WordNet Lemmatizer':<18}")
	print("-" * 60)
	for word in sample_words:
		print(
			f"{word:<18} | {stemmer.stem(word):<18} | "
			f"{lemmatizer.lemmatize(word, pos='v'):<18}"
		)

	return {"sentences": sent_tokenize(no_noise), "filtered_tokens": filtered_tokens}


def pillar_2_ner_and_pos(raw_text: str) -> None:
	"""Perform named entity recognition and part-of-speech tagging."""
	print("\n=================================================================")
	print("PILLAR 2: NAMED ENTITY RECOGNITION (NER) & POS TAGGING")
	print("=================================================================")

	tokens = word_tokenize(raw_text)
	pos_tags = nltk.pos_tag(tokens)
	ner_tree = nltk.ne_chunk(pos_tags)

	entities = []
	for chunk in ner_tree:
		if isinstance(chunk, nltk.Tree):
			entity_name = " ".join(word for word, _ in chunk.leaves())
			entity_type = chunk.label()
			if (entity_name, entity_type) not in entities:
				entities.append((entity_name, entity_type))

	print("--- Extracted Named Entities (NER) ---")
	print(f"{'Entity Name':<25} | {'Category Label':<18}")
	print("-" * 46)
	for name, label in entities:
		print(f"{name:<25} | {label:<18}")

	sample_sentence = (
		"Dr. Susan Calvin, a robotic psychologist, plays a crucial role in unraveling the mysteries."
	)
	sample_pos = nltk.pos_tag(word_tokenize(sample_sentence))

	print("\n--- Part-of-Speech (POS) Tagging Sample Sentence ---")
	print(f"Sentence: {sample_sentence}\n")
	print(f"{'Token':<18} | {'POS Tag':<10}")
	print("-" * 31)
	for word, tag in sample_pos:
		print(f"{word:<18} | {tag:<10}")


def pillar_3_llm_sentiment_analysis(sentences: list[str]) -> None:
	"""Compare basic and refined prompt-based sentiment analysis."""
	print("\n=================================================================")
	print("PILLAR 3: LLM PROMPT-BASED SENTIMENT ANALYSIS & BIAS EVALUATION")
	print("=================================================================")

	if not os.getenv("GROQ_API_KEY"):
		print("Skipping Groq LLM step: GROQ_API_KEY not found in .env.")
		return

	if not sentences:
		print("Skipping Groq LLM step: the dataset contains no sentences.")
		return

	llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.1)
	basic_prompt = ChatPromptTemplate.from_template(
		"Classify the sentiment of this sentence as Positive, Negative, or Neutral: "
		'"{text_snippet}"'
	)
	optimized_prompt = ChatPromptTemplate.from_messages([
		(
			"system",
			"You are a business text analyst evaluating audience reception and narrative tone. "
			"Classify the text strictly as POSITIVE, NEGATIVE, or NEUTRAL. "
			"Distinguish between dramatic character dialogue and overall audience/product sentiment "
			"to avoid negative lexical bias on words like 'murder' or 'sinister'. "
			"Format: SENTIMENT: [Label] | REASON: [1 concise sentence]",
		),
		("human", 'Analyze this text:\n"{text_snippet}"'),
	])

	basic_chain = basic_prompt | llm | StrOutputParser()
	optimized_chain = optimized_prompt | llm | StrOutputParser()

	# Compare emotionally charged dialogue with a positive audience-reception sentence.
	sample_indices = (0, 6, 7, 11)
	test_snippets = [sentences[index] for index in sample_indices if index < len(sentences)]
	if not test_snippets:
		print("Skipping sentiment analysis: no sample sentences are available.")
		return

	for index, snippet in enumerate(test_snippets, 1):
		print(f"\nSample {index}         : {snippet}")
		basic_result = basic_chain.invoke({"text_snippet": snippet}).strip().replace("\n", " ")
		optimized_result = optimized_chain.invoke({"text_snippet": snippet}).strip().replace("\n", " ")
		print(f"Basic Prompt     : {basic_result}")
		print(f"Optimized Prompt : {optimized_result}")


def pillar_4_pretrained_transformers(sentences: list[str]) -> None:
	"""Run pretrained Hugging Face sentiment and NER models."""
	print("\n=================================================================")
	print("PILLAR 4: PRE-TRAINED HUGGING FACE TRANSFORMER MODELS")
	print("=================================================================")

	print("Loading pre-trained DistilBERT Sentiment model...")
	hf_sentiment = pipeline(
		"sentiment-analysis",
		model="distilbert-base-uncased-finetuned-sst-2-english",
	)

	print("Loading pre-trained BERT NER model...\n")
	hf_ner = pipeline(
		"ner",
		model="dslim/bert-base-NER",
		aggregation_strategy="simple",
	)

	sample_indices = (6, 7, 11)
	test_snippets = [sentences[index] for index in sample_indices if index < len(sentences)]

	print("--- Pre-Trained DistilBERT Sentiment Results ---")
	for snippet in test_snippets:
		prediction = hf_sentiment(snippet)[0]
		print(f"Text : {snippet}")
		print(f"Model: {prediction['label']} (Confidence: {prediction['score']:.4f})\n")

	print("--- Pre-Trained BERT-base-NER Entity Results ---")
	ner_sample = "Detective Del Spooner and Dr. Susan Calvin investigate Sonny and V.I.K.I. in I, Robot."
	ner_predictions = hf_ner(ner_sample)
	print(f"Text: {ner_sample}")
	for entity in ner_predictions:
		print(
			f"Entity: {entity['word']} | Label: {entity['entity_group']} | "
			f"Confidence: {entity['score']:.4f}"
		)

	print(
		"\nFine-tuning insight: these pretrained models provide a useful baseline. "
		"Fine-tuning on labeled, domain-specific examples can improve performance, "
		"but requires representative data, held-out evaluation, and bias monitoring."
	)


def run_sba_927() -> None:
	"""Execute the complete SBA 927 NLP pipeline."""
	setup_nltk()
	raw_text = load_dataset("dataset.txt")
	processed_data = pillar_1_text_processing(raw_text)
	pillar_2_ner_and_pos(raw_text)
	pillar_3_llm_sentiment_analysis(processed_data["sentences"])
	pillar_4_pretrained_transformers(processed_data["sentences"])


if __name__ == "__main__":
	run_sba_927()
