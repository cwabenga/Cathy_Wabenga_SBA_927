```markdown
# SBA 927: Business Text Analytics — Natural Language Processing Techniques

An official Per Scholas capstone assessment demonstrating an end-to-end NLP text analytics pipeline applied to the *I, Robot* dataset inside a `uv`-managed Python package.

## Key Techniques Implemented

* **Text Preprocessing & Morphology (NLTK):** Whitespace noise removal, case normalization, punctuation stripping, stop-word filtering, and comparative Porter stemming vs. WordNet lemmatization.
* **POS Tagging & Named Entity Recognition (NLTK):** Grammatical part-of-speech tagging (`NNP`, `VBZ`, `VBG`, `JJ`) and statistical entity chunking (`PERSON`, `ORGANIZATION`).
* **Prompt-Based Sentiment Analysis & Bias Mitigation (LangChain + Groq):** Zero-shot vs. context-aware sentiment classification with lexical bias guardrails and auditable 1-sentence justifications.
* **Pre-Trained Transformer Inference (Hugging Face):** Local inference comparing `distilbert-base-uncased-finetuned-sst-2-english` and `dslim/bert-base-NER` against rule-based and LLM baselines.

## Setup & Execution Instructions

1. **Sync dependencies:**
	```bash
	uv sync
	```

2. **Configure environment variables:**
	Create a `.env` file in the project root with your Groq API key:
	```env
	GROQ_API_KEY=your_groq_api_key_here
	```

3. **Run the connected package entry point:**
	```bash
	uv run sba-927
	```
```
