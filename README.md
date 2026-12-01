# SBA 927: Business Text Analytics — Natural Language Processing Techniques

An official Per Scholas Skills-Based Assessment demonstrating a reproducible, controlled NLP evaluation pipeline applied to the *I, Robot* dataset (`dataset.txt`, 1,659 characters) inside a `uv`-managed Python package.

## Repository Structure
* `dataset.txt` — Original 12-record assessment dataset (1,659 characters).
* `src/sba_927/nlp_analytics.py` — Complete NLP preprocessing, acronym-safe sentence segmentation, POS/NER comparison, and 3-class sentiment benchmark pipeline.
* `outputs/sba_927_full_results.json` — Exported full-dataset POS tags, extracted entities, Precision/Recall/F1 metrics, verbatim prompts, and sentiment accuracy tables.
* `.env.example` — Safe environment template (`GROQ_API_KEY`).

## Key Techniques & Controlled Evaluations Implemented
1. **Acronym-Safe Sentence Segmentation & Record Preservation:** Preserves independent dataset records and protects dotted acronyms (`V.I.K.I.`) and titles (`Dr.`) before sentence boundary detection (`19` clean sentences vs. `21` fragmented sentences under naive `sent_tokenize`).
2. **Negation-Safe, POS-Aware Preprocessing:** Expands contractions (`doesn't` -> `does not`) prior to punctuation removal, retains negation tokens (`not`), and maps Penn Treebank POS tags to WordNet POS categories (`robots` -> `robot`).
3. **Controlled NER Evaluation (`NLTK ne_chunk` vs. `dslim/bert-base-NER`):** Evaluates both models on identical input text against manually annotated ground-truth entities (`F1 = 0.4348` for BERT vs. `0.2667` for NLTK) and analyzes WordPiece subword splitting.
4. **Controlled 3-Class Sentiment Benchmark:** Compares `distilbert-base-uncased-finetuned-sst-2-english` (`25.0%`), `cardiffnlp/twitter-roberta-base-sentiment-latest` (`62.5%`), Groq Basic Zero-Shot Prompt (`62.5%`), and Groq Refined Contextual Prompt (`62.5%`) against 8 pre-established reference labels.

## Setup & Execution Instructions

1. **Clone the repository and install dependencies:**
   ```bash
   git clone https://github.com
   cd Cathy_Wabenga_SBA_927
   uv sync
   ```

2. **Configure environment variables:**
   Copy `.env.example` to `.env` and insert your Groq API key:
   ```bash
   cp .env.example .env
   ```

3. **Run the complete NLP evaluation pipeline:**
   ```bash
   uv run sba-927
   ```
