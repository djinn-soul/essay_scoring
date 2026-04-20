# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

**Install dependencies (requires `uv`):**
```bash
uv pip install .
```

**Run the main example:**
```bash
python main.py
```

**Run a single module (each has a `__main__` block for standalone testing):**
```bash
python key_word_match.py
python semantic_match.py
python text_features.py
python keyword_matcher.py
python pos_score.py
python readability.py
python coreference.py
python amr_similarity.py   # requires AMR model path set in amr_similarity.py
python config.py           # tests configuration loading
```

**Lint and format:**
```bash
ruff check --fix .
ruff format .
```

**Pre-commit hooks (runs ruff, typos, semgrep, and file fixers):**
```bash
pre-commit run --all-files
```

## One-time Setup

1. Download NLTK data:
   ```python
   import nltk
   nltk.download(['punkt', 'stopwords', 'wordnet', 'omw-1.4', 'averaged_perceptron_tagger'])
   ```

2. Download spaCy model (dev env uses `en_core_web_md`):
   ```bash
   python -m spacy download en_core_web_md
   ```

3. For AMR features: download models via `python -m amrlib.models.download_models`, then **manually update the hardcoded `model_dir` path** in `amr_similarity.py`.

## Architecture

**Entry point → orchestrator → modules:**

`main.py` → `score.py:score_essay()` → all scoring modules → `EssayScores` (Pydantic model in `app_types.py`)

**Configuration flow:**
`APP_ENV` env var → selects `envs/{env}.yaml` + `{env}.env` → merged into `Settings` (Pydantic) via `config.py:get_settings()` (LRU-cached) → global `settings` object in `settings.py` → used by all modules at import time.

Key env var prefixes for nested overrides: `SEMANTIC__MODEL_NAME`, `SPACY_CONFIG__MODEL_NAME`, etc. (`__` is the nested delimiter).

**Global singletons initialized at import in `settings.py`:**
- `semantic_model` — SentenceTransformer instance
- `settings` — the `Settings` object
- `similarity_config` — `SimilarityCalculatorConfig`

`config.py` also loads `spacy_model` at module import; spaCy-dependent modules (`coreference.py`, `pos_score.py`) rely on this.

**Module responsibilities:**

| Module | Class/Function | Role |
|---|---|---|
| `score.py` | `score_essay` | Orchestrates all scoring |
| `key_word_match.py` | `SimilarityCalculator` | Classical metrics (Levenshtein, Jaccard, BLEU, BM25, TF-IDF, etc.) |
| `semantic_match.py` | `SemanticCosineSimilarity` | Sentence Transformer similarity with chunking |
| `amr_similarity.py` | `AMRSimilarityCalculator` | AMR graph-based similarity (Smatch, concept overlap) |
| `keyword_matcher.py` | `KeywordMatcher` | Keyword extraction, coverage, vocab cosine |
| `pos_score.py` | `score_pos` | POS pattern (NVN triplet/duplet) similarity |
| `text_features.py` | `run_single_pair_text_analysis` | Plagiarism (Smith-Waterman), co-occurrence graphs, clustering |
| `coreference.py` | `rule_based_coref_resolution_v4` | Rule-based pronoun/proper noun coreference |
| `readability.py` | — | Flesch, SMOG, Gunning Fog, Dale-Chall, etc. |
| `preprocess.py` | — | Shared text normalization/tokenization utilities |
| `app_types.py` | — | All Pydantic models for inputs, outputs, and configs |

**AMR is optional** — `amr_similarity.py` sets `STOG_MODEL = None` if the model path is wrong; `score.py` does not call AMR by default.

**spaCy graph features in `text_features.py`** are commented out in the main pipeline; they exist but are not wired up.

## Configuration Details

- `APP_ENV` defaults to `"dev"`; valid values: `dev`, `prod`
- YAML takes precedence over Pydantic defaults; process env vars override `.env` file values
- `envs/dev.yaml` sets semantic model to `all-MiniLM-L6-v2` and spaCy to `en_core_web_md`
- `ruff.toml` is the canonical lint config (overrides `pyproject.toml` ruff section); line length 120, targets Python 3.12
