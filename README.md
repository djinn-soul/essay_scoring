# Text Analysis and Similarity Toolkit

## Overview
A Python library providing a comprehensive suite of tools for various text similarity and analysis tasks. It is designed to support applications such as automated essay grading, plagiarism detection, semantic comparison, and general text feature extraction. The toolkit integrates classical lexical and syntactic methods with modern semantic approaches using AMR and Sentence Transformers.

The project now also exposes a real HTTP service through `essay_scoring/api/` with:
- `GET /health`
- `POST /score`

## Key Features
*   **Classical Text Similarity Metrics (`essay_scoring/classic_similarity/`):**
    *   Calculates a wide array of traditional similarity and distance metrics, including:
        *   Sequence-based: Levenshtein Distance, Jaro-Winkler, Longest Common Subsequence (LCS).
        *   Token-based: Jaccard Index, Cosine Similarity (on character n-grams).
        *   Fuzzy Matching: RapidFuzz (Ratio, Partial Ratio, Token Set/Sort Ratio) and optionally FuzzyWuzzy.
    *   NLP-inspired: BLEU score and BM25 score.
    *   TF-IDF based: Cosine Similarity, Euclidean/Manhattan/Minkowski/Jaccard/Hamming distances on TF-IDF vectors.
    *   Supports parallel processing for multiple text pair comparisons.
*   **AMR Similarity (`essay_scoring/amr/`):**
    *   Calculates text similarity based on Abstract Meaning Representation (AMR) graphs.
    *   Metrics: Smatch (F-score, Precision, Recall), Concept Overlap, Named Entity Overlap, Negation Overlap, Root Concept Similarity.
    *   Requires `amrlib` and pre-trained AMR parsing models.
*   **Semantic Cosine Similarity (`essay_scoring/semantic/`):**
    *   Computes semantic similarity using Sentence Transformer models.
    *   Handles long texts via automated chunking and embedding aggregation.
    *   Metrics: Cosine Similarity, Euclidean Distance, Manhattan Distance.
*   **Advanced Text Feature Extraction & Analysis (`essay_scoring/text_analysis/`):**
    *   Word co-occurrence graph construction (from document-term matrix) and graph-based similarity (subgraph density).
    *   Plagiarism detection using a k-gram indexed, windowed Smith-Waterman algorithm.
    *   Clustering-based lexical features: TF-IDF vectorization, hierarchical clustering, cophenetic distance, and silhouette scores for analyzing collections of texts.
*   **Keyword Matching (`essay_scoring/features/keyword_matcher.py`):**
    *   Extracts keywords from a source text (optionally using POS tagging and lemmatization).
    *   Calculates Keyword Coverage: Proportion of source keywords found in a target text.
    *   Calculates Vocabulary Cosine Similarity: Based on shared non-stopword vocabularies.
*   **Coreference Resolution (`coreference.py`):**
    *   Rule-based system using spaCy to identify and link coreferent mentions (pronouns, proper nouns).
    *   Includes rules for pleonastic 'it', reflexive/relative/possessive/personal pronouns, and proper noun matching.
*   **POS-based Similarity (`essay_scoring/features/pos_score.py`):**
    *   Extracts and compares specific Part-of-Speech (POS) patterns (triplets and duplets like Noun-Verb-Noun) between texts.
    *   Uses spaCy for POS tagging and word vector similarity for comparing pattern components.
*   **Readability Metrics (`readability.py`):**
    *   Calculates various readability scores (e.g., Flesch Reading Ease, Flesch-Kincaid Grade, SMOG Index, Gunning Fog, Dale-Chall, etc.) using `textstat`.
    *   Provides functionality to normalize metrics and calculate distances (Euclidean, Manhattan) between readability feature vectors of different texts.
*   **(Optional/Disabled by default) spaCy-based Semantic Graphs:**
    *   Functionality exists in `essay_scoring/text_analysis/` for creating semantic graphs from spaCy dependency parses and calculating similarity between them (currently commented out in main analysis pipelines).
*   **Configurable:** Uses Pydantic models for structured input/output. Key parameters for various components (TF-IDF, semantic models, plagiarism detection) can be configured via YAML files and environment variables, managed by `essay_scoring/config/` and `essay_scoring/bootstrap/runtime.py`.

## Code Flow
*   **Service Entry Point:** `essay_scoring/api/app.py` exposes the FastAPI application used by the Docker image.
*   **Sample Entry Point:** `main.py` still demonstrates a basic usage pattern, calling `score_essay` from `score.py`.
*   **Orchestration:** The `score.py` module is the primary orchestrator, integrating various calculators and feature extractors to produce a comprehensive set of scores for an essay compared against a reference text.
*   **Core Modules:**
    *   `essay_scoring/classic_similarity/`: Provides the `SimilarityCalculator` and its TF-IDF/BLEU/BM25 support layer for classical text similarity metrics.
    *   `essay_scoring/amr/`: Handles AMR-based similarity calculations.
    *   `essay_scoring/semantic/`: Manages Sentence Transformer-based semantic similarity, including text chunking and the standalone example runner.
    *   `essay_scoring/text_analysis/`: Contains tools for plagiarism detection (Smith-Waterman), word co-occurrence graph analysis, and clustering-based lexical feature extraction.
    *   `essay_scoring/features/keyword_matcher.py`: Implements keyword extraction, coverage scoring, and vocabulary cosine similarity.
    *   `coreference.py`: Provides rule-based coreference resolution.
    *   `essay_scoring/features/pos_score.py`: Calculates similarity based on POS patterns.
    *   `legacy/readability.py`: Calculates readability metrics and distances.
    *   `essay_scoring/nlp/preprocess.py`: Contains various text preprocessing utilities used by different modules.
    *   `essay_scoring/config/` and `essay_scoring/bootstrap/runtime.py`: Manage application configuration, model paths, and global initialization of models like SentenceTransformers and spaCy.
    *   `essay_scoring/models/`: Defines Pydantic models for data structures (inputs, outputs, configurations) used throughout the project, ensuring data consistency.
*   **Logging:** Logging is set up in `essay_scoring/bootstrap/`, with helpers in `essay_scoring/bootstrap/logging_utils.py`.

## Installation and Setup

It's highly recommended to use a virtual environment (like Python's built-in `venv` or `conda`) to manage project dependencies.

### 1. Create and Activate a Virtual Environment

**Using `venv`:**
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
```

**Using `conda`:**
```bash
conda create -n essayenv python=3.12  # Ensure Python 3.12+ as per pyproject.toml
conda activate essayenv
```

### 2. Install Dependencies

This project's dependencies are defined in `pyproject.toml`.

**Using `pip` (with `uv` for PyTorch CPU version):**

If you have `uv` (a fast Python package installer and resolver) installed, it can respect the PyTorch CPU source specified in `pyproject.toml`:
```bash
pip install uv
uv pip install .
```

If you are using `pip` directly without `uv`, you might need to install PyTorch separately or ensure your `pip` version correctly handles the source directives if possible. For a direct `pip` install from the project root (where `pyproject.toml` is located):
```bash
pip install .
```
This will install all dependencies listed in `pyproject.toml`. Key libraries include:
`amrlib`, `penman`, `torch` (CPU version specified), `sentence-transformers`, `scikit-learn`, `networkx`, `numpy`, `pydantic`, `scipy`, `nltk`, `spacy`, `rapidfuzz`, `fuzzywuzzy`, `rank_bm25`, `gender-guesser`, `textstat`.

Refer to `pyproject.toml` for the complete and versioned list of dependencies.

### 3. Download NLTK Resources

Certain features require NLTK data. Download them by running the following in your Python environment:
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('averaged_perceptron_tagger')
```
(The `quiet=True` flag is used in the code for non-interactive downloads; running these commands directly is also fine.)

### 4. Download AMR Models (`amrlib`)

The AMR similarity features require pre-trained parsing models from `amrlib`.
```bash
python -m amrlib.models.download_models
```
After downloading, you need to configure the model path.
*   **Current Implementation:** The main runtime loads the model from `settings.amr.model_path` through `essay_scoring/bootstrap/runtime.py`. The compatibility wrapper at `legacy/amr_similarity.py` delegates to the packaged AMR module.
*   **Recommendation:** For robust applications, this path should be made configurable (e.g., via an environment variable loaded through `essay_scoring/config/` or a path in your `dev.yaml`).

### 5. SpaCy Model

Features like coreference resolution and POS scoring rely on spaCy. The configured `en_core_web_md` model is installed through `pyproject.toml`, so a normal `uv sync --extra cpu --group dev` keeps local and container environments aligned.

**Note on spaCy features in `essay_scoring/text_analysis/`:** Some advanced spaCy-based features (like semantic graph similarity using dependency parses) are defined in `essay_scoring/text_analysis/` but are currently commented out in the main analysis pipelines. To use them, you would need to uncomment the relevant sections in that package.

### 6. Environment Configuration
This project uses YAML files (in the `envs/` directory, e.g., `dev.yaml`) and `.env` files (e.g., `dev.env`) for managing environment-specific settings. The active environment is typically determined by the `APP_ENV` environment variable.
*   Copy or rename `envs/dev.yaml.example` to `envs/dev.yaml` and `dev.env.example` to `dev.env` if they exist and modify them as needed.
*   Ensure model paths and other configurations in these files are correct for your setup.

## How to Run

### Running the API Service
The Docker image now starts the FastAPI service by default on port `8000`.

Example:
```bash
docker build -t essay-scoring:test .
docker run --rm -p 8000:8000 essay-scoring:test
```

Then call the API:
```bash
curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/score \
  -H "Content-Type: application/json" \
  -d "{\"essay\":\"Student answer\",\"reference\":\"Reference answer\"}"
```

### Running the Main Example
The `main.py` script still provides a simple example of how to use the `score_essay` function (defined in `score.py`). You can run it directly:
```bash
python main.py
```
This will process a sample essay against a reference text and output the scores based on the configurations loaded through `essay_scoring/config/` and `essay_scoring/bootstrap/runtime.py`.

### Exploring Individual Modules
Many modules contain their own executable blocks (`if __name__ == "__main__":`) that demonstrate their specific functionalities in more detail. These are excellent for understanding the capabilities of each component:

*   `python -m legacy.amr_similarity`: Shows AMR similarity calculations for example texts. (Requires AMR model path to be correctly set in the script itself).
*   `python -m legacy.semantic_match`: Demonstrates semantic similarity using Sentence Transformers with various options, configurable via environment variables for the example.
*   `python -m legacy.text_features`: Provides examples of graph-based analysis, plagiarism detection, and lexical feature extraction via the packaged `essay_scoring.text_analysis` wrapper.
*   `python -m legacy.key_word_match`: Shows examples of classical text similarity metrics using the `SimilarityCalculator`.
*   `python -m legacy.coreference`: Demonstrates the rule-based coreference resolution system (uses a spaCy model loaded within the script).
*   `python -m legacy.readability`: Shows examples of calculating readability metrics for texts.

### Using as a Library
To integrate this toolkit into your own project, you can import the necessary classes and functions from the various modules. For example, to use the AMR similarity calculator:

```python
from essay_scoring.amr import AMRSimilarityCalculator
from essay_scoring.bootstrap.runtime import amr_calculator

if amr_calculator is not None:
    calculator = amr_calculator
    scores = calculator.calculate_amr_features("text one", "text two")
    print(scores)
else:
    print("AMR calculator not loaded. Cannot run AMR similarity example.")
```
Always check how models and configurations are loaded in each module if you intend to use them independently. The packaged config/bootstrap modules centralize model loading and configuration.

## Configuration

Effective configuration is crucial for optimal performance and accuracy.

### 1. Primary Configuration Method (`essay_scoring/config/` & `essay_scoring/bootstrap/runtime.py`)

*   **Centralized Settings:** The project uses `essay_scoring/config/` to define Pydantic models for settings and `get_settings()` to load them. `essay_scoring/bootstrap/runtime.py` imports those settings to initialize global runtime objects.
*   **Sources & Precedence:**
    1.  **YAML Files:** Configuration is primarily loaded from YAML files in the `envs/` directory (e.g., `envs/dev.yaml`). Values here generally take precedence.
    2.  **`.env` Files:** Environment-specific `.env` files (e.g., `dev.env`) are loaded into process environment variables. Variables already in the environment usually take precedence over `.env` file values (unless `override=True` is used in `load_dotenv`).
    3.  **Environment Variables:** Actual process environment variables.
    4.  **Model Defaults:** Default values defined in the Pydantic models in `essay_scoring/config/schema.py`.
*   **Environment Selection:** The `APP_ENV` environment variable (defaulting to "dev") determines which configuration files are loaded (e.g., `dev.env`, `envs/dev.yaml`).
*   **Key Configurable Parameters (via YAML/Env in `essay_scoring/config/`):**
    *   Application settings: `app.name`, `app.version`, `app.debug`, `app.log_level`.
    *   Semantic model settings: `semantic.model_name`, `semantic.chunk_size`, `semantic.overlap`, `semantic.batch_size`, `semantic.device`.
    *   SpaCy model settings: `spacy_config.model_name`, `spacy_config.batch_size`, `spacy_config.device`.

### 2. Model Path Configurations

*   **AMR Model Path (`essay_scoring/amr/`, loaded via `essay_scoring/bootstrap/runtime.py`):**
*   The path to the `amrlib` StoG parsing model is configured through `settings.amr.model_path`, typically from `envs/dev.yaml`.
*   **Action Required:** Ensure `settings.amr.model_path` points to your downloaded AMR model directory, such as `./models/amr/model_parse_xfm_bart_base-v0_1_0`.
*   The legacy wrapper `legacy/amr_similarity.py` now delegates to the packaged AMR module rather than owning model loading itself.
*   **Sentence Transformer Models (`essay_scoring/semantic/`, loaded via `essay_scoring/scoring/runtime.py`):**
    *   The primary Sentence Transformer model is configured via `settings.semantic.model_name` from `essay_scoring/config/`. This can be set in `envs/dev.yaml` or via the `SEMANTIC__MODEL_NAME` environment variable.
*   **SpaCy Models (used by `legacy/coreference.py`, `essay_scoring/features/pos_score.py`, loaded via `essay_scoring/config/`):**
    *   The spaCy model is configured via `settings.spacy_config.model_name`. This can be set in `envs/dev.yaml` or via the `SPACY_CONFIG__MODEL_NAME` environment variable.

### 3. Algorithm-Specific Parameters & Other Settings

*   **Similarity Metrics (`essay_scoring/classic_similarity/` with `legacy/key_word_match.py` as wrapper):**
    *   The `SimilarityCalculatorConfig` (defined in `essay_scoring/models/`) is used to configure the `SimilarityCalculator`. An instance of this is created in `essay_scoring/bootstrap/runtime.py` as `similarity_config`, currently using default values from `SimilarityCalculatorConfig`.
    *   To customize TF-IDF parameters (token pattern, n-gram range, min/max df) or preprocessing (lemmatization, stopwords) for the main `SimilarityCalculator` used in `score.py`, you would modify the packaged runtime/config path rather than a root shim.
*   **Plagiarism Detection (`essay_scoring/text_analysis/` with `legacy/text_features.py` as wrapper):**
*   The `SmithWatermanConfig` model (in `essay_scoring/text_analysis/models.py`) defines parameters like `k`, `window_radius`, `match_score`, etc. These are typically passed as arguments when calling `compute_plagiarism_score_fast` or `run_single_pair_text_analysis`. The `FullTextAnalysisInput` model also has fields for `plagiarism_k` and `plagiarism_window_radius`.
*   **Keyword Matching (`essay_scoring/features/keyword_matcher.py`):**
    *   The `KeywordMatcherConfig` (in `essay_scoring/models/`) allows configuration of lemmatization, POS tagging, allowed POS tags, and custom stopwords for keyword extraction. An instance is created in `score.py`.
*   **Coreference Resolution (`legacy/coreference.py`):**
    *   Parameters like `similarity_threshold`, `use_similarity_fallback`, and `search_sentences` can be adjusted when calling `rule_based_coref_resolution_v4`.
*   **POS Scoring (`essay_scoring/features/pos_score.py`):**
    *   `SIMILARITY_THRESHOLD` is a global constant in this module affecting matching logic.
*   **Semantic Match (`essay_scoring/semantic/` with `legacy/semantic_match.py` as wrapper):**
*   The standalone semantic example reads `CHUNK_SIZE`, `OVERLAP`, and `BATCH_SIZE` from environment variables. The main essay-scoring path instantiates `SemanticCosineSimilarity` from the packaged runtime using values from `settings.semantic`.

For most parameters, refer to the Pydantic models in `essay_scoring/models/` and the config schema in `essay_scoring/config/`, plus the signatures/docstrings of the specific functions or classes in their respective modules.
