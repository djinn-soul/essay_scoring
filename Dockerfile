FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

# TORCH_VARIANT: "cpu" (default) or "cuda"
ARG TORCH_VARIANT=cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    TOKENIZERS_PARALLELISM=false \
    NLTK_DATA=/usr/local/share/nltk_data \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock ./

# Install everything except torch/torchvision (their CDN is unreachable inside Docker)
RUN uv sync --frozen --no-cache --extra ${TORCH_VARIANT} \
    --group dev \
    --no-install-package torch \
    --no-install-package torchvision

# unidecode is required by amrlib but not declared in its dependencies; install separately
# (kept out of uv.lock to avoid busting the uv sync cache layer)
# Wheel pre-downloaded on host because files.pythonhosted.org (Fastly) is unreachable from Docker
COPY wheels/Unidecode-1.4.0-py3-none-any.whl /tmp/Unidecode-1.4.0-py3-none-any.whl
RUN uv pip install --python /app/.venv/bin/python /tmp/Unidecode-1.4.0-py3-none-any.whl && rm /tmp/Unidecode-1.4.0-py3-none-any.whl

# Download torch/torchvision wheels directly from download.pytorch.org (avoids blocked R2 CDN)
# Wheel versions must match uv.lock: torch==2.11.0, torchvision==0.26.0
# Local filenames use '+' (uv requirement); URL uses '%2B' (percent-encoded for HTTP)
RUN --mount=type=cache,target=/tmp/torch-wheels \
    if [ "${TORCH_VARIANT}" = "cuda" ]; then \
        BASE="https://download.pytorch.org/whl/cu124"; \
        TORCH_URL="torch-2.11.0%2Bcu124-cp312-cp312-linux_x86_64.whl"; \
        TV_URL="torchvision-0.26.0%2Bcu124-cp312-cp312-linux_x86_64.whl"; \
        TORCH_FILE="torch-2.11.0+cu124-cp312-cp312-linux_x86_64.whl"; \
        TV_FILE="torchvision-0.26.0+cu124-cp312-cp312-linux_x86_64.whl"; \
    else \
        BASE="https://download.pytorch.org/whl/cpu"; \
        TORCH_URL="torch-2.11.0%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl"; \
        TV_URL="torchvision-0.26.0%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl"; \
        TORCH_FILE="torch-2.11.0+cpu-cp312-cp312-manylinux_2_28_x86_64.whl"; \
        TV_FILE="torchvision-0.26.0+cpu-cp312-cp312-manylinux_2_28_x86_64.whl"; \
    fi && \
    if [ ! -f "/tmp/torch-wheels/${TORCH_FILE}" ]; then \
        curl -fSL --retry 5 --retry-delay 3 --continue-at - \
            "${BASE}/${TORCH_URL}" -o "/tmp/torch-wheels/${TORCH_FILE}"; \
    fi && \
    if [ ! -f "/tmp/torch-wheels/${TV_FILE}" ]; then \
        curl -fSL --retry 5 --retry-delay 3 --continue-at - \
            "${BASE}/${TV_URL}" -o "/tmp/torch-wheels/${TV_FILE}"; \
    fi && \
    uv pip install --python /app/.venv/bin/python \
        "/tmp/torch-wheels/${TORCH_FILE}" "/tmp/torch-wheels/${TV_FILE}"

# Download NLTK corpora into a shared path available to the runtime user.
RUN python -c "\
import nltk; \
[nltk.download(r, quiet=True, download_dir='${NLTK_DATA}') for r in [ \
    'punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4', \
    'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng' \
]]"

# Download spaCy model (matches envs/dev.yaml)
RUN python -m spacy download en_core_web_md

# Pre-cache SentenceTransformer model (matches envs/dev.yaml)
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Pre-download AMR parsing model into a fixed path
ENV AMR_MODEL_DIR=/app/models/amr
RUN mkdir -p ${AMR_MODEL_DIR} && \
    python -c "import amrlib; amrlib.download( \
        'model_parse_xfm_bart_base-v0_1_0', \
        'https://github.com/bjascob/amrlib-models/releases/download/parse_xfm_bart_base-v0_1_0/model_parse_xfm_bart_base-v0_1_0.tar.gz', \
        mdata_dir='${AMR_MODEL_DIR}', set_links=False)"

RUN adduser --disabled-password --gecos "" appuser && chown -R appuser /app

COPY . .

ENV APP_ENV=dev \
    AMR__MODEL_PATH=/app/models/amr/model_parse_xfm_bart_base-v0_1_0

USER appuser

CMD ["/app/.venv/bin/python", "main.py"]
