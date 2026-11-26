ARG CUDA_BASE=nvidia/cuda:12.1.1-base-ubuntu22.04@sha256:457a4076c56025f51217bff647ca631c7880ad3dbf546b03728ba98297ebbc22
FROM ${CUDA_BASE}
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends python3.10 python3-pip python3.10-venv git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN python3.10 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH TORCH_HOME=/cache/torch PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 UNISTAB_ATTENTION_BACKEND=auto
WORKDIR /opt/unistab
COPY pyproject.toml setup.py README.md requirements.lock ./
COPY unistab ./unistab
COPY model ./model
COPY src ./src
COPY datasets ./datasets
COPY utils ./utils
COPY config ./config
COPY scripts ./scripts
COPY patches ./patches
# Optional wheel mirror for cluster/local builds; normal builds use package indexes.
ARG PIP_FIND_LINKS
ARG PIP_NO_INDEX
RUN bash scripts/install.sh
RUN useradd --uid 10001 --create-home unistab && mkdir /cache /work && chown unistab:unistab /cache /work
USER unistab
WORKDIR /work
ENTRYPOINT ["unistab"]
CMD ["--help"]
