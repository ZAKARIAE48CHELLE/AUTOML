# One image for the whole lab, with one Python environment per library in /opt/envs.
# The project code is mounted at runtime (see docker-compose.yml), so you can edit
# an adapter without rebuilding the image.
#
# Downloads are kept in a build cache, so a build that fails on a slow connection
# doesn't start again from zero.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim@sha256:e5b65587bce7de595f299855d7385fe7fca39b8a74baa261ba1b7147afa78e58

# libgomp1: CPU multithreading for LightGBM, XGBoost and scikit-learn.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV UV_LINK_MODE=copy \
    UV_HTTP_TIMEOUT=600 \
    UV_CONCURRENT_DOWNLOADS=3 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CUDA_VISIBLE_DEVICES=""

# Each environment is its own layer: changing one library does not rebuild the ones above it.
COPY docker/envs/server.txt /tmp/envs/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /opt/envs/server \
    && uv pip install --python /opt/envs/server/bin/python -r /tmp/envs/server.txt

COPY docker/envs/flaml.txt docker/envs/overrides.txt /tmp/envs/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /opt/envs/flaml \
    && uv pip install --python /opt/envs/flaml/bin/python -r /tmp/envs/flaml.txt --override /tmp/envs/overrides.txt

# Other Python versions are installed here, where the non-root user can read them.
ENV UV_PYTHON_INSTALL_DIR=/opt/python

COPY docker/envs/agentic.txt /tmp/envs/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /opt/envs/agentic \
    && uv pip install --python /opt/envs/agentic/bin/python -r /tmp/envs/agentic.txt

COPY docker/envs/tpot.txt /tmp/envs/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /opt/envs/tpot \
    && uv pip install --python /opt/envs/tpot/bin/python -r /tmp/envs/tpot.txt --override /tmp/envs/overrides.txt

COPY docker/envs/autogluon.txt /tmp/envs/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /opt/envs/autogluon \
    && uv pip install --python /opt/envs/autogluon/bin/python -r /tmp/envs/autogluon.txt --override /tmp/envs/overrides.txt

# PyCaret 3.3.2 doesn't run on Python 3.12 or newer.
COPY docker/envs/pycaret.txt /tmp/envs/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv --python 3.11 /opt/envs/pycaret \
    && uv pip install --python /opt/envs/pycaret/bin/python -r /tmp/envs/pycaret.txt --override /tmp/envs/overrides.txt

# H2O needs Java. --no-deps: its dependencies are already listed in h2o.in.
RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless \
    && rm -rf /var/lib/apt/lists/*
COPY docker/envs/h2o.txt /tmp/envs/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv --python 3.12 /opt/envs/h2o \
    && uv pip install --python /opt/envs/h2o/bin/python -r /tmp/envs/h2o.txt \
    && uv pip install --python /opt/envs/h2o/bin/python --no-deps h2o==3.46.0.9

# CPU-only PyTorch.
COPY docker/envs/tabpfn.txt /tmp/envs/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv --python 3.12 /opt/envs/tabpfn \
    && uv pip install --python /opt/envs/tabpfn/bin/python --torch-backend cpu -r /tmp/envs/tabpfn.txt

# Small packages that TPOT (through stopit) and PyCaret need but don't list. They're in their own
# layer so the larger environments above don't need rebuilding.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python /opt/envs/tpot/bin/python setuptools==80.10.2 \
    && uv pip install --python /opt/envs/pycaret/bin/python six==1.17.0

# Auto-sklearn (2022) needs Python 3.9, and some of its packages are compiled. The compilers are
# removed in the same step to keep the image smaller.
COPY docker/envs/autosklearn.txt /tmp/envs/
RUN --mount=type=cache,target=/root/.cache/uv \
    apt-get update \
    && apt-get install -y --no-install-recommends build-essential swig \
    && uv venv --python 3.9 /opt/envs/autosklearn \
    && uv pip install --python /opt/envs/autosklearn/bin/python \
        setuptools==59.8.0 wheel==0.48.0 cython==0.29.37 numpy==1.23.5 \
    && uv pip install --python /opt/envs/autosklearn/bin/python --no-build-isolation \
        -r /tmp/envs/autosklearn.txt \
    && apt-get purge -y --auto-remove build-essential swig \
    && rm -rf /var/lib/apt/lists/* \
    && /opt/envs/autosklearn/bin/python -c "import autosklearn.classification, autosklearn.regression"

RUN useradd --create-home --uid 1000 lab
USER lab
WORKDIR /app
EXPOSE 8600
CMD ["/opt/envs/server/bin/python", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8600"]
