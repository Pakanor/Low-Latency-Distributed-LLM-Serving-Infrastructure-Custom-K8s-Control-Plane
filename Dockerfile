FROM python:3.13-slim AS builder

RUN apt-get update && \
    apt-get install -y --no-install-recommends g++ && \
    rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# CPU-only torch; the GPU packages in requirements.txt belong to its CUDA build.
COPY requirements.txt /tmp/
RUN pip install "$(grep '^torch==' /tmp/requirements.txt)" --index-url https://download.pytorch.org/whl/cpu && \
    grep -vE '^(torch==|nvidia-|cuda-|triton==|pytest==|hypothesis==)' /tmp/requirements.txt > /tmp/runtime.txt && \
    pip install -r /tmp/runtime.txt

WORKDIR /app
COPY setup.py ./
COPY csrc ./csrc
RUN python setup.py build_ext --inplace

FROM python:3.13-slim

# uid 1000 also matches the usual owner of a host Hugging Face cache.
RUN useradd --uid 1000 --create-home app && \
    install -d -o app -g app /hf-cache

COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY --from=builder /app/*.so ./
COPY run_server.py ./
COPY app ./app
RUN /opt/venv/bin/python -m compileall -q app

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/hf-cache

# Numeric, so Kubernetes can verify runAsNonRoot.
USER 1000:1000
EXPOSE 8000

CMD ["python", "run_server.py"]
