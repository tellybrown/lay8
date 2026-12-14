ARG GPU_BASE=pytorch/pytorch:2.10.0-cuda13.0-cudnn9-runtime

FROM python:3.12-bookworm AS native
WORKDIR /build
COPY eight.cpp inference/rank8.cpp ./
RUN g++ -std=c++17 -O3 -shared -fPIC eight.cpp -o libeight.so && \
    g++ -std=c++17 -O3 -shared -fPIC rank8.cpp -o librank8.so

FROM python:3.12-slim-bookworm AS codec
WORKDIR /app
COPY eight.py job.py test_codec.py ./
COPY --from=native /build/libeight.so ./
RUN python test_codec.py
ENTRYPOINT ["python", "-u", "/app/job.py"]

FROM ${GPU_BASE} AS inference
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc libc6-dev python3-venv && \
    rm -rf /var/lib/apt/lists/* && \
    python -m venv --system-site-packages /opt/lay8
ENV PATH="/opt/lay8/bin:${PATH}"
RUN python -m pip install --no-cache-dir 'numpy==1.26.4' 'transformers==5.27.1' 'accelerate==1.16.0'
WORKDIR /runtime
COPY eight.py inference/*.py benchmarks/*.py ./
COPY --from=native /build/libeight.so /build/librank8.so ./
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ENTRYPOINT ["python", "-u", "/runtime/infer_lay8.py"]
