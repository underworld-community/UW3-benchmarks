FROM ghcr.io/underworldcode/underworld3:v3.2.0

COPY --chown=1000:1000 . /home/jovyan/benchmarks
WORKDIR /home/jovyan/benchmarks
