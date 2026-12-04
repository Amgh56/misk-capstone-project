# Eha'a demo: OpenFace + COVAREP (Octave) + FastAPI, all from conda-forge.
# The first build takes ~30 min (it compiles OpenFace). Listens on $PORT (default 7860).
FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates wget \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as uid 1000, so everything lives in that user's home.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/miniforge3/bin:$PATH
WORKDIR /home/user/app

RUN wget -qO /tmp/miniforge.sh \
      https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh \
    && bash /tmp/miniforge.sh -b -p $HOME/miniforge3 && rm /tmp/miniforge.sh

# Tools first (slow, cached), app code after.
COPY --chown=user environment.yml ./
COPY --chown=user scripts/setup_tools.sh scripts/
RUN ./scripts/setup_tools.sh && conda clean -afy && rm -rf tools/dlib/build

COPY --chown=user . .
ENV PATH=/home/user/miniforge3/envs/ehaa/bin:$PATH \
    OCTAVE_CLI=/home/user/miniforge3/envs/ehaa-tools/bin/octave-cli
EXPOSE 7860
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860}"]
