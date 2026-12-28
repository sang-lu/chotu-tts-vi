# CPU image that runs the VieNeu-TTS teacher.
# Build: docker build -t chotu-tts-vieneu:local -f docker/vi-vieneu.Dockerfile docker
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
# tokenizers 1.x removed Tokenizer.encode, which vieneu 3.7.1 calls.
RUN pip install vieneu==3.7.1 "tokenizers<1"
