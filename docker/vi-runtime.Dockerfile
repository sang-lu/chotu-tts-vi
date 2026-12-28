# CPU image for data generation, training and inference (Vietnamese scripts).
# Build: docker build -t chotu-tts-samples:local -f docker/vi-runtime.Dockerfile docker
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
RUN pip install onnxruntime==1.32.0 numpy==2.5.5 soundfile==0.14.0 soxr==1.2.0 \
    sea-g2p==0.13.0 jieba==0.42.1 num2words==0.5.14 vig2p==0.1.2 \
    "transformers==4.57.6" "huggingface_hub==0.36.2" loguru==0.8.0 attrs==26.1.0 packaging==26.4
