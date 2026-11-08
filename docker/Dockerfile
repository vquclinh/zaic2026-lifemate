# Skeleton of the scoring image (System A). The organisers' Docker guide is not published yet; adjust the mount
# points and the entry command once it is. The image must run offline, so the checkpoints are copied in at build time:
#   python scripts/download_models.py --system a   (fills ./models)
#   docker build -f docker/Dockerfile -t lifemate:a .
#   docker run --gpus all -v /path/to/private_test:/data -v $PWD/result:/result lifemate:a
FROM vllm/vllm-openai:v0.31.0

ENV PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    VLLM_ENABLE_V1_MULTIPROCESSING=0

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir transformers==5.17.0 xgrammar==0.2.7 pyyaml soundfile scipy

COPY lifemate /app/lifemate
COPY configs /app/configs
COPY docker/entrypoint.sh /app/docker/entrypoint.sh
COPY models /app/models

ENTRYPOINT ["bash", "/app/docker/entrypoint.sh"]
