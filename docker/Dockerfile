# The scoring image (System A). The organisers' Docker guide decides the mount points and the entry command; adjust
# them once it is known. The image runs offline, so everything is copied in at build time. ./models holds:
#   Qwen3.5-4B/               (python scripts/download_models.py --repos Qwen/Qwen3.5-4B)
#   PhoWhisper-large-ft/      (the fine-tuned recogniser, from Drive models/)
#   adapters/<kept adapter>/  (from Drive runs/adapters/)
# and configs/system_final.yaml comes from scripts/make_final_config.py (nb18 cell 34 writes both into a bundle).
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
