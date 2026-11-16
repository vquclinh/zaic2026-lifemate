# The submission image, laid out as the organisers' Docker guide asks:
#   /code/predict.sh             run command: docker run --gpus '"device=0"' -v <data>:/data:ro -v <result>:/result \
#                                  <image> /bin/bash /code/predict.sh   -> /result/submission.jsonl
#   /code/predict.py             called by predict.sh (lifemate.runtime.predict with the final config)
#   /code/start_jupyter.sh       jupyter lab on port 9777 (password / token zac2026)
#   /code/predict_notebook.ipynb the timing notebook -> /result/jupyter_submission.jsonl
#   /code/lifemate, /code/configs/system_final.yaml   inference code and the final config
#   /code/saved_models/          the weights used at inference (no base model used only for training)
#   /code/training_code/         the whole repository: training code, notebooks, README.md (download links)
#   /code/requirements.txt, /code/README.md
#
# Build context = the repository root, plus ./models (not in git) holding what runs/docker_bundle lists:
#   models/Qwen3.5-4B-text/          Qwen3.5-4B without the vision tower and the mtp head (nb18 cell 36)
#   models/PhoWhisper-large-ft/      the fine-tuned recogniser (Drive models/)
#   models/adapters/grpo10_it12/     the kept LoRA adapter (Drive runs/adapters/)
# and configs/system_final.yaml copied from runs/docker_bundle/system_final.yaml (its paths are /code/saved_models/...).
#   docker build -f docker/Dockerfile -t zac2026-wokeupat3am:v1 .
#
# Base image: the one the guide names (CUDA 13.2, Ubuntu 22.04, Python 3.10). vLLM 0.31.0 and torch 2.13.0 come from
# PyPI as in every evaluated run (CUDA 13.0 wheels, which the organisers' 13.2 driver runs).
FROM nvidia/cuda:13.2.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    TZ=Asia/Ho_Chi_Minh \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=2026 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    VLLM_ENABLE_V1_MULTIPROCESSING=0 \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1

# The guide's packages, plus a C compiler and the Python headers: Triton and torch.compile build their kernels at run
# time (offline).
RUN apt-get update \
    && apt-get -y install --no-install-recommends tzdata libgl1-mesa-glx libglib2.0-0 vim ffmpeg python3-pip \
        python3-dev build-essential \
    && ln -fs /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /code
# The same versions as every evaluated run (requirements.txt: vllm 0.31.0, transformers 5.17.0, xgrammar 0.2.7);
# jupyterlab is required by the guide.
COPY requirements.txt /code/requirements.txt
RUN python3 -m pip install --no-cache-dir --upgrade pip \
    && python3 -m pip install --no-cache-dir jupyterlab==4.4.10 \
    && python3 -m pip install --no-cache-dir -r /code/requirements.txt

COPY README.md /code/
COPY lifemate /code/lifemate
COPY configs /code/configs
COPY docker/predict.sh docker/predict.py docker/start_jupyter.sh docker/predict_notebook.ipynb /code/
COPY lifemate /code/training_code/lifemate
COPY scripts /code/training_code/scripts
COPY notebooks /code/training_code/notebooks
COPY eval /code/training_code/eval
COPY tests /code/training_code/tests
COPY configs /code/training_code/configs
COPY docs /code/training_code/docs
COPY docker /code/training_code/docker
COPY README.md requirements.txt requirements-dev.txt /code/training_code/
COPY models /code/saved_models
# configs written before the move to /code still name /app/models; CRLF removed in case of a Windows checkout
RUN mkdir -p /app && ln -s /code/saved_models /app/models \
    && sed -i 's/\r$//' /code/predict.sh /code/start_jupyter.sh \
    && chmod +x /code/predict.sh /code/start_jupyter.sh \
    && find /code -name __pycache__ -prune -exec rm -rf {} +

# The organisers pass their own command (/bin/bash /code/predict.sh or /bin/bash /code/start_jupyter.sh).
CMD ["/bin/bash", "/code/predict.sh"]
