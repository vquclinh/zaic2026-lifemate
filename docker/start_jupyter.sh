#!/usr/bin/env bash
# Organisers' timing run: docker run -it --gpus '"device=0"' -p 9777:9777 -v <data>:/data:ro -v <result>:/result <image> /bin/bash /code/start_jupyter.sh
# then open localhost:9777 (password / token zac2026) and run every cell of predict_notebook.ipynb.
cd /code
jupyter lab --port 9777 --ip 0.0.0.0 --NotebookApp.password='zac2026' --NotebookApp.token='zac2026' --allow-root --no-browser
