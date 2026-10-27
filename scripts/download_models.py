"""Downloads the checkpoints of a system (on Colab into the shared Drive folder ZAIC-LifeMate/models, once for all
accounts; for the Docker image into ./models, since the image must run without network access). A finished download
leaves a .download_complete marker and is skipped next time.

    python scripts/download_models.py --system a          # Qwen3-ASR-0.6B-hf + Qwen3.5-4B
    python scripts/download_models.py --repos vinai/PhoWhisper-large
"""
from __future__ import annotations

import argparse
from pathlib import Path

SYSTEMS = {
    "a": ["Qwen/Qwen3-ASR-0.6B-hf", "Qwen/Qwen3.5-4B"],
    "b": ["vinai/PhoWhisper-large", "XHToken/Spark-X2.6-4B"],
    "fallback": ["Qwen/Qwen3-ASR-0.6B-hf", "Qwen/Qwen3-4B-Instruct-2507"],
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=sorted(SYSTEMS), default=None)
    parser.add_argument("--repos", nargs="*", default=[])
    parser.add_argument("--out", default="models")
    args = parser.parse_args()
    from huggingface_hub import HfApi, snapshot_download
    api = HfApi()
    repos = (SYSTEMS[args.system] if args.system else []) + args.repos
    for repo in repos:
        target = Path(args.out) / repo.split("/")[-1]
        done = target / ".download_complete"
        if done.is_file():
            print(f"{repo}: already in {target}", flush=True)
            continue
        print(f"{repo} -> {target}", flush=True)
        files = api.list_repo_files(repo)
        ignore = ["*.msgpack", "*.h5", "*.onnx", "*.ot", "original/*"]
        if any(f.endswith(".safetensors") for f in files):  # some repos (e.g. PhoWhisper) ship .bin weights only
            ignore += ["*.pt", "*.bin"]
        snapshot_download(repo, local_dir=str(target), ignore_patterns=ignore)
        done.write_text(repo + "\n")


if __name__ == "__main__":
    main()
