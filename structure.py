#!/usr/bin/env python3
import os
import sys
import argparse
import json
from pathlib import Path

TEMPLATE_README = """# Neural-TTS

Project skeleton for a Neural TTS pipeline (Tacotron2 + HiFi-GAN).
"""

TEMPLATE_REQUIREMENTS = """torch
numpy
scipy
librosa
soundfile
pyyaml
matplotlib
jupyter
gradio
"""

TEMPLATE_TACOTRON_YAML = """learning_rate: 1e-3
batch_size: 32
epochs: 1000
"""

TEMPLATE_HIFIGAN_YAML = """learning_rate: 2e-4
batch_size: 8
epochs: 500
"""

TEMPLATE_PY = """# Placeholder for {filename}
"""

TEMPLATE_PREPROCESS_SH = """#!/usr/bin/env bash
set -e

if [ -z "$1" ]; then
  echo "Usage: $0 <target_dir>"
  exit 1
fi

TARGET_DIR="$1"
mkdir -p "$TARGET_DIR"
"""

TEMPLATE_DOWNLOAD_SH = """#!/usr/bin/env bash
set -e

OUT_DIR=${1:-data/raw}
mkdir -p "$OUT_DIR"
"""

TEMPLATE_APP_PY = """import gradio as gr

def synth(text: str):
    return "This is a placeholder audio path or numpy array"

iface = gr.Interface(fn=synth, inputs=gr.Textbox(lines=3, label='Text'), outputs='text')

if __name__ == '__main__':
    iface.launch()
"""

TEMPLATE_TEST = """import pytest

def test_placeholder():
    assert True
"""

def write_file(path: Path, content: str, mode: str = "w", force: bool = False):
    if path.exists() and not force:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")

def make_empty_notebook(title: str = "Notebook"):
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [f"# {title}\n"]
            }
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"}
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }
    return json.dumps(nb, indent=2)

def create_structure(root: Path, force: bool = False):
    dirs = [
        "config",
        "data/raw",
        "data/processed",
        "notebooks",
        "src/models",
        "demo/samples",
        "scripts",
        "tests",
    ]

    for d in dirs:
        (root / d).mkdir(parents=True, exist_ok=True)

    write_file(root / "README.md", TEMPLATE_README, force=force)
    write_file(root / "requirements.txt", TEMPLATE_REQUIREMENTS, force=force)

    write_file(root / "config/tacotron2.yaml", TEMPLATE_TACOTRON_YAML, force=force)
    write_file(root / "config/hifigan.yaml", TEMPLATE_HIFIGAN_YAML, force=force)

    write_file(root / "data/metadata.csv", "filename|transcript\n", force=force)

    write_file(root / "notebooks/01_preprocessing.ipynb", make_empty_notebook("01_preprocessing"), force=force)
    write_file(root / "notebooks/02_training_tacotron.ipynb", make_empty_notebook("02_training_tacotron"), force=force)
    write_file(root / "notebooks/03_training_hifigan.ipynb", make_empty_notebook("03_training_hifigan"), force=force)
    write_file(root / "notebooks/04_inference_demo.ipynb", make_empty_notebook("04_inference_demo"), force=force)

    write_file(root / "src/__init__.py", "# src package\n", force=force)
    write_file(root / "src/preprocess.py", TEMPLATE_PY.format(filename="preprocess.py"), force=force)
    write_file(root / "src/dataset.py", TEMPLATE_PY.format(filename="dataset.py"), force=force)
    write_file(root / "src/train_tacotron.py", TEMPLATE_PY.format(filename="train_tacotron.py"), force=force)
    write_file(root / "src/train_hifigan.py", TEMPLATE_PY.format(filename="train_hifigan.py"), force=force)
    write_file(root / "src/inference.py", TEMPLATE_PY.format(filename="inference.py"), force=force)
    write_file(root / "src/utils.py", TEMPLATE_PY.format(filename="utils.py"), force=force)

    write_file(root / "src/models/tacotron2.py", TEMPLATE_PY.format(filename="tacotron2.py"), force=force)
    write_file(root / "src/models/hifigan.py", TEMPLATE_PY.format(filename="hifigan.py"), force=force)

    write_file(root / "demo/app.py", TEMPLATE_APP_PY, force=force)

    write_file(root / "scripts/download_data.sh", TEMPLATE_DOWNLOAD_SH, force=force)
    write_file(root / "scripts/preprocess_data.sh", TEMPLATE_PREPROCESS_SH, force=force)
    os.chmod(root / "scripts/download_data.sh", 0o755)
    os.chmod(root / "scripts/preprocess_data.sh", 0o755)

    write_file(root / "tests/test_preprocess.py", TEMPLATE_TEST, force=force)
    write_file(root / "tests/test_models.py", TEMPLATE_TEST, force=force)
    write_file(root / "tests/test_pipeline.py", TEMPLATE_TEST, force=force)

    (root / "demo/samples/.gitkeep").write_text("", encoding="utf-8")

    print(f"Project skeleton created at: {root}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Create Neural-TTS project skeleton")
    parser.add_argument('root', nargs='?', default='Neural-TTS', help='Root folder to create')
    parser.add_argument('--force', action='store_true', help='Overwrite existing files')
    args = parser.parse_args()

    root_path = Path(args.root).resolve()
    if root_path.exists() and not args.force:
        if any(root_path.iterdir()):
            print(f"Directory {root_path} exists and is not empty. Use --force to overwrite files.")
            sys.exit(1)

    create_structure(root_path, force=args.force)