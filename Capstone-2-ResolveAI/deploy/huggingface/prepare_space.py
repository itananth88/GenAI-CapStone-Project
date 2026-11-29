"""Assemble a Hugging Face Space repo from this project.  Usage: python deploy/huggingface/prepare_space.py <space-dir>"""

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CARD = """---
title: ResolveAI
emoji: 🛍️
colorFrom: indigo
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# ResolveAI - multi-agent customer resolution (Zyrovo Retail, fictional)

LangGraph supervisor + CrewAI retention crew + human-in-the-loop refunds, Gradio support desk. Free stack: Groq + fastembed.
"""


def main() -> None:
    dest = Path(sys.argv[1]).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    for item in ["resolveai", "knowledge", "ui", "requirements.txt", "requirements-ui.txt"]:
        src, dst = ROOT / item, dest / item
        if dst.exists():
            shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(src, dst)
    (dest / "deploy" / "huggingface").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "deploy" / "huggingface" / "start.sh", dest / "deploy" / "huggingface" / "start.sh")
    shutil.copy2(ROOT / "deploy" / "huggingface" / "Dockerfile", dest / "Dockerfile")
    (dest / "README.md").write_text(CARD, encoding="utf-8")
    print(f"Space prepared in {dest}. Commit and push it to Hugging Face.")


if __name__ == "__main__":
    main()
