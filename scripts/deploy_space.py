"""Publish the demo: the checkpoint to a Hugging Face model repo, the app to a Gradio Space.

1. Model repo `<user>/<model-repo>`: the checkpoint as model.pt, app/MODEL_CARD.md as its card.
2. Space `<user>/<space>`: the contents of app/ (app.py, requirements.txt, README.md with the
   Space settings, and the examples in app/examples, if any). The Space variable
   BRAINSEG_MODEL_REPO tells the app where to download the model.

Both repos are created private unless --public is given, so they can be checked first. Log in
first with `hf auth login` (a write token); the token is never read or printed here. The Space
installs `brainseg` from the GitHub repository (app/requirements.txt), so push the code first.

The examples are slices of the LGG MRI Segmentation dataset: check its terms before publishing
them, or pass --no-examples.

Usage (from the repository root):
    uv run python scripts/deploy_space.py \
        --checkpoint outputs/phase5/final/<run>_final-r34-sampler-ft-s42/best.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish the model and the Gradio Space.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="a run's best.pt")
    parser.add_argument("--user", help="Hugging Face user or organisation (default: you)")
    parser.add_argument("--model-repo", default="brain-mri-lgg-unet")
    parser.add_argument("--space", default="brain-mri-lgg-segmentation")
    parser.add_argument("--public", action="store_true", help="create public repos")
    parser.add_argument("--no-examples", action="store_true", help="do not upload app/examples")
    parser.add_argument("--dry-run", action="store_true", help="show the plan, upload nothing")
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise SystemExit(f"No checkpoint at {args.checkpoint}")
    ignore = ["MODEL_CARD.md", ".gitkeep", ".DS_Store", "__pycache__/*", "*.pyc", ".gradio/*"]
    if args.no_examples:
        ignore.append("examples/*")
    private = not args.public
    if args.dry_run:
        files = [
            p.relative_to(APP).as_posix()
            for p in sorted(APP.rglob("*"))
            if p.is_file() and not any(p.relative_to(APP).match(pattern) for pattern in ignore)
        ]
        size = args.checkpoint.stat().st_size / 1e6
        print(f"Model repo ({'private' if private else 'public'}): model.pt ({size:.0f} MB),")
        print("  README.md (from app/MODEL_CARD.md)")
        print(f"Space ({'private' if private else 'public'}): {', '.join(files)}")
        return

    api = HfApi()
    user = args.user or api.whoami()["name"]
    model_repo, space_repo = f"{user}/{args.model_repo}", f"{user}/{args.space}"

    api.create_repo(model_repo, repo_type="model", private=private, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(args.checkpoint),
        path_in_repo="model.pt",
        repo_id=model_repo,
        commit_message=f"Upload {args.checkpoint.parent.name}",
    )
    api.upload_file(
        path_or_fileobj=str(APP / "MODEL_CARD.md"), path_in_repo="README.md", repo_id=model_repo
    )
    print(f"Model: https://huggingface.co/{model_repo}")

    api.create_repo(
        space_repo,
        repo_type="space",
        space_sdk="gradio",
        private=private,
        exist_ok=True,
        space_variables=[{"key": "BRAINSEG_MODEL_REPO", "value": model_repo}],
    )
    api.add_space_variable(space_repo, "BRAINSEG_MODEL_REPO", model_repo)  # also on re-deploys
    api.upload_folder(
        repo_id=space_repo,
        folder_path=str(APP),
        repo_type="space",
        ignore_patterns=ignore,
        commit_message="Deploy the demo",
    )
    print(f"Space: https://huggingface.co/spaces/{space_repo}")
    if private:
        print("Both repos are private: check them, then make them public in their settings.")
        print("While the model repo is private, the Space can only download it with a read")
        print("token stored as the Space secret HF_TOKEN (Space settings -> Secrets).")


if __name__ == "__main__":
    main()
