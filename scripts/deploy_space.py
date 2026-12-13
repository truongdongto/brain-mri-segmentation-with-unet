"""Publish the demo: the model to a Hugging Face model repo, the demo to a Space.

1. Model repo `<user>/<model-repo>`: the checkpoint as model.pt, the ONNX export as model.onnx
   (if present), and app/MODEL_CARD.md as its card.
2. Space `<user>/<space>`, one of two kinds:
   - static (default, free): the contents of space/, a web page that runs model.onnx in the
     browser with ONNX Runtime Web. Run scripts/export_onnx.py and
     scripts/make_demo_examples.py first.
   - gradio: the contents of app/, a Python app that downloads model.pt from the model repo (the
     Space variable BRAINSEG_MODEL_REPO says where). Hugging Face requires a PRO subscription to
     host Gradio Spaces on its free CPU.

Both repos are created private unless --public is given, so they can be checked first. Log in
first with `hf auth login` (a write token); the token is never read or printed here.

The examples are slices of the LGG MRI Segmentation dataset: check its terms before publishing
them, or pass --no-examples.

Usage (from the repository root):
    uv run python scripts/deploy_space.py \\
        --checkpoint outputs/phase5/final/<run>_final-r34-sampler-ft-s42/best.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = {"static": ROOT / "space", "gradio": ROOT / "app"}
COMMON_IGNORE = ["MODEL_CARD.md", ".gitkeep", ".DS_Store", "__pycache__/*", "*.pyc", ".gradio/*"]


def space_files(folder: Path, ignore: list[str]) -> list[str]:
    """Files of `folder` that the upload keeps (same patterns as `upload_folder`)."""
    files = []
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder)
        if path.is_file() and not any(relative.match(pattern) for pattern in ignore):
            files.append(relative.as_posix())
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish the model and the demo Space.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="a run's best.pt")
    parser.add_argument("--kind", choices=sorted(FOLDERS), default="static")
    parser.add_argument("--user", help="Hugging Face user or organisation (default: you)")
    parser.add_argument("--model-repo", default="brain-mri-lgg-unet")
    parser.add_argument("--space", default="brain-mri-lgg-segmentation")
    parser.add_argument("--public", action="store_true", help="create public repos")
    parser.add_argument("--no-examples", action="store_true", help="do not upload the examples")
    parser.add_argument("--dry-run", action="store_true", help="show the plan, upload nothing")
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise SystemExit(f"No checkpoint at {args.checkpoint}")
    folder = FOLDERS[args.kind]
    ignore = list(COMMON_IGNORE)
    if args.kind == "static":
        ignore.append("dev/*")  # the JavaScript check, not part of the page
        missing = [name for name in ("model.onnx", "model.json") if not (folder / name).exists()]
        if missing:
            raise SystemExit(f"Missing {', '.join(missing)} in space/: run scripts/export_onnx.py")
        if not args.no_examples and not (folder / "examples/index.json").exists():
            raise SystemExit("No examples in space/: run scripts/make_demo_examples.py")
    if args.no_examples:
        ignore.append("examples/*")
    onnx = ROOT / "space/model.onnx"
    private = not args.public
    visibility = "private" if private else "public"

    if args.dry_run:
        size = args.checkpoint.stat().st_size / 1e6
        extra = ", model.onnx" if onnx.exists() else ""
        print(f"Model repo ({visibility}): model.pt ({size:.0f} MB){extra},")
        print("  README.md (from app/MODEL_CARD.md)")
        print(f"Space ({args.kind}, {visibility}): {', '.join(space_files(folder, ignore))}")
        return

    from huggingface_hub import HfApi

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
    if onnx.exists():
        api.upload_file(path_or_fileobj=str(onnx), path_in_repo="model.onnx", repo_id=model_repo)
    api.upload_file(
        path_or_fileobj=str(ROOT / "app/MODEL_CARD.md"),
        path_in_repo="README.md",
        repo_id=model_repo,
    )
    print(f"Model: https://huggingface.co/{model_repo}")

    variables = [{"key": "BRAINSEG_MODEL_REPO", "value": model_repo}]
    api.create_repo(
        space_repo,
        repo_type="space",
        space_sdk=args.kind,
        private=private,
        exist_ok=True,
        space_variables=variables if args.kind == "gradio" else None,
    )
    if args.kind == "gradio":
        api.add_space_variable(space_repo, "BRAINSEG_MODEL_REPO", model_repo)  # on re-deploys
    api.upload_folder(
        repo_id=space_repo,
        folder_path=str(folder),
        repo_type="space",
        ignore_patterns=ignore,
        commit_message=f"Deploy the {args.kind} demo",
    )
    print(f"Space: https://huggingface.co/spaces/{space_repo}")
    if private:
        print("Both repos are private: check them, then make them public in their settings.")
        if args.kind == "gradio":
            print("While the model repo is private, the Gradio Space needs a read token in the")
            print("Space secret HF_TOKEN to download it (Space settings -> Secrets).")


if __name__ == "__main__":
    main()
