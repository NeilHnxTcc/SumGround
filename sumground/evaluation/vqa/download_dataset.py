"""
Download HuggingFace datasets via hf-mirror.com with SSL verification disabled.
Uses direct HTTP requests instead of huggingface_hub internals to avoid SSL issues
behind corporate proxies.

Usage (from project root):
    python -m sumground.evaluation.vqa.download_dataset --repo OpenGVLab/MVBench --type dataset \
        --local_dir /path/to/save

    python -m sumground.evaluation.vqa.download_dataset --repo lmms-lab/egoschema --type dataset \
        --local_dir /path/to/save [--ignore "*.zip"]
"""

import argparse
import os
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

import requests

MIRROR = "https://hf-mirror.com"
SESSION = requests.Session()
SESSION.verify = False


def _api_tree(repo_id: str, repo_type: str, path: str = "") -> list:
    """Return list of items under `path` in the repo tree."""
    if repo_type == "dataset":
        url = f"{MIRROR}/api/datasets/{repo_id}/tree/main/{path}"
    else:
        url = f"{MIRROR}/api/models/{repo_id}/tree/main/{path}"
    r = SESSION.get(url, timeout=60)
    r.raise_for_status()
    return r.json()


def _resolve_url(repo_id: str, repo_type: str, file_path: str) -> str:
    if repo_type == "dataset":
        return f"{MIRROR}/datasets/{repo_id}/resolve/main/{file_path}"
    else:
        return f"{MIRROR}/{repo_id}/resolve/main/{file_path}"


def _download_file(url: str, dest: Path, max_retries: int = 10) -> None:
    """Download url to dest with resume support and retry on SSL/network errors."""
    dest.parent.mkdir(parents=True, exist_ok=True)

    for attempt in range(1, max_retries + 1):
        # Always read current file size for resume (may have grown from a previous attempt)
        resume_byte = dest.stat().st_size if dest.exists() else 0
        headers = {"Range": f"bytes={resume_byte}-"} if resume_byte else {}
        try:
            r = SESSION.get(url, headers=headers, stream=True, timeout=120)
            if r.status_code == 416:
                # Range not satisfiable → file already complete
                return
            r.raise_for_status()

            total = int(r.headers.get("content-length", 0)) + resume_byte
            mode = "ab" if resume_byte else "wb"
            downloaded = resume_byte

            with open(dest, mode) as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)

            if total > 0:
                pct = downloaded / total * 100
                print(f"    {dest.name}: {downloaded/1024/1024:.1f}/{total/1024/1024:.1f} MB ({pct:.0f}%)")
            return  # success

        except Exception as e:
            wait = 2 ** attempt  # exponential back-off: 2s, 4s, 8s, …
            if attempt < max_retries:
                print(f"    [retry {attempt}/{max_retries}] {type(e).__name__}: {e} — retrying in {wait}s")
                time.sleep(wait)
            else:
                raise


def _collect_files(repo_id: str, repo_type: str, path: str, ignore: list) -> list:
    """Recursively collect all file paths under `path`."""
    items = _api_tree(repo_id, repo_type, path)
    files = []
    for item in items:
        item_path = item["path"]
        # Check ignore patterns
        skip = False
        for pat in ignore:
            import fnmatch
            if fnmatch.fnmatch(item_path, pat) or fnmatch.fnmatch(Path(item_path).name, pat):
                skip = True
                break
        if skip:
            print(f"  [SKIP] {item_path}")
            continue
        if item["type"] == "file":
            files.append((item_path, item.get("size", 0)))
        elif item["type"] == "directory":
            files.extend(_collect_files(repo_id, repo_type, item_path, ignore))
    return files


def download(repo_id: str, repo_type: str, local_dir: str, ignore: list = None) -> None:
    ignore = ignore or []
    local_path = Path(local_dir)
    local_path.mkdir(parents=True, exist_ok=True)

    print(f"Scanning {repo_type} repo: {repo_id}")
    print(f"  Mirror : {MIRROR}")
    print(f"  Dest   : {local_dir}")

    files = _collect_files(repo_id, repo_type, "", ignore)
    total_size = sum(s for _, s in files)
    print(f"  Files  : {len(files)}  ({total_size/1024/1024/1024:.2f} GB total)\n")

    for i, (file_path, size) in enumerate(files, 1):
        dest = local_path / file_path
        if dest.exists() and dest.stat().st_size == size and size > 0:
            print(f"  [{i}/{len(files)}] SKIP (complete): {file_path}")
            continue
        print(f"  [{i}/{len(files)}] {file_path}  ({size/1024/1024:.1f} MB)")
        url = _resolve_url(repo_id, repo_type, file_path)
        try:
            _download_file(url, dest)
        except Exception as e:
            print(f"    ERROR: {e}")

    print(f"\nDone! Saved to: {local_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, help="HuggingFace repo id, e.g. OpenGVLab/MVBench")
    parser.add_argument("--type", default="dataset", choices=["dataset", "model", "space"], dest="repo_type")
    parser.add_argument("--local_dir", required=True, help="Local directory to save files")
    parser.add_argument("--ignore", nargs="*", default=[], help="Glob patterns to ignore, e.g. '*.zip'")
    args = parser.parse_args()

    download(args.repo, args.repo_type, args.local_dir, args.ignore)
