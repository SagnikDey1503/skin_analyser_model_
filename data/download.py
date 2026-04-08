"""Download all datasets for face analysis pipeline."""

import os
import subprocess
import sys
import zipfile
import shutil
from pathlib import Path


BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "datasets_raw"


def download_isgd():
    """Download Indian Skincare and Grooming Dataset from Kaggle."""
    dest = DATA_DIR / "isgd"
    if dest.exists() and any(dest.iterdir()):
        print("[ISGD] Already downloaded, skipping.")
        return dest

    dest.mkdir(parents=True, exist_ok=True)
    print("[ISGD] Downloading from Kaggle...")
    subprocess.run(
        [
            sys.executable, "-m", "kaggle", "datasets", "download",
            "-d", "himalrana2610/indian-skincare-and-grooming-dataset",
            "-p", str(dest), "--unzip"
        ],
        check=True,
    )
    print("[ISGD] Download complete.")
    return dest


def download_ffhq_wrinkle():
    """Download FFHQ-Wrinkle dataset masks from GitHub."""
    dest = DATA_DIR / "ffhq_wrinkle"
    if dest.exists() and any(dest.iterdir()):
        print("[FFHQ-Wrinkle] Already downloaded, skipping.")
        return dest

    dest.mkdir(parents=True, exist_ok=True)
    print("[FFHQ-Wrinkle] Cloning repository...")
    subprocess.run(
        [
            "git", "clone", "--depth", "1",
            "https://github.com/labhai/ffhq-wrinkle-dataset.git",
            str(dest / "repo")
        ],
        check=True,
    )
    print("[FFHQ-Wrinkle] Download complete.")
    print("[FFHQ-Wrinkle] NOTE: You need FFHQ images separately.")
    print("[FFHQ-Wrinkle] We will use only images that have manual wrinkle masks.")
    return dest


def download_acne_det(api_key: str):
    """Download Acne-DET dataset from Roboflow."""
    dest = DATA_DIR / "acne_det"
    if dest.exists() and any(dest.iterdir()):
        print("[Acne-DET] Already downloaded, skipping.")
        return dest

    dest.mkdir(parents=True, exist_ok=True)
    print("[Acne-DET] Downloading from Roboflow...")

    from roboflow import Roboflow
    rf = Roboflow(api_key=api_key)
    project = rf.workspace("acne-vulgaris-detection").project("acne04-detection")
    version = project.version(1)
    dataset = version.download("yolov8", location=str(dest))
    print("[Acne-DET] Download complete.")
    return dest


def download_all(roboflow_key: str = None):
    """Download all datasets."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("DOWNLOADING ALL DATASETS")
    print("=" * 60)

    # ISGD
    try:
        isgd_path = download_isgd()
    except Exception as e:
        print(f"[ISGD] Error: {e}")
        isgd_path = None

    # FFHQ-Wrinkle
    try:
        ffhq_path = download_ffhq_wrinkle()
    except Exception as e:
        print(f"[FFHQ-Wrinkle] Error: {e}")
        ffhq_path = None

    # Acne-DET
    if roboflow_key:
        try:
            acne_path = download_acne_det(roboflow_key)
        except Exception as e:
            print(f"[Acne-DET] Error: {e}")
            acne_path = None
    else:
        print("[Acne-DET] Skipped - no Roboflow API key provided.")
        acne_path = None

    print("=" * 60)
    print("DOWNLOAD SUMMARY")
    print(f"  ISGD:          {isgd_path or 'FAILED'}")
    print(f"  FFHQ-Wrinkle:  {ffhq_path or 'FAILED'}")
    print(f"  Acne-DET:      {acne_path or 'FAILED'}")
    print("=" * 60)

    return isgd_path, ffhq_path, acne_path


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--roboflow-key", type=str, default=None)
    args = parser.parse_args()
    download_all(roboflow_key=args.roboflow_key)
