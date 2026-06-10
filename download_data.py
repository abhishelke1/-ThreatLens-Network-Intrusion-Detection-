"""
download_data.py — Download NSL-KDD dataset files from GitHub.

The NSL-KDD dataset is a refined version of KDD Cup 99, widely used
for benchmarking network intrusion detection systems.
Source: https://github.com/jmnwong/NSL-KDD-Dataset
"""

import os
import urllib.request

# GitHub raw URLs for the NSL-KDD .txt files
URLS = {
    "KDDTrain+.txt": "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTrain%2B.txt",
    "KDDTest+.txt": "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTest%2B.txt",
}

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def download_dataset():
    """Download KDDTrain+.txt and KDDTest+.txt into data/ folder."""
    os.makedirs(DATA_DIR, exist_ok=True)

    for filename, url in URLS.items():
        filepath = os.path.join(DATA_DIR, filename)
        if os.path.exists(filepath):
            size_mb = os.path.getsize(filepath) / (1024 * 1024)
            print(f"[SKIP] {filename} already exists ({size_mb:.2f} MB)")
            continue

        print(f"[DOWNLOADING] {filename} ...")
        try:
            urllib.request.urlretrieve(url, filepath)
            size_mb = os.path.getsize(filepath) / (1024 * 1024)
            print(f"[OK] {filename} saved ({size_mb:.2f} MB)")
        except Exception as e:
            print(f"[ERROR] Failed to download {filename}: {e}")
            print(f"  Manual download: {url}")
            return False

    # Quick sanity check — both files should be > 1 MB
    for filename in URLS:
        filepath = os.path.join(DATA_DIR, filename)
        if os.path.getsize(filepath) < 100_000:
            print(f"[WARNING] {filename} seems too small — check the file")
            return False

    print(f"\n[DONE] Dataset ready in {DATA_DIR}")
    return True


if __name__ == "__main__":
    download_dataset()
