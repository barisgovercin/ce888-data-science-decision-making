"""
Download the Credit Card Fraud dataset (Dal Pozzolo et al., 2015; ODbL) and
save it as data/creditcard.csv (~144 MB, git-ignored).

Source: the copy of the Kaggle "mlg-ulb/creditcardfraud" CSV hosted for the
TensorFlow imbalanced-data tutorial (no Kaggle account needed).  OpenML
dataset 1597 was tried first but served a truncated file on 2026-12-10
(211,446 lines, failed its own MD5 check).

The script verifies row count, class counts and the SHA-256 recorded when
the published results were produced.

Usage:  python scripts/fetch_creditcard.py [--out data/creditcard.csv]
"""

import argparse
import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
EXPECTED_SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
EXPECTED_SHAPE = (284_807, 31)
EXPECTED_FRAUD = 492


def main() -> None:
    parser = argparse.ArgumentParser(description="Download data/creditcard.csv")
    parser.add_argument("--out", default="data/creditcard.csv")
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(URL, out)

    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    frame = pd.read_csv(out)
    print(f"Saved {frame.shape[0]} rows x {frame.shape[1]} cols to {out}")
    print(f"sha256: {digest}")
    if frame.shape != EXPECTED_SHAPE or int(frame["Class"].sum()) != EXPECTED_FRAUD:
        raise SystemExit("Unexpected shape or class counts — the download is incomplete.")
    if digest != EXPECTED_SHA256:
        print("WARNING: checksum differs from the file used for the published results.")


if __name__ == "__main__":
    main()
