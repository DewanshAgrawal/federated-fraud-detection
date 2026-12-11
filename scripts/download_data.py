"""Download the public credit-card fraud dataset (ULB, Kaggle "creditcardfraud") to data/creditcard.csv.

The original lives on Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud (needs a login). This script uses a public GitHub mirror of the
same file and checks it: 284,807 transactions, 492 frauds.
"""
import urllib.request
from pathlib import Path

import pandas as pd

URL = "https://raw.githubusercontent.com/nsethi31/Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv"
DEST = Path(__file__).resolve().parent.parent / "data" / "creditcard.csv"


def main():
    DEST.parent.mkdir(exist_ok=True)
    if not DEST.exists():
        print(f"Downloading about 100 MB to {DEST} ...")
        urllib.request.urlretrieve(URL, DEST)
    df = pd.read_csv(DEST, usecols=["Class"])
    assert len(df) == 284_807 and int(df["Class"].sum()) == 492, "unexpected file, delete it and retry"
    print("OK: 284,807 transactions, 492 frauds")


if __name__ == "__main__":
    main()
