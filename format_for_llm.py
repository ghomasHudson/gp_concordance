"""Format discharge summaries and lab tests into an axolotl fine-tuning dataset."""
import json
import re
from pathlib import Path

import pandas as pd

from extract_bloods import extract_bloods

GRACE_DAYS = 7

INSTRUCTION = (
    "You are a clinical audit assistant. Given the 'Actions for GP' section of a "
    "hospital discharge summary, predict whether the requested blood test was "
    "completed within the requested timeframe. Reply with exactly one word: "
    "'concordant' or 'not concordant'."
)


def parse_days_upper(days_str: str) -> int | None:
    """Return the upper bound of a days string like '7', '7-14', or '14-21'.

    Returns None if the string is empty or contains no digits.
    """
    if not days_str:
        return None
    numbers = re.findall(r"\d+", days_str)
    if not numbers:
        return None
    return int(numbers[-1])


def main():
    summaries = pd.read_csv("discharge_summaries.csv", parse_dates=["DischargeDate"])
    lab_tests = pd.read_csv("lab_tests.csv", parse_dates=["creatineDate"])

    # For each spell take the earliest creatinine test date
    earliest = (
        lab_tests.groupby("SpellSerial")["creatineDate"]
        .min()
        .reset_index()
        .rename(columns={"creatineDate": "earliestCreatineDate"})
    )

    df = summaries.merge(earliest, on="SpellSerial", how="left")
    df["creatineInterval"] = (df["earliestCreatineDate"] - df["DischargeDate"]).dt.days

    dataset = []
    skipped = 0
    for _, row in df.iterrows():
        text = row["actions_for_gp"]
        tests = extract_bloods(text)

        # Use the first blood test that has a days value
        days_str = next((t.days for t in tests if t.days), "")
        requested_days = parse_days_upper(days_str)

        if requested_days is None:
            # No timeframe to evaluate against — skip this sample
            skipped += 1
            continue

        creatine_interval = (
            None if pd.isna(row["creatineInterval"]) else int(row["creatineInterval"])
        )

        if creatine_interval is None:
            concordant = False  # Test was never performed
        else:
            concordant = creatine_interval <= requested_days + GRACE_DAYS

        label = "concordant" if concordant else "not concordant"
        print(
            f"{row['SpellSerial']}: interval={creatine_interval}d, "
            f"requested≤{requested_days}d (+{GRACE_DAYS} grace) → {label}"
        )

        dataset.append({
            "messages": [
                {"role": "user", "content": INSTRUCTION + "\n\n" + text},
                {"role": "assistant", "content": label},
            ],
        })

    out_path = Path("dataset.json")
    out_path.write_text(json.dumps(dataset, indent=2))
    print(f"\nWrote {len(dataset)} samples to {out_path} ({skipped} skipped — no timeframe)")


if __name__ == "__main__":
    main()
