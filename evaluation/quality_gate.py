import csv
import sys
from pathlib import Path

REPORT = (
    Path(__file__).resolve().parent.parent
    / "outputs"
    / "quality_report.csv"
)

BASELINE = "v1"
CANDIDATE = "v2"
MIN_ACCURACY = 0.80

def get_category_accuracy(rows, version):
    version_rows = [
        row for row in rows
        if row["prompt_version"] == version
    ]

    if not version_rows:
        raise ValueError(f"No evaluation results found for {version}")

    correct = sum(
        row["category_correct"].strip().lower() == "true"
        for row in version_rows
    )

    return correct / len(version_rows)


with REPORT.open("r", encoding="utf-8", newline="") as file:
    rows = list(csv.DictReader(file))

baseline_accuracy = get_category_accuracy(rows, BASELINE)
candidate_accuracy = get_category_accuracy(rows, CANDIDATE)

# Demonstrate a failing gate without changing real evaluation results
if "--demo-fail" in sys.argv:
    print("DEMO MODE: Simulating candidate accuracy of 60%.")
    candidate_accuracy = 0.60

print("\n========== QUALITY GATE ==========")
print(f"Baseline ({BASELINE}): {baseline_accuracy:.2%}")
print(f"Candidate ({CANDIDATE}): {candidate_accuracy:.2%}")
print(f"Minimum required accuracy: {MIN_ACCURACY:.2%}")

passed = (
    candidate_accuracy >= MIN_ACCURACY
    and candidate_accuracy >= baseline_accuracy
)

if passed:
    print("\nQUALITY GATE: PASS")
    print("Candidate prompt meets the quality requirements.")
else:
    print("\nQUALITY GATE: FAIL")
    print("Candidate prompt does not meet the quality requirements.")

sys.exit(0 if passed else 1)
