import csv
from pathlib import Path

from llmops.classify import classify_complaint

BASE_DIR = Path(__file__).resolve().parent

# Use the 12-ticket dataset
DATASET = BASE_DIR / "it_tickets.csv"

REPORT = BASE_DIR.parent / "outputs" / "quality_report.csv"

versions = ["v1", "v2"]
results = []

# Read evaluation dataset
with DATASET.open("r", encoding="utf-8", newline="") as file:
    complaints = list(csv.DictReader(file))

if not complaints:
    raise ValueError("Evaluation dataset is empty.")

# Evaluate both prompt versions
for version in versions:

    category_correct = 0
    priority_correct = 0

    for item in complaints:

        complaint = item["complaint"]

        prediction = classify_complaint(
            complaint,
            prompt_version=version
        )

        predicted_category = prediction.get("category", "")
        predicted_priority = prediction.get("priority", "")

        category_match = (
            predicted_category.strip().lower()
            == item["expected_category"].strip().lower()
        )

        priority_match = (
            predicted_priority.strip().lower()
            == item["expected_priority"].strip().lower()
        )

        if category_match:
            category_correct += 1

        if priority_match:
            priority_correct += 1

        results.append({
            "ticket_id": item.get("ticket_id", ""),
            "prompt_version": version,
            "complaint": complaint,
            "expected_category": item["expected_category"],
            "predicted_category": predicted_category,
            "category_correct": category_match,
            "expected_priority": item["expected_priority"],
            "predicted_priority": predicted_priority,
            "priority_correct": priority_match
        })

    category_accuracy = category_correct / len(complaints)
    priority_accuracy = priority_correct / len(complaints)

    # Add overall accuracy to each row for this version
    for row in results:
        if row["prompt_version"] == version:
            row["category_accuracy"] = round(category_accuracy, 2)
            row["priority_accuracy"] = round(priority_accuracy, 2)

# Save quality report
REPORT.parent.mkdir(parents=True, exist_ok=True)

with REPORT.open("w", encoding="utf-8", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

# Display evaluation results
print("\n========== PROMPT EVALUATION ==========")

print(f"Total evaluation tickets: {len(complaints)}")

for version in versions:

    rows = [
        row for row in results
        if row["prompt_version"] == version
    ]

    category_accuracy = rows[0]["category_accuracy"]
    priority_accuracy = rows[0]["priority_accuracy"]

    print(f"\nPrompt: {version}")
    print(f"Category Accuracy: {category_accuracy:.2%}")
    print(f"Priority Accuracy: {priority_accuracy:.2%}")

print(f"\nQuality report saved to: {REPORT}")
