# Student Record and Academic Management System
# Academic Performance Analytics Dashboard
# Input: students.csv with student_id, student_name, semester, subject_code, and marks columns.
# Install dependencies: pip install pandas numpy matplotlib seaborn

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# Load CSV and preserve identifiers as text.
df = pd.read_csv("students.csv", dtype={"student_id": "string"})
df.columns = df.columns.str.strip().str.lower()
df["marks"] = pd.to_numeric(df["marks"], errors="coerce")
df["semester"] = pd.to_numeric(df["semester"], errors="coerce")
df["student_name"] = df["student_name"].astype("string").str.strip()

# Keep plausible marks; retain invalid rows separately for review.
invalid = df[df["marks"].notna() & ~df["marks"].between(0, 100)]
clean = df[df["marks"].between(0, 100)].copy()

# Summarize performance by student and subject.
student_summary = clean.groupby(
    ["student_id", "student_name"], as_index=False
).agg(average=("marks", "mean"), assessments=("marks", "count"))

subject_summary = clean.groupby("subject_code")["marks"].agg(
    ["mean", "median", "min", "max", "count"]
)

# Assign illustrative grade bands; confirm institutional rules before use.
grade_bins = [0, 40, 60, 70, 80, 101]
grade_labels = ["F", "D", "C", "B", "A"]
clean["grade"] = pd.cut(
    clean["marks"], bins=grade_bins, labels=grade_labels, right=False
)

# Calculate NumPy statistics from student averages.
values = student_summary["average"].dropna().to_numpy()
stats = {
    "mean": float(np.mean(values)) if values.size else None,
    "median": float(np.median(values)) if values.size else None,
    "min": float(np.min(values)) if values.size else None,
    "max": float(np.max(values)) if values.size else None,
    "std_population": float(np.std(values, ddof=0)) if values.size else None,
}
# Use ddof=1 for sample standard deviation when appropriate.

# Create charts and export analysis results.
Path("reports").mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
subject_summary["mean"].sort_values().plot(
    kind="bar", ax=axes[0], color="#137C8B"
)
axes[0].set_title("Average marks by subject")
axes[0].set_ylabel("Average marks (0-100)")
axes[0].set_xlabel("Subject")
sns.countplot(
    data=clean,
    x="grade",
    order=["A", "B", "C", "D", "F"],
    ax=axes[1],
    color="#16324F",
)
axes[1].set_title("Grade distribution")
axes[1].set_xlabel("Grade")
axes[1].set_ylabel("Assessment count")
fig.tight_layout()
fig.savefig("reports/academic_overview.png", dpi=160)
plt.close(fig)

student_summary.sort_values("average", ascending=False).to_csv(
    "reports/student_summary.csv", index=False
)
subject_summary.to_csv("reports/subject_summary.csv")
invalid.to_csv("reports/invalid_marks_for_review.csv", index=False)

print("Analysis complete.")
print("Statistics:", stats)
print("Reports saved in the reports folder.")
