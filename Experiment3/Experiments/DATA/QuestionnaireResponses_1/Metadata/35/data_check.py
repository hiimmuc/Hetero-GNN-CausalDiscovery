from collections import Counter
from openpyxl import load_workbook

workbook = load_workbook("database_similarity.xlsx", read_only=True, data_only=True)
rows = workbook["Sheet1"].values
id_column = next(rows).index("Participant ID")

counts = Counter()
for row in rows:
    value = row[id_column]
    if value is not None and str(value).strip():
        counts[str(value).strip()] += 1

workbook.close()

print(f"Number of unique IDs: {sum(counts[f'P{i}'] > 0 for i in range(1, 36))}")
print(f"Total records: {sum(counts[f'P{i}'] for i in range(1, 36))}")
print("-" * 25)

for i in range(1, 36):
    participant_id = f"P{i}"
    print(f"{participant_id}\t{counts[participant_id]} trials")