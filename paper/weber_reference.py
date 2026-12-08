"""Render the published Table 2 entry at the precision printed by Weber et al."""
import csv
from pathlib import Path

paper = Path(__file__).resolve().parent
with (paper.parent / "results/phase4/weber/published.csv").open() as source:
    row, = csv.DictReader(source)
assert row["model"] == "EvolveGCN" and row["metric"] == "illicit_f1"
(paper / "generated/weber_reference.tex").write_text(
    f"Weber et al., Table~{row['table']}, report illicit F1 "
    + chr(96) * 2 + row["value"] + "'' for EvolveGCN "
    + r"\cite{weber}. " + "They give no ROLAND result.\n")
