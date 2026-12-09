"""Generate the expanded-search appendix from saved split and seed metrics."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev

PAPER = Path(__file__).resolve().parent
RUN = PAPER.parent / "results/phase4/epoch_search"


def generate():
    with (RUN/"metrics.csv").open() as stream:
        data = list(csv.DictReader(stream))
    settings = json.loads((RUN/"protocol.json").read_text())
    table = [
        r"\begin{table}[htbp]\centering\small",
        r"\caption{Unconverged dynamic classifiers. Entries give the mean and sample standard deviation across fitting seeds. F1 uses a threshold chosen on validation.}",
        r"\label{tab:epoch-search}",
        r"\begin{tabular}{llrrr}\toprule",
        r"Model & Protocol & Pooled AP & Snapshot AP & Illicit F1 \\",
        r"\midrule",
    ]
    for name, title in (("evolvegcn","EvolveGCN-H"),("roland","ROLAND-GRU")):
        for split, label in (("main","Main protocol"),("weber","Weber split")):
            rows = [r for r in data if r["family"] == name and r["split"] == split and r["period"] == "all"]
            assert {int(r["seed"]) for r in rows} == set(settings["seeds"])
            values = []
            for metric in ("ap", "snapshot_ap","f1"):
                series = [float(r[metric]) for r in rows]
                values.append(f"{mean(series):.3f} ({stdev(series):.3f})")
            table.append(" & ".join([title, label, *values]) + r" \\")
    table.append(r"\bottomrule\end{tabular}\end{table}")
    (PAPER/"generated/epoch_table.tex").write_text("\n".join(table)+"\n")
    traces = []
    for path in sorted(RUN.glob("selection_*.csv")):
        with path.open() as stream:
            traces.extend(csv.DictReader(stream))
    assert len(traces) == 2 * len(settings["seeds"]) * len(settings["widths"])
    peaks = [int(r["epoch"]) for r in traces]
    ends = [int(r["last_epoch"]) for r in traces]
    assert all(1 < p <= q-settings["post_peak"] for p,q in zip(peaks,ends))
    summary = (f"Both width candidates ran for at least {settings['initial_limit']} epochs. "
               f"The search added {settings['extension']} epochs whenever the best validation AP lay "
               f"within the final {settings['post_peak']} epochs. Across all {len(peaks)} searches, "
               f"validation AP peaked between epochs {min(peaks)} and {max(peaks)}. "
               f"Every peak had at least {min(e-p for p,e in zip(peaks,ends))} later validation checks. "
               "An interior peak supports checkpoint selection. It does not establish parameter convergence.")
    (PAPER/"generated/epoch_search.tex").write_text(summary+"\n")


if __name__ == "__main__":
    generate()
