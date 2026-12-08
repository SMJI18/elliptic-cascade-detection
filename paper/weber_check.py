"""Verify the Weber split score files and generate the manuscript comparison."""
import csv
import gzip
from itertools import groupby
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/phase4/weber"


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def verify(family, seed, expected_ap, rules):
    def read(path):
        with gzip.open(path, "rt") as stream:
            return sorted(csv.DictReader(stream), key=lambda r: int(r["txId"]))
    predictions = read(OUT / f"{family}_{seed}.csv.gz")
    reference = read(ROOT / "results/phase2/forest_7.csv.gz")
    def identities(records):
        return [(r["txId"], r["step"], r["label"]) for r in records]
    assert identities(predictions) == identities(reference)
    known = sorted(((float(r["score"]), int(r["label"])) for r in predictions
                    if int(r["label"]) >= 0), reverse=True)
    hits = seen = 0
    area = 0.
    for _, tied in groupby(known, key=lambda pair: pair[0]):
        group = list(tied)
        new_hits = sum(y for _, y in group)
        hits += new_hits
        seen += len(group)
        area += new_hits * hits / seen
    assert abs(area / hits - expected_ap) < 1e-9
    for rule in rules:
        cut = float(rule["threshold"])
        selected = [y for probability, y in known if probability >= cut]
        assert abs(2 * sum(selected) / (hits + len(selected)) - float(rule["f1"])) < 1e-9


def generate():
    estimates = {}
    later = {}
    skip = rows(OUT / "skip.csv")
    for family in ("evolvegcn", "roland"):
        metrics = rows(OUT / f"metrics_{family}.csv")
        chosen = [r for r in metrics if r["rule"] == "validation_f1"]
        estimates[family] = [mean(float(r[k]) for r in chosen) for k in ("ap", "f1")]
        curves = rows(OUT / f"extended_{family}.csv")
        later[family] = 0
        for fit in chosen:
            seed = fit["seed"]
            verify(family, seed, float(fit["ap"]), [r for r in metrics if r["seed"] == seed])
            trace = [r for r in curves if r["seed"] == seed]
            assert float(trace[-1]["mean_snapshot_train_bce"]) < float(trace[0]["mean_snapshot_train_bce"])
            peak = max(trace, key=lambda r: float(r["validation_ap"]))
            later[family] += int(peak["epoch"]) > 30
    for r in skip:
        verify("evolvegcn_skip", r["seed"], float(r["ap"]), [])
    published = rows(OUT / "published.csv")[0]["value"]
    eap, ef = estimates["evolvegcn"]
    rap, rf = estimates["roland"]
    skip_mean = mean(float(r["ap"]) for r in skip)
    text = (r"\paragraph{Check on the Weber split.} "
            r"We selected width, epoch and a decision threshold using the earlier validation block. "
            r"We then refit each model through the end of that block and scored the same test transactions. "
            f"EvolveGCN-H reached pooled AP {eap:.3f} and illicit F1 {ef:.3f}. "
            f"ROLAND-GRU reached AP {rap:.3f} and illicit F1 {rf:.3f}. "
            f"Weber et al. reported illicit F1 {published} for EvolveGCN and gave no ROLAND result "
            r"\cite{weber}. Our node classifiers use local inputs and an unweighted loss. "
            "Matching the dates alone does not reproduce their training setup.\n\n"
            "Training loss fell in every extended run. Validation AP peaked beyond the refit search limit "
            f"for {later['evolvegcn']} EvolveGCN-H seeds and {later['roland']} ROLAND-GRU seeds. "
            "The curves establish learning but leave convergence at the selected epoch uncertain. "
            f"In a post hoc check, passing local features directly to the EvolveGCN-H readout raised mean AP "
            f"from {eap:.3f} to {skip_mean:.3f}. Loss of local information during aggregation is one "
            "plausible explanation for the weak ranking. ROLAND also lacks recurring transaction identities here.\n")
    (ROOT / "paper/generated/weber.tex").write_text(text)


if __name__ == "__main__":
    generate()
