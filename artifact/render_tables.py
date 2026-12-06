"""Render the LaTeX tables of an analysis directory into a target folder (from its CSVs; the directory is not modified)."""
import argparse
from pathlib import Path
import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from dynabench.analysis import write_seed_tables, write_tables

parser = argparse.ArgumentParser()
parser.add_argument("--analysis", type=Path, required=True)
parser.add_argument("--coverage", type=Path, default=None)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
metrics = pd.read_csv(args.analysis / "metrics_per_trace.csv")
summaries, compound = {}, {}
for domain in metrics["domain"].unique():
    summaries[domain] = {"methods": pd.read_csv(args.analysis / f"method_summary_{domain}.csv"), "pairs": pd.read_csv(args.analysis / f"pairwise_{domain}.csv"), "rank_agreement": pd.read_csv(args.analysis / f"rank_agreement_{domain}.csv")}
    cp = args.analysis / f"compound_prediction_{domain}.csv"
    if cp.exists():
        compound[domain] = pd.read_csv(cp)
coverage = pd.read_csv(args.coverage / "coverage.csv") if args.coverage else None
write_tables(summaries, compound, coverage, args.output)
for domain in metrics["domain"].unique():
    seed = {"methods": pd.read_csv(args.analysis / f"seed_level_methods_{domain}.csv"),
            "pairs": pd.read_csv(args.analysis / f"seed_level_pairs_{domain}.csv"),
            "rank_agreement": pd.read_csv(args.analysis / f"seed_level_rank_agreement_{domain}.csv")}
    write_seed_tables(seed, domain, args.output)
import shutil
for f in sorted((args.analysis / "tables").glob("*.tex")):
    if not (args.output / f.name).exists() or f.name.startswith("shape_breakdown"):
        shutil.copyfile(f, args.output / f.name)
print("tables written to", args.output)
