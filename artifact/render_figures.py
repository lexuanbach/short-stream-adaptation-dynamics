"""Re-render manuscript figures from a derived analysis directory without touching that directory."""
import argparse, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from dynabench.analysis import collect_traces, make_figures

parser = argparse.ArgumentParser()
parser.add_argument("--analysis", type=Path, required=True)
parser.add_argument("--results", type=Path, nargs="+", required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
traces, _ = collect_traces(args.results)
metrics = pd.read_csv(args.analysis / "metrics_per_trace.csv")
summaries = {}
for domain in metrics["domain"].unique():
    summaries[domain] = {
        "methods": pd.read_csv(args.analysis / f"method_summary_{domain}.csv"),
        "pairs": pd.read_csv(args.analysis / f"pairwise_{domain}.csv"),
        "rank_agreement": pd.read_csv(args.analysis / f"rank_agreement_{domain}.csv"),
    }
make_figures(traces, metrics, summaries, args.output)
print("figures written to", args.output)
