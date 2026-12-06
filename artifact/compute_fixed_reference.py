"""Fixed forecasting reference: MSE of the last-value forecaster on the source validation block (a constant per config)."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np, yaml
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from dynabench.timeseries import load_series, make_windows

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
cfg = yaml.safe_load(args.config.read_text())
series, manifest = load_series(cfg)
source_end = int(len(series) * float(cfg["source_fraction"]))
mean, std = series[:source_end].mean(0), series[:source_end].std(0) + 1e-6
z = ((series - mean) / std).astype("float32")
x, y = make_windows(z, int(cfg["lookback"]), int(cfg["horizon"]), source_end - int(cfg["validation_rows"]), source_end)
naive = np.repeat(x[:, -1:, :], y.shape[1], axis=1)
mse_naive = float(np.mean((naive - y) ** 2))
mae_naive = float(np.mean(np.abs(naive - y)))
record = {"config": str(args.config), "data_manifest": manifest, "validation_windows": int(len(x)), "mse_naive_source_validation": mse_naive, "mae_naive_source_validation": mae_naive}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(record, indent=2))
print(json.dumps(record))
