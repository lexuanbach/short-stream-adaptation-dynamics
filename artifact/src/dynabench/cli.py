"""Command-line entry points: prepare, run, analyze, validate-ci, verify."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from . import common
from .common import canonical_hash, environment_record, file_sha256, scenario_grid, scenario_id, select_device, set_seed

PACKAGE = Path(__file__).resolve().parent


def _load_config(path: Path) -> dict[str, Any]:
    with Path(path).open() as handle:
        return yaml.safe_load(handle)


def _snapshot_code(output: Path) -> dict[str, str]:
    code = output / "executed_code"
    code.mkdir(parents=True, exist_ok=True)
    digests = {}
    for module in sorted(PACKAGE.glob("*.py")):
        target = code / module.name
        shutil.copyfile(module, target)
        digests[module.name] = file_sha256(target)
    return digests


def _write_provenance(output: Path, config_path: Path, config: dict[str, Any], extra: dict[str, Any] | None = None) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "resolved_config.yaml").write_text(yaml.safe_dump(config, sort_keys=True))
    source = {
        "code_sha256": _snapshot_code(output),
        "config_file_sha256": file_sha256(config_path),
        "canonical_config_hash": canonical_hash(config),
    }
    if extra:
        source.update(extra)
    (output / "execution_source.json").write_text(json.dumps(source, indent=2))
    (output / "environment.json").write_text(json.dumps(environment_record(), indent=2))


# --------------------------------------------------------------------------- prepare
def prepare(config_path: Path, output: Path) -> None:
    import torch

    config = _load_config(config_path)
    if output.exists() and (output / "source_model.pt").exists():
        raise SystemExit(f"Refusing to overwrite prepared source model in {output}")
    device = select_device(str(config["device"]))
    set_seed(int(config["seed"]))
    if config["domain"] == "vision":
        from .vision import load_vision_data, train_source

        train, test, model, manifest = load_vision_data(config)
        model = train_source(model, train, config, device)
        rng = __import__("numpy").random.default_rng(int(config["seed"]))
        permutation = rng.permutation(len(test))
        probe_idx = permutation[: int(config["probe_examples"])]
        pool_idx = permutation[int(config["probe_examples"]) :]
        payload = {"model_state": model.state_dict(), "probe_indices": probe_idx, "pool_indices": pool_idx}
    elif config["domain"] == "forecasting":
        from .timeseries import prepare_forecasting

        bundle = prepare_forecasting(config, device)
        manifest = bundle.pop("manifest")
        payload = {"model_state": bundle["model"].state_dict(), **{k: v for k, v in bundle.items() if k != "model"}}
    else:
        raise ValueError(f"Unknown domain: {config['domain']}")
    output.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output / "source_model.pt")
    _write_provenance(output, config_path, config, {"data_manifest": manifest, "source_model_sha256": file_sha256(output / "source_model.pt")})
    print(json.dumps({"prepared": str(output), "source_model_sha256": file_sha256(output / "source_model.pt")}))


# --------------------------------------------------------------------------- run
def run(config_path: Path, output: Path, shard: str | None) -> None:
    import torch

    config = _load_config(config_path)
    checkpoint = output / "source_model.pt"
    if not checkpoint.exists():
        raise SystemExit(f"Run `dynabench prepare` first: missing {checkpoint}")
    seeds = list(config["seeds"])
    shard_index, shard_count = 0, 1
    if shard:
        shard_index, shard_count = (int(v) for v in shard.split("/"))
        seeds = seeds[shard_index::shard_count]
    target = output / f"shard-{shard_index}" if shard else output
    if (target / "run_ledger.csv").exists():
        raise SystemExit(f"Refusing to overwrite registered ledger in {target}")
    traces_dir = target / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    extra = {"source_model_sha256": file_sha256(checkpoint), "shard": shard or "0/1", "seeds": seeds}
    if (target / "execution_source.json").exists():  # keep prepare's data manifest when run shares the directory
        previous = json.loads((target / "execution_source.json").read_text())
        extra = {**{k: v for k, v in previous.items() if k in ("data_manifest",)}, **extra}
    _write_provenance(target, config_path, config, extra)
    device = select_device(str(config["device"]))
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    scenarios = scenario_grid(config)
    ledger_rows = []
    if config["domain"] == "vision":
        from torch.utils.data import TensorDataset

        from .vision import load_vision_data, run_vision_stream

        _, test, model, _ = load_vision_data(config)
        model.load_state_dict(payload["model_state"])
        model.eval()
        x, y = test.tensors
        probe = TensorDataset(x[payload["probe_indices"]], y[payload["probe_indices"]])
        pool = TensorDataset(x[payload["pool_indices"]], y[payload["pool_indices"]])
        for seed in seeds:
            for scenario in scenarios:
                for policy in config["policies"]:
                    trace = run_vision_stream(model, pool, probe, policy, scenario, int(seed), config, device)
                    name = f"{scenario_id(int(seed), scenario)}-{policy}.csv"
                    trace.to_csv(traces_dir / name, index=False)
                    ledger_rows.append({"trace_file": name, "trace_sha256": file_sha256(traces_dir / name), "rows": len(trace)})
                    print(f"[vision] {name} mean_perf={trace['performance'].mean():.3f}", flush=True)
    elif config["domain"] == "forecasting":
        from .timeseries import ForecastMLP, run_forecast_stream

        channels = payload["probe_x"].shape[-1]
        model = ForecastMLP(channels, int(config["lookback"]), int(config["horizon"]), int(config["hidden"]))
        model.load_state_dict(payload["model_state"])
        model.eval()
        bundle = {"model": model, **{k: v for k, v in payload.items() if k != "model_state"}}
        for seed in seeds:
            for scenario in scenarios:
                for policy in config["policies"]:
                    trace = run_forecast_stream(bundle, policy, scenario, int(seed), config, device)
                    name = f"{scenario_id(int(seed), scenario)}-{policy}.csv"
                    trace.to_csv(traces_dir / name, index=False)
                    ledger_rows.append({"trace_file": name, "trace_sha256": file_sha256(traces_dir / name), "rows": len(trace)})
                    print(f"[forecasting] {name} mean_perf={trace['performance'].mean():.3f}", flush=True)
    else:
        raise ValueError(f"Unknown domain: {config['domain']}")
    pd.DataFrame(ledger_rows).to_csv(target / "run_ledger.csv", index=False)
    print(json.dumps({"completed": str(target), "traces": len(ledger_rows)}))


# --------------------------------------------------------------------------- verify
def verify(result: Path) -> dict[str, Any]:
    report: dict[str, Any] = {"result": str(result), "checks": [], "ok": True}

    def check(name: str, passed: bool, detail: str = "") -> None:
        report["checks"].append({"check": name, "passed": passed, "detail": detail})
        report["ok"] = report["ok"] and passed

    targets = [result] if (result / "run_ledger.csv").exists() else sorted(p for p in result.glob("shard-*") if p.is_dir())
    if not targets and (result / "execution_source.json").exists():
        # ledger-less directory (coverage study or derived analysis): verify the executed code snapshot only
        source = json.loads((result / "execution_source.json").read_text())
        code_ok = all(file_sha256(result / "executed_code" / name) == digest for name, digest in source["code_sha256"].items())
        check("executed_code", code_ok, "ledger-less directory")
        for name in ("coverage.csv", "summary.json", "metrics_per_trace.csv"):
            if (result / name).exists():
                check(f"has_{name}", True)
    elif not (result / "analysis_sources.json").exists():
        check("has_ledgers", bool(targets), f"{len(targets)} ledger directories")
    for target in targets:
        ledger = pd.read_csv(target / "run_ledger.csv")
        mismatched = [row.trace_file for row in ledger.itertuples() if file_sha256(target / "traces" / row.trace_file) != row.trace_sha256]
        check(f"{target.name}:trace_digests", not mismatched, f"{len(ledger)} traces, {len(mismatched)} mismatched")
        source = json.loads((target / "execution_source.json").read_text())
        code_ok = all(file_sha256(target / "executed_code" / name) == digest for name, digest in source["code_sha256"].items())
        check(f"{target.name}:executed_code", code_ok)
        if "source_model_sha256" in source and (result / "source_model.pt").exists():
            check(f"{target.name}:source_model", file_sha256(result / "source_model.pt") == source["source_model_sha256"])
    if (result / "analysis_sources.json").exists():
        sources = json.loads((result / "analysis_sources.json").read_text())
        artifact_root = result.parent.parent

        def resolve_record(path_value: str) -> Path:
            path = Path(path_value)
            return path if path.is_absolute() else artifact_root / path

        trace_records = sources["traces"] if isinstance(sources, dict) else sources
        bad = [s["trace"] for s in trace_records if not resolve_record(s["trace"]).exists() or file_sha256(resolve_record(s["trace"])) != s["sha256"]]
        check("analysis_sources", not bad, f"{len(trace_records)} traces, {len(bad)} changed")
        if isinstance(sources, dict):
            bound = [sources["principal_metrics"], sources["coverage"]]
            bound += [{"path": path, "sha256": digest} for path, digest in sources["configs"].items()]
            changed = [record["path"] for record in bound if not resolve_record(record["path"]).exists() or file_sha256(resolve_record(record["path"])) != record["sha256"]]
            check("analysis_inputs", not changed, f"{len(bound)} files, {len(changed)} changed")
            script_ok = file_sha256(artifact_root / "analyze_fable_closure.py") == sources["analysis_script_sha256"]
            check("analysis_script", script_ok)
    return report


# --------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="dynabench")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", type=Path, required=True)
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--shard", type=str, default=None, help="k/n: run seeds[k::n] into output/shard-k")
    a = sub.add_parser("analyze")
    a.add_argument("--config", type=Path, required=True)
    a.add_argument("--results", type=Path, nargs="+", required=True)
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--coverage", type=Path, default=None)
    c = sub.add_parser("validate-ci")
    c.add_argument("--config", type=Path, required=True)
    c.add_argument("--output", type=Path, required=True)
    v = sub.add_parser("verify")
    v.add_argument("--result", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "prepare":
        prepare(args.config, args.output)
    elif args.command == "run":
        run(args.config, args.output, args.shard)
    elif args.command == "analyze":
        from .analysis import analyze

        config = _load_config(args.config)
        if args.output.exists() and (args.output / "summary.json").exists():
            raise SystemExit(f"Refusing to overwrite existing analysis {args.output}")
        headline = analyze(args.results, config, args.output, args.coverage)
        _write_provenance(args.output, args.config, config)
        print(json.dumps(headline, indent=2, default=float))
    elif args.command == "validate-ci":
        from .civalidation import run_ci_validation

        config = _load_config(args.config)
        if (args.output / "coverage.csv").exists():
            raise SystemExit(f"Refusing to overwrite existing coverage study {args.output}")
        summary = run_ci_validation(config, args.output)
        _write_provenance(args.output, args.config, config)
        print(json.dumps(summary, indent=2))
    elif args.command == "verify":
        report = verify(args.result)
        print(json.dumps(report, indent=2))
        if not report["ok"]:
            sys.exit(1)


if __name__ == "__main__":
    main()
