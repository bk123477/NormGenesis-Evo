import argparse
import json
from .core import load_config, run
from .metrics import grounding_report, judge_report
from .evaluation import export_dataset, probes, summarize, paired_report


def main():
    p = argparse.ArgumentParser(description="NormGenesis-Evo: audited simulation and data pipeline")
    sub = p.add_subparsers(dest="command", required=True)
    v = sub.add_parser("validate")
    v.add_argument("config")
    r = sub.add_parser("run")
    r.add_argument("config")
    r.add_argument("output")
    for name in ("export", "probe"):
        e = sub.add_parser(name)
        e.add_argument("run_dir")
        e.add_argument("destination")
        e.add_argument("--allow-mock", action="store_true")
        if name == "export":
            e.add_argument("--view", choices=["full", "no_history"], default="full")
    s = sub.add_parser("summarize")
    s.add_argument("run_dir")
    s = sub.add_parser("score")
    s.add_argument("csv")
    for name in ("grounding", "judge-agreement"):
        t = sub.add_parser(name)
        t.add_argument("path")
    a = p.parse_args()
    if a.command == "validate":
        c = load_config(a.config)
        n = len(c["packs"]) * c["rounds"] * c["encounters_per_round"]
        result = {"valid": True, "events": n, "upper_bound_calls": n*(c["max_turns"]+3),
                  "fixture": c["backend"] == "mock"}
    elif a.command == "run":
        result = run(a.config, a.output)
    elif a.command == "export":
        result = export_dataset(a.run_dir, a.destination, a.view, a.allow_mock)
    elif a.command == "probe":
        result = probes(a.run_dir, a.destination, a.allow_mock)
    elif a.command == "summarize":
        result = summarize(a.run_dir)
    elif a.command == "score":
        result = paired_report(a.csv)
    elif a.command == "grounding":
        result = grounding_report(a.path)
    else:
        result = judge_report(a.path)
    print(json.dumps(result, ensure_ascii=False, indent=2))
