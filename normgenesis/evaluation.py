"""Public-context training export, held-out probes, and paired cluster uncertainty."""
import csv
import json
import math
import random
import statistics
from pathlib import Path
from .backend import Backend, canonical
from .core import ACT, actor_payload, connect, events, require, validate_turn


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(canonical(row) + "\n")


def export_dataset(run_dir, dest, view="full", allow_mock=False):
    require(view in {"full", "no_history"}, "Unknown export view")
    rows = []
    for e in events(run_dir):
        require(not e["synthetic_fixture"] or allow_mock, "Mock export requires --allow-mock; never train a research model on fixtures")
        for i, t in enumerate(e["turns"]):
            state = e["before"][t["speaker"]]
            history = state["memory"] if view == "full" else []
            public = {"context": e["scenario"]["context"], "speaker": t["speaker"],
                      "relationship": e["scenario"]["relationship"], "history": history,
                      "conversation": e["turns"][:i]}
            # Strip latent action/end annotations from all public observations.
            public["conversation"] = [{k: x[k] for k in ("speaker", "utterance")} for x in public["conversation"]]
            public["history"] = [{"turns": [{k: x[k] for k in ("speaker", "utterance")} for x in h["turns"]]} for h in history]
            rows.append({"id": t["id"], "country": e["country"], "family": e["scenario"]["family"],
                         "split": e["split"], "condition": e["condition"], "view": view,
                         "synthetic_fixture": e["synthetic_fixture"],
                         "messages": [{"role": "system", "content": "Continue naturally as the specified speaker. Preserve legitimate disagreement; do not invent demographic stereotypes."},
                                      {"role": "user", "content": canonical(public)},
                                      {"role": "assistant", "content": t["utterance"]}]})
    write_jsonl(dest, rows)
    return {"examples": len(rows), "path": str(dest)}


def probes(run_dir, dest, allow_mock=False):
    db = connect(Path(run_dir) / "run.sqlite")
    try:
        c = json.loads(db.execute("SELECT value FROM meta WHERE key='manifest'").fetchone()[0])["config"]
        require(c["backend"] != "mock" or allow_mock, "Mock probes require --allow-mock")
        backend = Backend(c, db)
        rows = []
        for e in events(run_dir):
            for aid in e["participants"]:
                for branch in ("pre", "post", "state_only", "history_only"):
                    import copy
                    states = copy.deepcopy(e["before"] if branch in {"pre", "history_only"} else e["after"])
                    if branch == "state_only":
                        states[aid]["memory"] = copy.deepcopy(e["before"][aid]["memory"])
                    if branch == "history_only":
                        states[aid]["memory"] = copy.deepcopy(e["after"][aid]["memory"])
                    p = actor_payload(e, aid, states, [], c)
                    p["context"] = e["scenario"]["probe"]
                    p["branch"] = branch
                    result = backend.call("probe", p, ACT)
                    validate_turn(result)
                    rows.append({"id": f'{e["id"]}:{aid}:{branch}', "event_id": e["id"],
                                 "country": e["country"], "family": e["scenario"]["family"],
                                 "branch": branch, "context": p["context"], "response": result["utterance"],
                                 "synthetic_fixture": e["synthetic_fixture"]})
        write_jsonl(dest, rows)
        return {"probes": len(rows), "path": str(dest)}
    finally:
        db.close()


def summarize(run_dir):
    es = events(run_dir)
    changes = [abs(t["new"] - t["old"]) for e in es for t in e["transitions"]]
    return {"events": len(es), "turns": sum(len(e["turns"]) for e in es),
            "mean_abs_state_change": statistics.mean(changes) if changes else None,
            "fixture": any(e["synthetic_fixture"] for e in es),
            "interpretation": "Engineering diagnostics only. State change is not human validity or dialogue utility."}


def paired_report(path, seed=42, repetitions=2000):
    """Rows are paired human win/tie/loss scores, nested within independent test families."""
    groups, ids = {}, set()
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            require(r["item_id"] not in ids, "Duplicate item: aggregate raters before inference")
            ids.add(r["item_id"])
            require(r["country"] and r["cluster_id"], "Country and independent cluster required")
            score = float(r["score"])
            require(math.isfinite(score) and score in {0, .5, 1}, "score must be 0, 0.5, or 1")
            groups.setdefault(r["country"], {}).setdefault(r["cluster_id"], []).append(score)
    require(bool(groups), "No evaluations")
    rng = random.Random(seed)
    def statistic(g):
        return statistics.mean(statistics.mean(statistics.mean(v) for v in clusters.values()) for clusters in g.values())
    estimates = []
    for _ in range(repetitions):
        country_scores = []
        for clusters in groups.values():
            vals = list(clusters.values())
            sampled = rng.choices(vals, k=len(vals))
            country_scores.append(statistics.mean(statistics.mean(v) for v in sampled))
        estimates.append(statistics.mean(country_scores))
    estimates.sort()
    counts = {k: len(v) for k, v in groups.items()}
    return {"estimand": "country-macro, family-macro paired win rate (tie=0.5)",
            "win_rate": statistic(groups), "ci95": [estimates[int(.025*repetitions)], estimates[int(.975*repetitions)]],
            "independent_clusters": counts, "items": len(ids), "seed": seed,
            "warning": "Small-cluster intervals are unreliable" if min(counts.values()) < 20 else None}
