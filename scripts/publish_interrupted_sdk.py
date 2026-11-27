"""Preserve and publish a stopped NEXT SDK rehearsal from its saved round audits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zhixun.data import write_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def materialize(study, stage, reason):
    output = stage / "result.json"
    if output.is_file():
        if read(output).get("status") != "interrupted":
            raise ValueError("This rehearsal has a completed result")
        return
    config = read(study / "registration.json")
    audits = [read(path) for path in sorted(stage.glob("r[0-9][0-9]/audit.json"))]
    history = []
    for audit in audits:
        adopted = audit["select"] == "candidate"
        selected = audit["after"] if adopted else audit["before"]
        metrics = {f"selected/{key}": value for key, value in selected.items()
                   if isinstance(value, (int, float)) and not isinstance(value, bool)}
        metrics.update({"decision/adopted": int(adopted), "round/acknowledged": 1,
                        "pytrio/input_tokens": audit["sampler_call"]["input_tokens"],
                        "pytrio/output_tokens": audit["sampler_call"]["output_tokens"]})
        history.append({"step": audit["round"], "metrics": metrics})
    pending = len(audits) + 1
    candidate = stage / f"r{pending:02d}" / "received/experiment.json"
    metrics = {"round/acknowledged": 0, "round/interrupted": 1}
    if candidate.is_file():
        values = read(candidate)["after"]
        metrics.update({f"unselected_candidate/{key}": value for key, value in values.items()
                        if isinstance(value, (int, float)) and not isinstance(value, bool)})
    history.append({"step": pending, "metrics": metrics})
    write_json(output, {"status": "interrupted", "completed_rounds": len(audits),
                        "rounds": audits, "publish_metrics": history,
                        "publish_configuration": {**config, "status": "interrupted",
                                                  "completed_rounds": len(audits), "cause": reason}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", nargs="+", type=Path)
    parser.add_argument("--reason", default="PyTRiO sampling did not return before manual cancellation")
    args = parser.parse_args()
    paths = [path.resolve() for path in args.studies]
    for study in paths:
        if study.parent != ROOT / "artifacts" or not study.name[1:].startswith("-study-sdk-"):
            raise ValueError("A local SDK rehearsal path is required")
        stages = [path for path in study.iterdir() if path.is_dir()]
        if len(stages) != 1:
            raise ValueError("Expected a single rehearsal arm")
        materialize(study, stages[0], args.reason)
    subprocess.run([sys.executable, "-B", "-X", "utf8", str(ROOT / "scripts/publish_enterprise_runs.py"),
                    *(str(path) for path in paths)], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
