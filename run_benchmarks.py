"""Run the registered model/benchmark pairs and collect their scores."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from src.config import ROOT, read_json, write_json


def run_job(job, plan, folder):
    model_id = job["model_id"]
    benchmark = job["benchmark"]
    dataset = plan["datasets"][benchmark]
    labels = ROOT / dataset["ground_truth"]
    # The GT index defines exactly which RGB images enter this benchmark.
    sample_ids = [
        json.loads(line)["sample_id"] for line in labels.read_text().splitlines()
    ]
    (folder / "images.txt").write_text("\n".join(sample_ids) + "\n")
    predictions = folder / "results" / "predictions.jsonl"
    inference = dict(
        model_id=model_id,
        model_path=job.get("model_path", f"assets/models/{model_id}"),
        runtime=plan["runtime"],
        output={"predictions": str(predictions)},
        input={
            "image_dir": dataset["image_dir"],
            "image_list": str(folder / "images.txt"),
        },
    )
    evaluation = dict(
        task="depth_estimation",
        benchmark=benchmark,
        predictions=str(predictions),
        ground_truth=str(labels),
        metrics=plan["metrics"],
        output=str(folder / "metrics.json"),
    )
    for entry, config in (("run_inference", inference), ("evaluate", evaluation)):
        path = folder / f"{entry}.json"
        write_json(path, config)
        subprocess.run(
            [sys.executable, str(ROOT / f"{entry}.py"), "--config", str(path)],
            check=True,
        )
    return read_json(folder / "metrics.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    plan = read_json(args.config)
    root = ROOT / plan["output"]
    root.mkdir(parents=True, exist_ok=False)
    records = []
    for job in plan["jobs"]:
        folder = root / job["model_id"] / job["benchmark"]
        folder.mkdir(parents=True)
        record = dict(model_id=job["model_id"], benchmark=job["benchmark"])
        try:
            record.update(run_job(job, plan, folder), status="completed")
        except (OSError, subprocess.CalledProcessError) as error:
            record.update(status="failed", error=str(error))
        records.append(record)
        write_json(root / "summary.json", records)
    return int(any(row["status"] == "failed" for row in records))


if __name__ == "__main__":
    sys.exit(main())
