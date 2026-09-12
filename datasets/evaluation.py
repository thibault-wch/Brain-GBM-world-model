"""Account for skipped pairs in the main process, including multi-worker loading."""
import csv
import json
from pathlib import Path


def evaluated_batches(loader, output_dir):
    if loader.batch_size != 1:
        raise ValueError("Inference requires batch_size=1")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fields = ("index", "site", "patient_id", "t1_time_id", "t2_time_id", "error")
    evaluated = skipped = 0
    patients = set()
    with (output / "failed_cases.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for batch in loader:
            if "load_failure" in batch:
                writer.writerow(batch["load_failure"][0])
                stream.flush()
                skipped += 1
                continue
            yield batch
            patients.add((batch["site"][0], batch["pid"][0]))
            evaluated += 1
    summary = dict(total_pairs=len(loader.dataset), evaluated_pairs=evaluated,
                   skipped_pairs=skipped, evaluated_patients=len(patients))
    (output / "evaluation_counts.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Evaluation counts", summary)
    if evaluated + skipped != len(loader.dataset):
        raise RuntimeError("Evaluation did not cover the full dataset")
    if not evaluated:
        raise RuntimeError("No valid cases. Check the dataset paths and failed_cases.csv")
