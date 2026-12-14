"""Sequential IBM protein runs selected from a commented Python literal list."""
import ast
from copy import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import re

from .runtime import json_write


def load_proteins(path):
    path = Path(path)
    try:
        tree = ast.parse(path.read_text(), filename=str(path))
    except (OSError, SyntaxError) as exc:
        raise ValueError(f"Cannot read protein list {path}: {type(exc).__name__}") from None
    if (len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assign)
            or len(tree.body[0].targets) != 1
            or not isinstance(tree.body[0].targets[0], ast.Name)
            or tree.body[0].targets[0].id != "PROTEINS"):
        raise ValueError("Protein list must contain only PROTEINS = [(sequence, protein_id), ...]")
    try:
        entries = ast.literal_eval(tree.body[0].value)
    except (ValueError, TypeError):
        raise ValueError("Protein entries must be literal pairs; expressions are not executed") from None
    if not isinstance(entries, (list, tuple)) or not entries:
        raise ValueError("No proteins enabled: uncomment at least one entry in the protein list")
    proteins, seen = [], set()
    for entry in entries:
        if (not isinstance(entry, (list, tuple)) or len(entry) != 2
                or any(not isinstance(value, str) for value in entry)):
            raise ValueError("Each protein entry must be (sequence, protein_id)")
        sequence, protein_id = entry
        sequence = sequence.strip().upper()
        if not sequence or set(sequence) - set("ACDEFGHIKLMNPQRSTVWY"):
            raise ValueError("Protein list contains an empty or invalid amino-acid sequence")
        if (not re.fullmatch(r"[A-Za-z0-9_.-]+", protein_id)
                or protein_id in (".", "..") or protein_id in seen):
            raise ValueError("Protein IDs must be unique, simple filename components")
        seen.add(protein_id)
        proteins.append((sequence, protein_id))
    return proteins


def submitted_jobs(output):
    """Count unique submissions, not repeated status records for the same job."""
    jobs = set()
    for path in Path(output).glob("*/jobs.jsonl"):
        for line in path.read_text().splitlines():
            record = json.loads(line)
            if record.get("job_id"):
                jobs.add(record["job_id"])
    return len(jobs)


def run_batch(args, run_one):
    proteins = load_proteins(args.protein_list)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = args.output or Path("Result/ibm_runtime") / f"batch_{stamp}"
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Batch output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    manifest = dict(algorithm=args.algorithm, dry_run=args.dry_run,
                    source=str(args.protein_list), status="running",
                    proteins=[dict(sequence=s, protein_id=p, status="pending")
                              for s, p in proteins])
    manifest_path = output / "batch_summary.json"
    json_write(manifest_path, manifest)
    used_jobs = 0
    print(f"Selected {len(proteins)} protein(s); batch output: {output.resolve()}")
    for index, record in enumerate(manifest["proteins"], 1):
        current = copy(args)
        current.sequence, current.protein_id = record["sequence"], record["protein_id"]
        current.protein_list = None
        current.output = output / current.protein_id
        if args.max_jobs is not None:
            current.max_jobs = args.max_jobs - used_jobs
        record.update(status="running", output=str(current.output.resolve()))
        json_write(manifest_path, manifest)
        print(f"\nProtein {index}/{len(proteins)}: {current.protein_id} ({current.sequence})")
        try:
            if current.max_jobs is not None and current.max_jobs <= 0:
                raise RuntimeError("Batch --max-jobs budget exhausted; no further jobs submitted")
            run_one(current)
        except BaseException as exc:
            record.update(status="interrupted", error_type=type(exc).__name__)
            manifest["status"] = "interrupted"
            raise
        else:
            record["status"] = "compiled" if args.dry_run else "completed"
        finally:
            record["runtime_jobs"] = submitted_jobs(current.output)
            used_jobs += record["runtime_jobs"]
            manifest["runtime_jobs"] = used_jobs
            json_write(manifest_path, manifest)
    manifest["status"] = "compiled" if args.dry_run else "completed"
    json_write(manifest_path, manifest)
    print(f"Batch {manifest['status']}: {len(proteins)} protein(s), {used_jobs} Runtime jobs")
    return output
