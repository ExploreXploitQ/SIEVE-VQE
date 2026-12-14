"""Display existing IBM progress files. No credentials, IBM calls, or job changes."""
import argparse
from collections import deque
import json
from pathlib import Path
import time


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def latest_run(root):
    candidates = []
    for directory in root.iterdir():
        if not directory.is_dir():
            continue
        batch = read_json(directory / "batch_summary.json")
        plan = read_json(directory / "plan.json")
        if batch and not batch.get("dry_run", False):
            candidates.append(directory)
        elif plan and not plan.get("config", {}).get("dry_run", False):
            candidates.append(directory)
    if not candidates:
        raise ValueError("No hardware/optimization run found; compile-only runs are excluded")
    return max(candidates, key=lambda path: path.name.rsplit("_", 2)[-2:])


class Progress:
    def __init__(self, directory):
        self.directory = directory
        self.offsets = {}
        self.best = {}

    def records(self, path):
        with path.open() as handle:
            offset = self.offsets.get(path, 0)
            if path.stat().st_size < offset:
                offset = 0
            handle.seek(offset)
            while True:
                start = handle.tell()
                line = handle.readline()
                if not line or not line.endswith("\n"):
                    self.offsets[path] = start
                    return
                self.offsets[path] = handle.tell()
                try:
                    yield json.loads(line)
                except ValueError:
                    continue

    def messages(self):
        # Each stream is read incrementally; partially written lines wait for the
        # next poll. The optimizer's files are never modified.
        for name in ("energy_evaluations.jsonl", "iterations.jsonl", "jobs.jsonl"):
            for path in sorted(self.directory.rglob(name)):
                protein = path.parent.parent.name
                pattern = path.parent.name
                for row in self.records(path):
                    block = row.get("block")
                    label = f"{protein}/{pattern} | block {block + 1 if isinstance(block, int) else '?'}"
                    if name == "energy_evaluations.jsonl":
                        values = row.get("values", [])
                        if row.get("phase") != "objective" or not values:
                            continue
                        energy = float(values[0])
                        key = (path, block)
                        self.best[key] = min(self.best.get(key, float("inf")), energy)
                        yield (f"{label} | evaluation {row['evaluation']} | "
                               f"E={energy:.6f} | best={self.best[key]:.6f} | "
                               f"time={row.get('duration_s', 0):.2f}s")
                    elif name == "iterations.jsonl":
                        energy = row.get("energy")
                        value = f"{energy:.6f}" if energy is not None else "n/a"
                        yield (f"{label} | accepted iteration {row.get('iteration', '?')} | "
                               f"E={value} | {row.get('status', row.get('phase', ''))} | "
                               f"time={row.get('duration_s', 0):.2f}s")
                    elif row.get("status") in ("submitted", "completed", "interrupted_or_failed"):
                        yield f"{label} | job {row.get('job_id', '?')} | {row['status']}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="Run/batch directory; defaults to latest non-dry run")
    parser.add_argument("--once", action="store_true", help="Show current progress and exit")
    parser.add_argument("--last", type=int, default=10, help="Recent records shown initially per stream")
    parser.add_argument("--interval", type=float, default=2.0)
    args = parser.parse_args()
    if args.last < 1 or args.interval <= 0:
        parser.error("--last and --interval must be positive")
    root = Path(__file__).resolve().parent / "VQE_Docking/Result/ibm_runtime"
    try:
        directory = args.directory.resolve() if args.directory else latest_run(root)
        if not directory.is_dir():
            raise ValueError("Run directory does not exist")
        print(f"Monitoring: {directory}")
        print("Energies are block-local. Evaluations include trial points; accepted iterations are separate.")
        print("Ctrl+C stops only this monitor; the optimizer and IBM jobs continue.\n")
        progress = Progress(directory)
        # Keep recent energies, iterations and submissions separately so a long
        # submission history cannot hide the energy values on initial display.
        recent = {kind: deque(maxlen=args.last) for kind in ("evaluation", "iteration", "job")}
        for message in progress.messages():
            kind = "iteration" if "accepted iteration" in message else ("evaluation" if "| evaluation " in message else "job")
            recent[kind].append(message)
        for kind in recent:
            for message in recent[kind]:
                print(message)
        last_status = None
        while True:
            manifest = read_json(directory / "batch_summary.json")
            if manifest:
                status = manifest.get("status")
                if status != last_status:
                    print(f"Batch status: {status}")
                    last_status = status
            if args.once:
                return
            for message in progress.messages():
                print(message)
            if last_status in ("completed", "interrupted"):
                return
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nMonitor stopped. Optimizer and IBM jobs were not changed.")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
