"""Crash-safe rolling checkpoints for the CUDA-Q VQE drivers.

The optimizer checkpoint is replaced atomically, so a killed process leaves
either the previous complete checkpoint or the new complete checkpoint.  A
separate completion marker is created by Main.py only after all result files
and derived structures have been written.
"""

from __future__ import annotations
from campaign_optimizer import optimizer_name as campaign_optimizer_name, protocol_name

import json
import os
import re
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np


CHECKPOINT_VERSION = 1


def _jsonable(value: Any) -> Any:
    """Convert NumPy/container values to data accepted by json.dumps()."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(_jsonable(payload), handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


class CheckpointManager:
    """Manage one protein/strategy checkpoint and optional child namespaces."""

    def __init__(
        self,
        strategy_root: str | os.PathLike[str],
        metadata: Mapping[str, Any] | None = None,
        namespace: str | None = None,
    ) -> None:
        self.strategy_root = Path(strategy_root)
        self.metadata = dict(metadata or {})
        self.metadata.update(optimizer=campaign_optimizer_name(), campaign=protocol_name())
        self.namespace = self._clean_namespace(namespace)
        suffix = f".{self.namespace}" if self.namespace else ""
        self.checkpoint_path = self.strategy_root / f"checkpoint_latest{suffix}.npz"
        self.completion_path = self.strategy_root / "COMPLETED.json"
        self._lock = threading.Lock()

    @staticmethod
    def _clean_namespace(namespace: str | None) -> str:
        if not namespace:
            return ""
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(namespace)).strip("._")

    def child(self, namespace: str, metadata: Mapping[str, Any] | None = None) -> "CheckpointManager":
        clean = self._clean_namespace(namespace)
        combined = f"{self.namespace}.{clean}" if self.namespace else clean
        child_metadata = dict(self.metadata)
        child_metadata.update(metadata or {})
        child_metadata["checkpoint_namespace"] = combined
        return CheckpointManager(self.strategy_root, child_metadata, combined)

    def update_metadata(self, **metadata: Any) -> None:
        self.metadata.update(metadata)

    def _metadata_matches(self, saved: Mapping[str, Any]) -> bool:
        # Expected metadata is treated as a required subset, allowing newer
        # code to add descriptive fields without invalidating old completions.
        for key, expected in self.metadata.items():
            if key in saved and _jsonable(saved[key]) != _jsonable(expected):
                print(
                    f"[checkpoint] Ignoring incompatible {self.checkpoint_path}: "
                    f"metadata {key!r} is {saved[key]!r}, expected {expected!r}"
                )
                return False
        return True

    def load(self) -> dict[str, Any] | None:
        if not self.checkpoint_path.is_file():
            return None
        try:
            with np.load(self.checkpoint_path, allow_pickle=False) as archive:
                version = int(np.asarray(archive["version"]).reshape(-1)[0])
                if version != CHECKPOINT_VERSION:
                    print(
                        f"[checkpoint] Ignoring {self.checkpoint_path}: version "
                        f"{version} != {CHECKPOINT_VERSION}"
                    )
                    return None
                metadata = json.loads(str(np.asarray(archive["metadata_json"]).item()))
                if not self._metadata_matches(metadata):
                    return None
                state = json.loads(str(np.asarray(archive["state_json"]).item()))
                return {
                    "params": np.asarray(archive["params"], dtype=float).reshape(-1),
                    "best_params": np.asarray(archive["best_params"], dtype=float).reshape(-1),
                    "energy_history": np.asarray(archive["energy_history"], dtype=float).reshape(-1).tolist(),
                    "energy": float(np.asarray(archive["energy"]).reshape(-1)[0]),
                    "iteration": int(np.asarray(archive["iteration"]).reshape(-1)[0]),
                    "state": state,
                    "metadata": metadata,
                }
        except Exception as exc:
            print(f"[checkpoint] Ignoring unreadable {self.checkpoint_path}: {exc}")
            return None

    def save(
        self,
        params,
        *,
        energy: float = float("nan"),
        best_params=None,
        iteration: int = 0,
        state: Mapping[str, Any] | None = None,
        energy_history=None,
    ) -> None:
        """Atomically replace the rolling optimizer checkpoint."""
        params_array = np.asarray(params if params is not None else [], dtype=float).reshape(-1)
        best_array = np.asarray(
            best_params if best_params is not None else params_array, dtype=float
        ).reshape(-1)
        history_array = np.asarray(
            energy_history if energy_history is not None else [], dtype=float
        ).reshape(-1)
        payload_metadata = dict(self.metadata)
        payload_metadata.update(
            {
                "checkpoint_version": CHECKPOINT_VERSION,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        self.strategy_root.mkdir(parents=True, exist_ok=True)

        with self._lock:
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{self.checkpoint_path.name}.", suffix=".tmp", dir=self.strategy_root
            )
            try:
                with os.fdopen(fd, "wb") as handle:
                    np.savez_compressed(
                        handle,
                        version=np.asarray([CHECKPOINT_VERSION], dtype=np.int64),
                        params=params_array,
                        best_params=best_array,
                        energy_history=history_array,
                        energy=np.asarray([float(energy)], dtype=float),
                        iteration=np.asarray([int(iteration)], dtype=np.int64),
                        state_json=np.asarray(json.dumps(_jsonable(dict(state or {})))),
                        metadata_json=np.asarray(json.dumps(_jsonable(payload_metadata))),
                    )
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp_name, self.checkpoint_path)
            except BaseException:
                try:
                    os.unlink(tmp_name)
                except FileNotFoundError:
                    pass
                raise

    def is_completed(self) -> bool:
        if self.namespace or not self.completion_path.is_file():
            return False
        try:
            with self.completion_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            return (
                int(payload.get("checkpoint_version", -1)) == CHECKPOINT_VERSION
                and self._metadata_matches(payload.get("metadata", {}))
            )
        except Exception as exc:
            print(f"[checkpoint] Ignoring unreadable {self.completion_path}: {exc}")
            return False

    def mark_completed(self, details: Mapping[str, Any] | None = None) -> None:
        if self.namespace:
            raise ValueError("Only the root checkpoint manager can mark a run completed")
        payload = {
            "checkpoint_version": CHECKPOINT_VERSION,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "metadata": dict(self.metadata),
            "details": dict(details or {}),
        }
        _atomic_json(self.completion_path, payload)
        self.clear(remove_children=True)

    def clear(self, remove_children: bool = False) -> None:
        paths = [self.checkpoint_path]
        if remove_children and not self.namespace and self.strategy_root.is_dir():
            paths.extend(self.strategy_root.glob("checkpoint_latest.*.npz"))
        for path in paths:
            try:
                path.unlink()
            except FileNotFoundError:
                pass


__all__ = ["CheckpointManager", "CHECKPOINT_VERSION"]
