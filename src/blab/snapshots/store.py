"""Content-addressed store for the files a Snapshot was solved with (ADR 0006).

Capturing copies every file the project payload refers to (``blab.project.package._asset_fields``) into the
store and replaces its path with a reference ``snapshot-store:<sha256>/<basename>``. Identical content is
stored once; stored files are never overwritten, so regenerating a mesh at the same project path leaves
earlier captures unchanged.
"""

from __future__ import annotations

import copy
import hashlib
import os
import shutil
import stat
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from blab.project.package import _asset_fields

REFERENCE_PREFIX = "snapshot-store:"
_CHUNK = 1 << 20


@dataclass(frozen=True)
class StoredFile:
    sha256: str
    name: str

    @property
    def reference(self) -> str:
        return f"{REFERENCE_PREFIX}{self.sha256}/{self.name}"

    @classmethod
    def parse(cls, value: Any) -> StoredFile | None:
        if not isinstance(value, str) or not value.startswith(REFERENCE_PREFIX):
            return None
        sha256, _, name = value.removeprefix(REFERENCE_PREFIX).partition("/")
        if len(sha256) != 64 or not name or "/" in name or "\\" in name or name in {".", ".."}:
            raise ValueError(f"Invalid snapshot store reference: {value!r}")
        return cls(sha256, name)


@dataclass(frozen=True, eq=False)
class StoredInputs:
    """A project payload whose files are store references; JSON-serialisable."""

    payload: dict[str, Any]

    def files(self) -> frozenset[StoredFile]:
        return frozenset(_stored_files(self.payload))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, StoredInputs) and self.payload == other.payload

    def __hash__(self) -> int:
        return hash(self.files())


#: The project inputs Restore inputs brings back; symmetry, frequency range, observation planes and other
#: preferences stay as they are in the open project.
RESTORED_INPUT_KEYS = (
    "generator_documents",
    "active_generator_document_id",
    "imported_meshes",
    "physical_system",
    "component_channel_by_id",
    "channel_config_by_name",
)


def restored_project_payload(
    current: dict[str, Any], restored: dict[str, Any], *, channel_config_by_name: dict[str, Any]
) -> dict[str, Any]:
    """``current`` with the restored inputs (``RESTORED_INPUT_KEYS``) taken from ``restored``.

    ``channel_config_by_name`` replaces the captured channel settings: an entry's own channel settings may
    have been edited after its solve started.
    """

    payload = copy.deepcopy(current)
    for key in RESTORED_INPUT_KEYS:
        if key in restored:
            payload[key] = copy.deepcopy(restored[key])
    payload["channel_config_by_name"] = copy.deepcopy(channel_config_by_name)
    return payload


def _stored_files(payload: dict[str, Any]) -> Iterator[StoredFile]:
    for record, keys in _asset_fields(payload):
        for key in keys:
            stored = StoredFile.parse(record.get(key))
            if stored is not None:
                yield stored


class SnapshotStore:
    """Files kept by Snapshots, keyed by content hash, under ``root``."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self._objects = self.root / "objects"
        self._files = self.root / "files"
        self._temporary: tempfile.TemporaryDirectory | None = None

    @classmethod
    def temporary(cls) -> SnapshotStore:
        """A store in a process temp directory, removed by ``close()`` or at exit."""

        directory = tempfile.TemporaryDirectory(prefix="boundary-lab-snapshots-")
        store = cls(directory.name)
        store._temporary = directory
        return store

    def close(self) -> None:
        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None

    # Capture and restore

    def capture_inputs(self, payload: dict[str, Any]) -> StoredInputs:
        """Copy every existing file the payload refers to into the store and refer to it by content."""

        captured = copy.deepcopy(payload)
        for record, keys in _asset_fields(captured):
            for key in keys:
                value = record.get(key)
                if value and StoredFile.parse(value) is None and Path(value).is_file():
                    record[key] = self.add_file(value).reference
        return StoredInputs(captured)

    def materialize(self, inputs: StoredInputs) -> dict[str, Any]:
        """The captured payload with references replaced by paths of stored files with their original names."""

        payload = copy.deepcopy(inputs.payload)
        for record, keys in _asset_fields(payload):
            for key in keys:
                stored = StoredFile.parse(record.get(key))
                if stored is not None:
                    record[key] = str(self.path(stored))
        return payload

    def restore(self, inputs: StoredInputs, directory: str | Path) -> dict[str, Any]:
        """The captured payload with references replaced by writable copies of the stored files in ``directory``.

        Unlike :meth:`materialize`, nothing refers into the store, so regenerating or repairing a restored mesh
        in place can never change a Snapshot's content. Each stored file is copied once, under its own name.
        """

        directory = Path(directory)
        payload = copy.deepcopy(inputs.payload)
        copies: dict[StoredFile, Path] = {}
        for record, keys in _asset_fields(payload):
            for key in keys:
                stored = StoredFile.parse(record.get(key))
                if stored is None:
                    continue
                if stored not in copies:
                    target = directory / stored.sha256[:16] / stored.name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(self.object_path(stored.sha256), target)
                    copies[stored] = target
                record[key] = str(copies[stored])
        return payload

    # Files

    def add_file(self, path: str | Path) -> StoredFile:
        with Path(path).open("rb") as stream:
            return self.add_stream(stream, Path(path).name)

    def add_stream(self, stream: BinaryIO, name: str, *, expected_sha256: str | None = None) -> StoredFile:
        """Store a stream's content; with ``expected_sha256`` content of another hash is refused, not stored."""
        self._objects.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        with tempfile.NamedTemporaryFile(dir=self._objects, prefix=".incoming-", delete=False) as output:
            temporary = Path(output.name)
        try:
            with temporary.open("wb") as output:
                while chunk := stream.read(_CHUNK):
                    digest.update(chunk)
                    output.write(chunk)
            stored = StoredFile(digest.hexdigest(), Path(name).name)
            if expected_sha256 is not None and stored.sha256 != expected_sha256:
                raise ValueError(f"Snapshot file {stored.name!r} does not match its hash.")
            target = self._object(stored.sha256)
            if not target.exists():
                os.replace(temporary, target)
                os.chmod(target, stat.S_IREAD)
        finally:
            temporary.unlink(missing_ok=True)
        return stored

    def has(self, sha256: str) -> bool:
        return self._object(sha256).is_file()

    def stored_hashes(self) -> frozenset[str]:
        if not self._objects.is_dir():
            return frozenset()
        return frozenset(path.name for path in self._objects.iterdir() if len(path.name) == 64)

    def object_path(self, sha256: str) -> Path:
        """The stored content of one hash (read-only)."""

        target = self._object(sha256)
        if not target.is_file():
            raise FileNotFoundError(f"Snapshot store has no file {sha256}.")
        return target

    def path(self, stored: StoredFile) -> Path:
        """A read-only path to the stored content under its original file name."""

        source = self.object_path(stored.sha256)
        target = self._files / stored.sha256 / stored.name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source, target)
            except OSError:
                shutil.copyfile(source, target)
                os.chmod(target, stat.S_IREAD)
        return target

    def _object(self, sha256: str) -> Path:
        return self._objects / sha256
