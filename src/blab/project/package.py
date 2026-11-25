"""ZIP project container with a JSON document, optional results and the Snapshot list.

Version 2 adds ``snapshots.json`` (the Snapshot list), one result session per entry under
``snapshots/<n>/results.json`` and the snapshot store's files as ``store/<sha256>``. Version 1 packages
(``results.json``) load their results as Latest.

Version 3 adds Measurements (ADR 0008): each keeps its source, channel settings and imported files
(``store/<sha256>``) but no result session; its plot data is recomputed on load. Only projects with at least
one Measurement are written as version 3, so older builds refuse them instead of dropping Measurements.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from zipfile import ZIP_DEFLATED, ZipFile

if TYPE_CHECKING:
    # blab.snapshots reads payload files through asset_fields, so it is imported lazily at run time.
    from blab.snapshots import SnapshotList, SnapshotStore

PACKAGE_FORMAT = "boundary-lab-project"
PACKAGE_VERSION = 2
MEASUREMENT_PACKAGE_VERSION = 3
_READABLE_VERSIONS = (1, 2, 3)
_SNAPSHOTS_MEMBER = "snapshots.json"
_CHANNELS_FIELD = "channel_configs"

# Readers return ordinary filesystem paths to existing mesh consumers.
_workspace = None


@dataclass
class ProjectPackage:
    payload: dict[str, Any]
    include_results: bool
    #: ``None`` only from ``read_package``-style reads without results; ``read_project_package`` always fills it.
    snapshots: SnapshotList | None


def asset_fields(project):
    """Yield ``(record, keys)`` for every record of a project payload whose ``keys`` hold file paths."""
    for mesh in project.get("imported_meshes", []):
        yield mesh, ("source_file", "cleaned_file")
    for mesh in (project.get("physical_system") or {}).get("meshes", []):
        yield mesh, ("file",)
    for document in project.get("generator_documents", []):
        artifact = document.get("artifact")
        if artifact:
            yield artifact, ("mesh_path", "cleaned_mesh_path", "reduced_cleaned_mesh_path", "source_path")
            for mesh in artifact.get("meshes", []):
                yield mesh, ("mesh_path",)


def write_package(
    path,
    payload,
    include_results=True,
    session=None,
    *,
    snapshots: SnapshotList | None = None,
    store: SnapshotStore | None = None,
):
    """Write a version-2 package, or version 3 when the saved Snapshot list holds a Measurement.

    With results, ``snapshots`` (a ``SnapshotList`` whose stored inputs live in ``store``) is saved whole;
    without it, ``session`` is saved as Latest with unknown inputs. Without results the Snapshots are still
    saved and only Latest is dropped.
    """

    project = copy.deepcopy(payload)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if include_results and snapshots is None and session is not None:
        snapshots = _latest_only(session, payload)
    if not include_results and snapshots is not None:
        snapshots = snapshots.without_latest()
    version = PACKAGE_VERSION
    if snapshots is not None and any(entry.is_measurement for entry in snapshots.entries_in_list_order()):
        version = MEASUREMENT_PACKAGE_VERSION
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with ZipFile(temporary, "w", ZIP_DEFLATED, allowZip64=True) as archive:
            assets = {}

            def pack(filename):
                source = Path(filename).resolve()
                if source not in assets:
                    member = f"assets/{len(assets)}/{source.name}"
                    archive.write(source, member)
                    assets[source] = member
                return assets[source]

            for record, keys in asset_fields(project):
                for key in keys:
                    if record.get(key) and Path(record[key]).is_file():
                        record[key] = pack(record[key])
            for doc in project.get("generator_documents", []):
                if doc.get("artifact"):
                    doc["artifact"]["output_dir"] = "."
            archive.writestr("project.json", json.dumps(project, ensure_ascii=False))
            archive.writestr(
                "manifest.json",
                json.dumps({"format": PACKAGE_FORMAT, "version": version, "include_results": include_results}),
            )
            if snapshots is not None and (snapshots.entries_in_list_order() or snapshots.compact_new_snapshots):
                _write_snapshots(archive, snapshots, store, pack)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def _latest_only(results, payload):
    """A list holding only ``results`` as Latest, with unknown inputs (results saved without Snapshots)."""
    from blab.channel_synthesis import channel_configs_from_payload
    from blab.snapshots import SnapshotContent, SnapshotList

    snapshots = SnapshotList()
    channels = channel_configs_from_payload(payload.get("channel_config_by_name"))
    snapshots.set_latest(SnapshotContent.from_session(None, results, channels))
    return snapshots


def _write_snapshots(archive, snapshots, store, pack):
    from blab.measurements.model import channel_configs_to_json
    from blab.project.result_io import SESSION_FIELDS, write_session

    arrays = {}
    blobs = set()
    members = []

    def write_blob(sha256):
        if sha256 not in blobs:
            if store is None:
                raise ValueError("Saving Snapshot inputs needs their snapshot store.")
            archive.write(store.object_path(sha256), f"store/{sha256}")
            blobs.add(sha256)

    def encode(entry):
        content = snapshots.saved_content(entry)
        if content.measurement is not None:
            # Measurement results are derived from the stored files and recomputed on load.
            for ref in content.measurement.files:
                write_blob(ref.sha256)
            return {
                "measurement": content.measurement.to_json(),
                "channel_configs": channel_configs_to_json(content.channel_configs),
            }
        member = f"snapshots/{len(members)}/results.json"
        members.append(member)
        session = dict(content.results) | {_CHANNELS_FIELD: tuple(content.channel_configs)}
        write_session(archive, session, pack, member=member, names=(*SESSION_FIELDS, _CHANNELS_FIELD), arrays=arrays)
        if content.inputs is not None:
            for stored in content.inputs.files():
                write_blob(stored.sha256)
        inputs = None if content.inputs is None else content.inputs.payload
        return {"compact": content.compact, "inputs": inputs, "results": member}

    archive.writestr(_SNAPSHOTS_MEMBER, json.dumps(snapshots.to_json(encode), ensure_ascii=False))


def read_package(path, *, with_results=False, asset_parent=None):
    """Read ``(payload, include_results, results)``; ``results`` are Latest's session fields or ``None``."""

    package = _read(path, asset_parent=asset_parent, with_results=with_results, store=None)
    latest = package.snapshots.latest if package.snapshots is not None else None
    session = None
    if latest is not None:
        from blab.project.result_io import session_fields

        session = session_fields(latest.content.results)
    return package.payload, package.include_results, session


def read_project_package(path, *, store: SnapshotStore, asset_parent=None) -> ProjectPackage:
    """Read a package with its Snapshot list; stored inputs are added to ``store``.

    A version-1 package's results become Latest with unknown inputs (``None``): it can't restore them.
    """

    package = _read(path, asset_parent=asset_parent, with_results=True, store=store)
    if package.snapshots is None:
        from blab.snapshots import SnapshotList

        package.snapshots = SnapshotList()
    return package


def _read(path, *, asset_parent, with_results, store: SnapshotStore | None) -> ProjectPackage:
    from blab.project.io import migrate_project_payload, resolve_project_paths

    global _workspace
    if asset_parent is None:
        if _workspace is None:
            _workspace = tempfile.TemporaryDirectory(prefix="boundary-lab-projects-")
        asset_parent = _workspace.name
    root = Path(tempfile.mkdtemp(prefix="project-assets-", dir=asset_parent)).resolve()
    try:
        with ZipFile(path) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            version = manifest.get("version")
            if manifest.get("format") != PACKAGE_FORMAT or version not in _READABLE_VERSIONS:
                raise ValueError("Unsupported Boundary Lab package version.")
            project = migrate_project_payload(json.loads(archive.read("project.json")))

            def unpack(name):
                if not name.startswith("assets/"):
                    return name
                target = (root / name).resolve()
                if not target.is_relative_to(root):
                    raise ValueError("Invalid packaged asset path.")
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(name) as source, target.open("xb") as output:
                        shutil.copyfileobj(source, output)
                return str(target)

            for record, keys in asset_fields(project):
                for key in keys:
                    if record.get(key):
                        record[key] = unpack(record[key])
            payload = resolve_project_paths(project, root)
            snapshots = None
            if with_results:
                names = archive.namelist()
                if _SNAPSHOTS_MEMBER in names:
                    snapshots = _read_snapshots(archive, unpack, store)
                elif "results.json" in names:
                    from blab.project.result_io import read_session

                    # The package's files may have changed since that solve: its inputs are unknown.
                    snapshots = _latest_only(read_session(archive, unpack), payload)
            return ProjectPackage(payload, manifest["include_results"], snapshots)
    except Exception:
        shutil.rmtree(root)
        raise


def _read_snapshots(archive, unpack, store):
    from blab.project.result_io import SESSION_FIELDS, read_session
    from blab.snapshots import SnapshotContent, SnapshotList
    from blab.snapshots.store import StoredInputs

    def read_stored(sha256, name):
        """A stored file's bytes; with a store it is added there first (checked against its hash)."""
        if store is None:
            return archive.read(f"store/{sha256}")
        if not store.has(sha256):
            with archive.open(f"store/{sha256}") as source:
                store.add_stream(source, name, expected_sha256=sha256)
        return store.object_path(sha256).read_bytes()

    def decode_measurement(raw):
        from blab.measurements.model import MeasurementRecord, channel_configs_from_json
        from blab.snapshots.measurement import measurement_content

        measurement = MeasurementRecord.from_json(raw["measurement"])
        channels = channel_configs_from_json(raw.get("channel_configs", []))
        return measurement_content(measurement, channels, lambda ref: read_stored(ref.sha256, ref.name))

    def decode(raw):
        if "measurement" in raw:
            return decode_measurement(raw)
        results = read_session(archive, unpack, member=raw["results"], names=(*SESSION_FIELDS, _CHANNELS_FIELD))
        channels = tuple(results.pop(_CHANNELS_FIELD) or ())
        inputs = None
        if raw.get("inputs") is not None and store is not None:
            inputs = StoredInputs(raw["inputs"])
            for stored in inputs.files():
                if not store.has(stored.sha256):
                    with archive.open(f"store/{stored.sha256}") as source:
                        store.add_stream(source, stored.name, expected_sha256=stored.sha256)
        return SnapshotContent(inputs, channels, results, bool(raw.get("compact")))

    return SnapshotList.from_json(json.loads(archive.read(_SNAPSHOTS_MEMBER)), decode)
