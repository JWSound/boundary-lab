"""Content-addressed snapshot store (ADR 0006)."""

from pathlib import Path

from blab.snapshots.store import SnapshotStore


def _project(tmp_path):
    mesh = tmp_path / "design.msh"
    step = tmp_path / "design.step"
    mesh.write_bytes(b"mesh v1")
    step.write_bytes(b"step source")
    payload = {
        "imported_meshes": [{"source_file": str(mesh), "cleaned_file": str(mesh)}],
        "generator_documents": [{"artifact": {"mesh_path": str(mesh), "source_path": str(step), "output_dir": "x"}}],
        "physical_system": {"meshes": [{"file": str(mesh)}]},
        "channel_config_by_name": {"main": {"level_db": -3.0}},
    }
    return payload, mesh, step


def test_capturing_twice_with_unchanged_files_stores_each_file_once(tmp_path):
    payload, _, _ = _project(tmp_path)
    store = SnapshotStore(tmp_path / "store")
    first = store.capture_inputs(payload)
    second = store.capture_inputs(payload)
    assert first == second
    assert len(store.stored_hashes()) == 2


def test_captured_inputs_do_not_refer_to_project_files(tmp_path):
    payload, mesh, _ = _project(tmp_path)
    inputs = SnapshotStore(tmp_path / "store").capture_inputs(payload)
    assert str(mesh) not in repr(inputs.payload)
    assert inputs.payload["channel_config_by_name"] == {"main": {"level_db": -3.0}}
    assert inputs.payload["generator_documents"][0]["artifact"]["output_dir"] == "x"


def test_regenerating_a_mesh_at_the_same_path_leaves_the_capture_unchanged(tmp_path):
    payload, mesh, step = _project(tmp_path)
    store = SnapshotStore(tmp_path / "store")
    inputs = store.capture_inputs(payload)
    mesh.write_bytes(b"mesh v2, regenerated")
    newer = store.capture_inputs(payload)
    restored = store.materialize(inputs)
    restored_mesh = Path(restored["imported_meshes"][0]["source_file"])
    assert restored_mesh.read_bytes() == b"mesh v1"
    assert restored_mesh.name == "design.msh"
    assert Path(restored["generator_documents"][0]["artifact"]["source_path"]).read_bytes() == b"step source"
    assert Path(store.materialize(newer)["physical_system"]["meshes"][0]["file"]).read_bytes() == (
        b"mesh v2, regenerated"
    )
    assert len(store.stored_hashes()) == 3


def test_missing_files_keep_their_path(tmp_path):
    payload = {"imported_meshes": [{"source_file": str(tmp_path / "gone.msh")}]}
    store = SnapshotStore(tmp_path / "store")
    assert store.materialize(store.capture_inputs(payload)) == payload
