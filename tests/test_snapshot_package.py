"""Version-2 project packages carry the Snapshot list and its store."""

import json
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from blab.config import ChannelConfig, CrossoverConfig
from blab.live import LiveSolveDataset
from blab.project.io import PROJECT_SCHEMA_VERSION
from blab.project.package import read_package, read_project_package, write_package
from blab.project.result_io import SESSION_FIELDS, read_session, write_session
from blab.snapshots import SnapshotContent, SnapshotList
from blab.snapshots.store import SnapshotStore
from blab.solve_results.model import (
    BEM_BOUNDARY_DOMAIN_ID,
    BEM_BOUNDARY_PRESSURE_ID,
    HORIZONTAL_POLAR_PRESSURE_ID,
    ResultDomain,
    SolvedQuantity,
    SolvedSystem,
    SolveProvenance,
)
from blab.solvers.base import FrequencyResult
from blab.ui.main_window.snapshots import SnapshotsController


def _session(scale=1.0):
    live = LiveSolveDataset(np.array([0.0, 90.0]), channel_configs=(ChannelConfig("main"),))
    basis = np.array([[1 + 2j, -2j]], dtype=np.complex64) * scale
    live.add(
        FrequencyResult(
            200.0,
            np.zeros(2),
            np.zeros(2),
            np.zeros((1, 2)),
            channel_names=np.array(["main"]),
            horizontal_pressure=basis,
            vertical_pressure=basis,
        )
    )
    mask = np.array([True])
    quantities = {
        HORIZONTAL_POLAR_PRESSURE_ID: SolvedQuantity(
            HORIZONTAL_POLAR_PRESSURE_ID, "pressure", "Pa", ("frequency", "angle"), basis, None, {}, mask
        ),
        BEM_BOUNDARY_PRESSURE_ID: SolvedQuantity(
            BEM_BOUNDARY_PRESSURE_ID,
            "pressure",
            "Pa",
            ("frequency", "node"),
            np.ones((1, 5), dtype=np.complex128) * scale,
            BEM_BOUNDARY_DOMAIN_ID,
            {},
            mask,
        ),
    }
    domains = {
        BEM_BOUNDARY_DOMAIN_ID: ResultDomain(BEM_BOUNDARY_DOMAIN_ID, "mesh", ("node",), {"xyz": np.ones((5, 3))})
    }
    solved = SolvedSystem(
        f"run-{scale}",
        SolveProvenance("beat_cpu", "exterior_bem"),
        np.array([200.0]),
        ("port",),
        domains,
        quantities,
        mask,
        ({},),
        "complete",
    )
    return SimpleNamespace(**{name: None for name in SESSION_FIELDS} | {"live_dataset": live, "solved_system": solved})


def _project(tmp_path):
    mesh = tmp_path / "design.msh"
    mesh.write_bytes(b"mesh v1")
    return mesh, {"schema_version": PROJECT_SCHEMA_VERSION, "imported_meshes": [{"source_file": str(mesh)}]}


def test_full_and_compact_entries_round_trip_through_a_version_2_package(tmp_path):
    mesh, payload = _project(tmp_path)
    store = SnapshotStore(tmp_path / "store")
    crossover = ChannelConfig("main", level_db=-4.0, hpf=CrossoverConfig("highpass", "butterworth", 2, 80.0))
    inputs = store.capture_inputs(payload)
    snapshots = SnapshotList()
    latest = snapshots.set_latest(SnapshotContent.from_session(inputs, _session(1.0), (ChannelConfig("main"),)))
    mesh.write_bytes(b"mesh v2")
    full = snapshots.add_snapshot(
        SnapshotContent.from_session(store.capture_inputs(payload), _session(2.0), (crossover,)), name="Full one"
    )
    compact = snapshots.add_snapshot(latest.content.copy().compacted(), name="Compact one")
    group = snapshots.create_group("Group", [compact.id])
    snapshots.set_group_folded(group.id, True)
    snapshots.set_main(full.id)
    snapshots.set_overlay(compact.id, True)
    snapshots.set_overlay(latest.id, True)
    path = tmp_path / "design.blab"

    write_package(path, payload, True, snapshots=snapshots, store=store)
    mesh.unlink()

    with ZipFile(path) as archive:
        assert json.loads(archive.read("manifest.json"))["version"] == 2
    loaded_store = SnapshotStore(tmp_path / "loaded-store")
    loaded = read_project_package(path, store=loaded_store)
    restored = loaded.snapshots
    assert loaded.include_results
    assert [entry.name for entry in restored.entries_in_list_order()] == [latest.name, "Compact one", "Full one"]
    r_latest, r_compact, r_full = restored.entries_in_list_order()
    assert r_latest.is_latest and restored.main is r_full
    assert restored.overlays_in_list_order() == (r_latest, r_compact)
    r_group = restored.group_of(r_compact.id)
    assert r_group.name == "Group" and r_group.folded
    assert r_full.content.channel_configs == (crossover,)
    assert not r_full.content.compact and r_compact.content.compact
    assert BEM_BOUNDARY_PRESSURE_ID in r_full.content.results["solved_system"].quantities
    compact_solved = r_compact.content.results["solved_system"]
    assert set(compact_solved.quantities) == {HORIZONTAL_POLAR_PRESSURE_ID}
    assert BEM_BOUNDARY_DOMAIN_ID not in compact_solved.domains
    np.testing.assert_array_equal(
        r_compact.content.results["live_dataset"].results[200.0].horizontal_pressure,
        latest.content.results["live_dataset"].results[200.0].horizontal_pressure,
    )
    np.testing.assert_array_equal(
        r_full.content.results["solved_system"].quantities[BEM_BOUNDARY_PRESSURE_ID].values, np.full((1, 5), 2.0)
    )
    for entry, expected in ((r_latest, b"mesh v1"), (r_full, b"mesh v2"), (r_compact, b"mesh v1")):
        materialized = loaded_store.materialize(entry.content.inputs)
        assert Path(materialized["imported_meshes"][0]["source_file"]).read_bytes() == expected
    assert len(loaded_store.stored_hashes()) == 2


def test_existing_callers_read_latest_results_from_a_version_2_package(tmp_path):
    _, payload = _project(tmp_path)
    store = SnapshotStore(tmp_path / "store")
    snapshots = SnapshotList()
    snapshots.set_latest(SnapshotContent.from_session(store.capture_inputs(payload), _session(3.0), ()))
    path = write_package(tmp_path / "design.blab", payload, True, snapshots=snapshots, store=store)
    _, include, session = read_package(path, with_results=True)
    assert include and session["solved_system"].run_id == "run-3.0"


def test_a_version_1_package_loads_its_results_as_latest_with_unknown_inputs(tmp_path):
    mesh, payload = _project(tmp_path)
    path = tmp_path / "old.blab"
    project = dict(payload, imported_meshes=[{"source_file": "assets/0/design.msh"}])
    project["channel_config_by_name"] = {"main": {"level_db": -2.0}}
    with ZipFile(path, "w") as archive:
        archive.write(mesh, "assets/0/design.msh")
        archive.writestr("project.json", json.dumps(project))
        archive.writestr(
            "manifest.json", json.dumps({"format": "boundary-lab-project", "version": 1, "include_results": True})
        )
        write_session(archive, _session(1.0), lambda name: name)
    store = SnapshotStore(tmp_path / "store")
    loaded = read_project_package(path, store=store)
    (latest,) = loaded.snapshots.entries_in_list_order()
    assert latest.is_latest and loaded.snapshots.main is latest
    assert latest.content.results["solved_system"].run_id == "run-1.0"
    assert latest.content.channel_configs[0].level_db == -2.0
    # The package's current files need not be what was solved: its inputs are unknown, not restorable.
    assert latest.content.inputs is None
    assert store.stored_hashes() == frozenset()
    controller = SnapshotsController(None, project_payload=dict, restore_inputs=lambda *_args: True)
    controller.reset(loaded.snapshots, store)
    assert not controller.can_restore_inputs(latest.id)


def test_a_package_saved_without_results_has_an_empty_list(tmp_path):
    _, payload = _project(tmp_path)
    path = write_package(tmp_path / "plain.blab", payload, False)
    loaded = read_project_package(path, store=SnapshotStore(tmp_path / "store"))
    assert loaded.snapshots.entries_in_list_order() == ()


def test_unknown_package_versions_are_refused(tmp_path):
    path = tmp_path / "future.blab"
    with ZipFile(path, "w") as archive:
        archive.writestr("project.json", "{}")
        archive.writestr("manifest.json", json.dumps({"format": "boundary-lab-project", "version": 4}))
    with pytest.raises(ValueError, match="Unsupported Boundary Lab package version"):
        read_package(path)


def test_a_copied_entry_resynthesizes_channels_independently():
    original = SnapshotContent.from_session(None, _session(), (ChannelConfig("main"),))
    copied = original.copy()
    copied.results["live_dataset"].set_channel_synthesis((ChannelConfig("main", level_db=-6.0),))
    assert original.results["live_dataset"].channel_configs == (ChannelConfig("main"),)
    assert copied.compacted().compact and copied.compacted().compacted().compact


def test_saving_without_results_keeps_the_snapshots_and_drops_only_latest(tmp_path):
    mesh, payload = _project(tmp_path)
    store = SnapshotStore(tmp_path / "store")
    snapshots = SnapshotList()
    latest = snapshots.set_latest(
        SnapshotContent.from_session(store.capture_inputs(payload), _session(1.0), (ChannelConfig("main"),))
    )
    kept = snapshots.add_snapshot(latest.content.copy(), name="Kept")
    other = snapshots.add_snapshot(latest.content.copy(), name="Other")
    snapshots.set_overlay(kept.id, True)
    path = tmp_path / "lean.blab"

    write_package(path, payload, False, snapshots=snapshots, store=store)

    loaded = read_project_package(path, store=SnapshotStore(tmp_path / "loaded"))
    assert not loaded.include_results
    restored = loaded.snapshots
    assert [entry.name for entry in restored.entries_in_list_order()] == ["Other", "Kept"]
    assert restored.latest is None
    assert restored.main.name == "Other"
    assert [entry.name for entry in restored.overlays_in_list_order()] == ["Kept"]
    assert read_package(path, with_results=True)[2] is None
    # The caller's list is untouched.
    assert snapshots.latest is latest and snapshots.main is latest and snapshots.entry(other.id) is other


def test_latest_is_saved_compact_when_new_snapshots_are_compact(tmp_path):
    _, payload = _project(tmp_path)
    store = SnapshotStore(tmp_path / "store")
    snapshots = SnapshotList()
    snapshots.compact_new_snapshots = True
    latest = snapshots.set_latest(
        SnapshotContent.from_session(store.capture_inputs(payload), _session(1.0), (ChannelConfig("main"),))
    )
    path = tmp_path / "compact.blab"

    write_package(path, payload, True, snapshots=snapshots, store=store)

    restored = read_project_package(path, store=SnapshotStore(tmp_path / "loaded")).snapshots
    assert restored.compact_new_snapshots
    assert restored.latest.content.compact
    assert BEM_BOUNDARY_PRESSURE_ID not in restored.latest.content.results["solved_system"].quantities
    # The open project's Latest keeps its fields.
    assert not latest.content.compact
    assert BEM_BOUNDARY_PRESSURE_ID in latest.content.results["solved_system"].quantities


@pytest.mark.parametrize("include_results", [True, False])
def test_the_compact_choice_is_saved_with_a_project_without_snapshots(tmp_path, include_results):
    _, payload = _project(tmp_path)
    snapshots = SnapshotList()
    snapshots.compact_new_snapshots = True
    path = tmp_path / "empty.blab"

    write_package(path, payload, include_results, snapshots=snapshots, store=SnapshotStore(tmp_path / "store"))

    restored = read_project_package(path, store=SnapshotStore(tmp_path / "loaded")).snapshots
    assert restored.compact_new_snapshots and restored.entries_in_list_order() == ()
    write_package(path, payload, include_results, snapshots=SnapshotList(), store=None)
    assert not read_project_package(path, store=SnapshotStore(tmp_path / "again")).snapshots.compact_new_snapshots


def test_reducing_a_snapshot_to_compact_shrinks_the_saved_project(tmp_path):
    _, payload = _project(tmp_path)
    store = SnapshotStore(tmp_path / "store")
    snapshots = SnapshotList()
    full = snapshots.add_snapshot(SnapshotContent.from_session(None, _large_session(), (ChannelConfig("main"),)))
    path = tmp_path / "design.blab"
    write_package(path, payload, True, snapshots=snapshots, store=store)
    full_size = path.stat().st_size

    snapshots.replace_content(full.id, full.content.compacted())
    write_package(path, payload, True, snapshots=snapshots, store=store)

    assert path.stat().st_size < full_size / 10
    restored = read_project_package(path, store=SnapshotStore(tmp_path / "loaded")).snapshots.main
    assert restored.content.compact
    assert 200.0 in restored.content.results["live_dataset"].results


def _large_session():
    session = _session(1.0)
    solved = session.solved_system
    quantity = solved.quantities[BEM_BOUNDARY_PRESSURE_ID]
    noise = np.random.default_rng(0).standard_normal((1, 20000)) * (1 + 1j)
    large = replace(quantity, values=noise)
    session.solved_system = replace(solved, quantities=solved.quantities | {BEM_BOUNDARY_PRESSURE_ID: large})
    return session


def test_a_packaged_file_that_does_not_match_its_hash_is_refused_and_not_stored(tmp_path):
    _, payload = _project(tmp_path)
    source_store = SnapshotStore(tmp_path / "source-store")
    snapshots = SnapshotList()
    snapshots.set_latest(SnapshotContent.from_session(source_store.capture_inputs(payload), _session(), ()))
    path = write_package(tmp_path / "design.blab", payload, True, snapshots=snapshots, store=source_store)
    tampered = tmp_path / "tampered.blab"
    with ZipFile(path) as original, ZipFile(tampered, "w") as copy:
        for info in original.infolist():
            data = original.read(info)
            copy.writestr(info, b"corrupted" if info.filename.startswith("store/") else data)

    store = SnapshotStore(tmp_path / "store")
    with pytest.raises(ValueError, match="does not match its hash"):
        read_project_package(tampered, store=store)
    assert store.stored_hashes() == frozenset()


def test_a_session_given_as_any_mapping_round_trips(tmp_path):
    session = _session(2.0)
    mapping = MappingProxyType({name: getattr(session, name) for name in SESSION_FIELDS})
    path = tmp_path / "mapping.blab"
    with ZipFile(path, "w") as archive:
        write_session(archive, mapping, lambda name: name)
    with ZipFile(path) as archive:
        restored = read_session(archive, lambda name: name)
    assert restored["solved_system"].run_id == "run-2.0"


def _measured_list(tmp_path, store):
    """A list with Latest, a grouped Main Measurement and a Snapshot Overlay; files written from a known basis."""
    from tests.test_measurement_synthesis import ALL_SETTINGS, NAMES, _frd_files, _source

    from blab.measurements.model import FlatTarget
    from blab.snapshots.measurement import create_measurement

    snapshots = SnapshotList()
    latest = snapshots.set_latest(SnapshotContent.from_session(None, _session(), (ChannelConfig("main"),)))
    snapshot = snapshots.add_snapshot(latest.content.copy(), name="Kept")
    content = create_measurement(
        _source(),
        NAMES,
        _frd_files(tmp_path / "files"),
        store,
        applied={"woofer": ALL_SETTINGS, "tweeter": frozenset()},
        flat_target=FlatTarget(True, 10.0),
    )
    measured = snapshots.add_measurement(content, name="Prototype")
    snapshots.create_group("Measured", [measured.id])
    snapshots.set_main(measured.id)
    snapshots.set_overlay(snapshot.id, True)
    return snapshots, measured


def _manifest_version(path):
    with ZipFile(path) as archive:
        return json.loads(archive.read("manifest.json"))["version"]


def test_a_measurement_round_trips_through_a_version_3_package_and_its_data_is_recomputed(tmp_path):
    from tests.test_measurement_synthesis import _options
    from tests.test_measurement_synthesis import _project as project_measurement

    _, payload = _project(tmp_path)
    store = SnapshotStore(tmp_path / "store")
    snapshots, measured = _measured_list(tmp_path, store)
    path = write_package(tmp_path / "measured.blab", payload, True, snapshots=snapshots, store=store)
    for files in (tmp_path / "files").iterdir():
        files.unlink()

    loaded = read_project_package(path, store=SnapshotStore(tmp_path / "loaded-store")).snapshots

    assert _manifest_version(path) == 3
    r_latest, r_measured, r_kept = loaded.entries_in_list_order()
    assert r_measured.is_measurement and r_measured.name == "Prototype" and r_measured.id == measured.id
    assert loaded.main is r_measured and loaded.overlays_in_list_order() == (r_kept,)
    assert loaded.group_of(r_measured.id).name == "Measured"
    assert r_measured.content.measurement == measured.content.measurement
    assert r_measured.content.channel_configs == measured.content.channel_configs
    assert r_measured.content.inputs is None and not r_measured.content.compact
    before = project_measurement(measured.content, _options())
    after = project_measurement(r_measured.content, _options())
    np.testing.assert_allclose(after.isobar.horizontal_db, before.isobar.horizontal_db)
    np.testing.assert_allclose(after.response.horizontal_spl_db, before.response.horizontal_spl_db)


def test_a_project_without_measurements_stays_version_2(tmp_path):
    _, payload = _project(tmp_path)
    snapshots = SnapshotList()
    snapshots.set_latest(SnapshotContent.from_session(None, _session(), (ChannelConfig("main"),)))

    path = write_package(tmp_path / "plain.blab", payload, True, snapshots=snapshots, store=SnapshotStore(tmp_path))

    assert _manifest_version(path) == 2


def test_saving_without_results_keeps_measurements_as_version_3(tmp_path):
    _, payload = _project(tmp_path)
    store = SnapshotStore(tmp_path / "store")
    snapshots, measured = _measured_list(tmp_path, store)

    path = write_package(tmp_path / "plain.blab", payload, False, snapshots=snapshots, store=store)

    loaded = read_project_package(path, store=SnapshotStore(tmp_path / "loaded")).snapshots
    assert _manifest_version(path) == 3
    assert [entry.name for entry in loaded.entries_in_list_order()] == ["Prototype", "Kept"]
    assert loaded.main.is_measurement


def test_existing_callers_can_read_a_version_3_package_without_a_store(tmp_path):
    _, payload = _project(tmp_path)
    store = SnapshotStore(tmp_path / "store")
    snapshots, _ = _measured_list(tmp_path, store)
    path = write_package(tmp_path / "measured.blab", payload, True, snapshots=snapshots, store=store)

    _, include_results, session = read_package(path, with_results=True)

    assert include_results and session["live_dataset"] is not None


def test_a_version_2_reader_refuses_a_project_with_measurements(tmp_path, monkeypatch):
    from blab.project import package

    _, payload = _project(tmp_path)
    store = SnapshotStore(tmp_path / "store")
    snapshots, _ = _measured_list(tmp_path, store)
    path = write_package(tmp_path / "measured.blab", payload, True, snapshots=snapshots, store=store)
    monkeypatch.setattr(package, "_READABLE_VERSIONS", (1, 2))

    with pytest.raises(ValueError, match="Unsupported Boundary Lab package version"):
        read_project_package(path, store=SnapshotStore(tmp_path / "loaded"))
