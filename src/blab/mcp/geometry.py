"""Headless generator and mesh operations using the application model."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from uuid import uuid4

from blab.generators.application import stage_generation
from blab.generators.base import GenerationRequest, complete_generation
from blab.generators.catalog import bundled_provider_ids, provider_catalog
from blab.generators.configuration import configuration_snapshot, project_revision
from blab.generators.registry import (
    create_generator,
    create_generator_document,
    generator_info,
    restore_generator_document,
)
from blab.generators.resources import active_assembly_system, generated_mesh_entries
from blab.mcp.projects import physical_project
from blab.mesh_inventory import InventoryEntry, inspect_system_meshes
from blab.paths import working_runs_root
from blab.physical_model import physical_system_to_dict
from blab.project.model import generator_document_to_payload, generator_mesh_name


def providers(rescan=False, enable_bundled=False):
    catalog = provider_catalog()
    if enable_bundled:
        catalog.enabled.update(bundled_provider_ids())

    if rescan:
        catalog.scan()

    return {
        "roots": [str(path) for path in catalog.roots],
        "providers": [
            {"id": "ath", "name": "Ath", "enabled": True, "source_schema_version": 1},
            *(
                {
                    "id": item.manifest.id if item.manifest else None,
                    "name": item.manifest.name if item.manifest else item.path.name,
                    "version": item.manifest.version if item.manifest else None,
                    "path": str(item.path),
                    "status": catalog.status(item),
                    "enabled": item.manifest is not None and item.manifest.id in catalog.enabled and not item.error,
                    "source_schema_version": item.manifest.source_schema_version if item.manifest else None,
                    "default_source": item.manifest.default_source if item.manifest else None,
                }
                for item in catalog.packages
            ),
        ],
    }


def new_design(provider_id, name, source=None, ath_path=None):
    if ath_path is not None:
        if provider_id != "ath" or source is not None:
            raise ValueError("Ath import requires provider_id=ath and no inline source.")
        source = {"format": "ath_cfg", "text": Path(ath_path).read_text(encoding="utf-8-sig")}

    return create_generator_document(name, provider_id, source)


def generate(payload, document_id, options, job):
    project = physical_project(payload)
    document = next((doc for doc in project.generator_documents if doc.id == document_id), None)
    if document is None:
        raise ValueError("Unknown design.")

    provider = generator_info(document.provider_id)
    if document.provider_schema_version != provider.source_schema_version:
        raise ValueError("The design uses an incompatible provider source schema.")

    request = GenerationRequest(
        provider_id=document.provider_id,
        document_id=document.id,
        mesh_name=generator_mesh_name(document),
        source=document.source,
        run_root=working_runs_root() / "generated_geometry",
        case_name=f"design_{document.id}_{uuid4().hex[:12]}",
        provider_options=options,
        project_revision=project_revision(project),
        configuration=configuration_snapshot(project),
    )
    backend = create_generator(request.provider_id, **options)
    session = backend.create_session(request)
    if job.cancelled.is_set():
        session.stop()
        raise InterruptedError("Generation cancelled.")

    response = session.generate(
        status_callback=lambda message: job.report({"message": message}),
        stop_requested=job.cancelled.is_set,
    )
    if job.cancelled.is_set():
        raise InterruptedError("Generation cancelled.")

    result = complete_generation(request, response)
    generated = {
        doc.id: geometry
        for doc in project.generator_documents
        if doc.id != document.id and doc.artifact
        if (geometry := restore_generator_document(doc)) is not None
    }
    candidate = stage_generation(project, generated, result)
    changes = {
        "generator_documents": [
            generator_document_to_payload(doc, absolute_paths=True) for doc in candidate.generator_documents
        ],
        "physical_system": physical_system_to_dict(candidate.physical_system) if candidate.physical_system else None,
        "component_channel_by_id": candidate.component_channel_by_id,
        "channel_config_by_name": candidate.channel_config_by_name,
        "symmetry": candidate.symmetry,
        "stitch_exterior_meshes": candidate.stitch_imported_meshes,
    }
    if candidate.project_preferences:
        changes["project_preferences"] = candidate.project_preferences.to_payload()
    return changes, result.result.output_dir


def inventory(payload):
    project = physical_project(payload)
    entries = [
        InventoryEntry(
            name=item.name,
            source_file=item.source_file,
            cleaned_file=item.cleaned_file,
            scale_factor=item.scale_factor,
            translation_mm=item.translation_mm,
            enabled=item.enabled,
        )
        for item in project.imported_meshes
    ]
    for document in project.generator_documents:
        if not document.mesh_enabled or not document.artifact:
            continue
        geometry = restore_generator_document(document)
        if geometry:
            entries.extend(generated_mesh_entries(document, geometry, project.symmetry))
    system = active_assembly_system(project.physical_system, project.generator_documents)
    represented = {item.name for item in entries}
    if system is not None:
        entries.extend(
            InventoryEntry(
                name=item.name,
                source_file=item.file,
                scale_factor=item.scale_to_m,
                translation_mm=tuple(value * 1000 for value in item.translation_m),
                mesh_data=item.mesh_data,
            )
            for item in system.meshes
            if item.name not in represented
        )
    return system, inspect_system_meshes(tuple(entries))


def inventory_report(payload):
    from blab.mesh_cache import mesh_cache
    from blab.mesh_quality import inspect_near_coincident_vertices
    from blab.pressure_unknowns import pressure_unknown_counts

    system, meshes = inventory(payload)
    mesh_data = [asdict(replace(item, mesh_data=None)) for item in meshes]
    for info, mesh in zip(mesh_data, meshes, strict=True):
        loaded = mesh.mesh_data.to_meshio() if mesh.mesh_data is not None else mesh_cache.read(mesh.file)
        points = loaded.points * mesh.scale_to_m + mesh.translation_m
        info["bounds_m"] = [points.min(axis=0).tolist(), points.max(axis=0).tolist()] if len(points) else None
        info["element_counts"] = {key: len(value) for key, value in loaded.cells_dict.items()}

    result = {"meshes": mesh_data}
    if system is not None:
        result["near_coincident_vertices"] = [asdict(issue) for issue in inspect_near_coincident_vertices(system)]
        loaded = {
            item.name: item.mesh_data.to_meshio() if item.mesh_data is not None else mesh_cache.read(item.file)
            for item in meshes
        }
        bem, fem = pressure_unknown_counts(system, loaded, {item.name for item in meshes})
        result["pressure_unknowns"] = {"bem": bem, "fem": fem}
        serialized = physical_system_to_dict(system)
        result["regions"] = serialized["regions"]
        result["boundaries"] = serialized["boundaries"]
    return result


def edit_imported_mesh(
    payload,
    name,
    *,
    source_file=None,
    new_name=None,
    scale_to_m=None,
    translation_mm=None,
    enabled=None,
    remove=False,
    reload=False,
):
    from math import isfinite

    from blab.project.model import ImportedMeshState
    from blab.ui.mesh_assembly import MeshAssemblyService

    project = physical_project(payload)
    existing = {item.name: item for item in project.imported_meshes}
    original = existing.get(name)
    if original is None and (source_file is None or remove):
        raise ValueError("Unknown imported mesh.")

    target_name = new_name or name
    if target_name in existing and target_name != name:
        raise ValueError("Imported mesh names must be unique.")

    system = project.physical_system
    assigned = system is not None and any(item.name == name for item in system.meshes)
    if assigned and (remove or enabled is False):
        raise ValueError("Remove the mesh from the physical system before disabling or deleting it.")

    if target_name in {generator_mesh_name(doc) for doc in project.generator_documents}:
        raise ValueError("Choose a name distinct from the generated meshes.")

    if remove:
        return {"imported_meshes": [asdict(item) for item in project.imported_meshes if item.name != name]}

    item = original or ImportedMeshState(name=name, source_file=source_file)
    values = {"name": target_name}
    if source_file is not None:
        values.update(source_file=str(Path(source_file).resolve()), cleaned_file=None)
    elif reload:
        values["cleaned_file"] = None

    if scale_to_m is not None:
        if not isfinite(scale_to_m) or scale_to_m <= 0:
            raise ValueError("Mesh scale must be positive and finite.")

        values["scale_factor"] = scale_to_m

    if translation_mm is not None:
        if len(translation_mm) != 3 or not all(isfinite(value) for value in translation_mm):
            raise ValueError("Translation must contain three finite values in millimetres.")

        values["translation_mm"] = tuple(translation_mm)

    if enabled is not None:
        values["enabled"] = enabled

    item = replace(item, **values)
    service = MeshAssemblyService(working_runs_root() / "imported_meshes")
    (item,) = service.clean_imported_meshes((item,))
    meshes = tuple(item if other.name == name else other for other in project.imported_meshes)
    if original is None:
        meshes = (*meshes, item)

    changes = {"imported_meshes": [asdict(current) for current in meshes]}
    if assigned:
        # References use stable resource IDs. Keep every assignment while
        # updating the resource path and transform.
        updated = replace(
            system,
            meshes=tuple(
                replace(
                    resource,
                    name=target_name,
                    file=item.cleaned_file or item.source_file,
                    scale_to_m=item.scale_factor,
                    translation_m=tuple(x / 1000 for x in item.translation_mm),
                    mesh_data=None,
                )
                if resource.name == name
                else resource
                for resource in system.meshes
            ),
        )
        if source_file is not None or reload:
            _validate_replacement_groups(updated, target_name)

        changes["physical_system"] = physical_system_to_dict(updated)
    return changes


def _validate_replacement_groups(system, name):
    from blab.mesh_data import read_resource_mesh

    resource = next(mesh for mesh in system.meshes if mesh.name == name)
    mesh = read_resource_mesh(resource)
    groups = [boundary.group for boundary in system.boundaries]
    groups.extend(group for region in system.regions for group in region.volume_groups)
    for group in groups:
        if group.mesh_id != resource.id:
            continue
        if not any(
            dimension == group.dimension
            and (group.name is None or group.name == label)
            and (group.tag is None or group.tag == tag)
            for label, (tag, dimension) in mesh.field_data.items()
        ):
            raise ValueError(f"Replacement mesh is missing assigned group {group.name or group.tag!r}.")


def solve_warnings(project, prepared):
    from blab.config import MeshConfig
    from blab.mesh_quality import inspect_near_coincident_vertices
    from blab.mesh_topology import analyze_exterior_mesh_topology
    from blab.physical_model import AcousticRegionKind, PhysicalSolveKind

    result = {
        "near_coincident_vertices": [asdict(item) for item in inspect_near_coincident_vertices(project.physical_system)]
    }
    if prepared.solve_kind != PhysicalSolveKind.EXTERIOR_BEM:
        return result

    compiled = prepared.request.compiled_system
    exterior = next(item for item in compiled.regions if item.kind == AcousticRegionKind.UNBOUNDED_AIR)
    meshes = tuple(
        MeshConfig(
            name=item.name,
            file=item.file,
            scale_factor=item.scale_to_m,
            translation_m=item.translation_m,
            mesh_data=item.mesh_data,
        )
        for item in compiled.meshes
        if item.id in exterior.mesh_ids
    )
    report = analyze_exterior_mesh_topology(meshes, symmetry=project.symmetry)
    result["topology"] = {
        "has_warnings": report.has_warnings,
        "open_edge_count": report.open_edge_count,
        "nonmanifold_edge_count": report.nonmanifold_edge_count,
        "symmetry_edge_count": report.symmetry_edge_count,
        "meshes": [
            {
                "name": item.mesh_name,
                "open_edge_count": item.open_edge_count,
                "nonmanifold_edge_count": item.nonmanifold_edge_count,
                "open_edge_segments_m": item.open_edge_segments_m.tolist(),
                "nonmanifold_edge_segments_m": item.nonmanifold_edge_segments_m.tolist(),
            }
            for item in report.meshes
        ],
    }
    return result
