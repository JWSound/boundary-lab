# Local MCP integration

Open **Edit → Preferences… → MCP**, select **Enable MCP**, and choose the transports your MCP client supports. Use **Apply** to save and watch the HTTP status in the dialog, or **OK** to save and close it. New installations start with MCP off.

- **stdio** starts an independent, headless process on demand. Set the client's command to `blab` and its arguments to `mcp --transport stdio`. The command displayed in Preferences also works with the bundled interpreter in desktop installations.
- **Streamable HTTP** serves MCP at `http://127.0.0.1:8766/mcp` while Boundary Lab is running. Use the URL shown in Preferences if you changed the port. Configure the client's `Authorization` header as `Bearer <token>` using **Copy token**. The endpoint supports both headless projects and the open desktop project. Regenerating the token revokes the previous value when saved.

Click the link below **Setup instructions** to copy a prompt for your agent.
It points to `http://127.0.0.1:8766/install-mcp.txt` on the port shown in
Preferences. Before pasting it into your agent, save the settings with
**Streamable HTTP** enabled so the agent can open the URL. The client needs
access to the same computer's loopback interface. Supply the HTTP token
separately using **Copy token**.

The master switch disables both transports. Closing Boundary Lab stops the HTTP listener. A stdio process belongs to its client and can run with the desktop closed. The token remains in the local application profile. MCP is a trusted local automation interface. A client can open and write files and run installed generators or numerical solvers under your account.

## Working with projects

1. Call `capabilities` and `tools/list` to discover session types and input schemas.
2. Call `project_new` or `project_open` for a headless session. On HTTP, call `project_inspect` with `session_id: "desktop"` to inspect the current desktop project, including its unsaved edits.
3. Pass the current revision to mutations. After a successful edit, use the revision returned by the tool. If an edit conflicts, reread the project and reconcile the changes.
4. Call `project_validate` to inspect the prepared snapshot. Use `solve_start` with `execution_mode: "desktop"` to run the open project's current solver in the window. Wait until `project_inspect` reports `busy: false` and `has_solve_inputs: true`. Use `execution_mode: "snapshot"` for a separate solve with overrides. The default `auto` keeps the original routing. Use `job_list` to find jobs and `job_status` or `job_cancel` to follow them.
5. Use `project_save` with an explicit destination for a new project and with `overwrite: true` when replacing an existing file. The desktop `plot` action also requires `overwrite: true` to replace existing images or data files. `project_update` accepts the same field names returned by `project_inspect`. Supplied collections replace their corresponding collections. Preference fields merge by key. Quantities keep their original units, excitation basis, and phasor convention.

Use `solve_batch` with headless session IDs, their revisions and one new `project_output` ending in `.blab` per item. One job runs the snapshots in sequence and saves each completed project. Cancellation preserves finished packages and stops the active solve cooperatively. Job lists are available for the lifetime of the running server.

Use `results_directivity` on a `.blab` project or a run directory. Supply optional channel names, angles in degrees and target frequencies. Each sample identifies the actual nearest solved frequency and returns horizontal and vertical complex pressure, SPL and −6 dB beamwidth. If a plane has no crossing on one side, its beamwidth is `null`.

## Feature-to-tool map

| Feature | MCP entry points |
| --- | --- |
| Projects, packaged files and revision tracking | `project_new`, `project_open`, `project_inspect`, `project_update`, `project_save`, `project_close`. Use desktop actions `project_new`, `project_open` and `recent` to replace the open project or manage its recent list. |
| Design sources, packages, preview parameters and geometry | `design_add`, `design_export_ath`, `generator_list`, `generator_describe_source`, `generator_start`, `job_status`, `job_cancel`. Use `project_update` to select a design or edit design properties. On HTTP, the desktop actions `generator_preferences` and `ath_setup` manage installed plugins and generator paths. Use `ath_test` to verify the macOS paths. |
| Mesh files, physical groups, diagnostics and interfaces | `mesh_edit`, `mesh_inspect`, `mesh_repair`, `interfaces_rebuild`, `motion_axis`. Use `project_update` for the project's physical system, region and boundary definitions, sources, channel settings and observations. |
| Solver selection, validation and execution | `solver_backends`, `solver_server_check`, `project_validate`, `solve_start`, `job_status`, `job_cancel`. See the [solve request schema and CLI workflow](cli-workflow.md). |
| Data, twelve desktop metrics, directivity and observation planes | `results_inspect`, `results_domain`, `results_query`, `results_report`, `results_plane`, `results_balloon`, `session_results`. Use an output path for larger result arrays. |
| Native files | `driver_read`, `driver_write`, `results_export`, `results_balloon`, `speaker_preflight`, `speaker_export_start` and the desktop `plot` action. |
| Live window | `desktop_inspect` lists the desktop actions and their parameters. `desktop_action` controls the plots, preview, planes, Balloon window, layout, preferences, project defaults, syntax highlighting, diagnostics and help. |

Pass a session ID to a saved-run report or export to apply its current channel drive and presentation settings to the existing excitation basis.

Exterior field resampling requires the corresponding retained traces. Report and export availability depends on the observations, excitation bases, and fields committed by the selected solve.
