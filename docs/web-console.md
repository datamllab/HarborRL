# Use the local web console

[简体中文](zh/web-console.md) · [Guide index](README.md)

```bash
harborrl web --workspace "$WORKSPACE"
```

Keep the server terminal open. One process owns each workspace and runs one job at a time. Build a configuration from the [wizard inputs](configuration-wizard.md), check local files and review the generated YAML. Save a new bundle, inspect the dry run, then run doctor before launching training. Windows supports configuration and dry run. Live doctor and training require a POSIX controller and the intended training environment.

## Runs and shutdown

Each job snapshots its inputs and retains `job.json` and `console.log`. The Runs view shows the controller log tail and a separate GPU log when available. A quiet controller log does not establish GPU progress. Stop requests an interrupt. Closing the tab leaves the job running. Wait for cleanup before reusing resources.

After a crash, `unknown` jobs block new launches. Inspect target processes, shared records and Sandbox cleanup evidence. Use **Confirm cleanup** only after external cleanup is verified. Confirmation records the operator's decision and never signals a recovered PID.

## Remote controller

Start the console on the controller, then forward its loopback port from the workstation. Keep the printed URL's token fragment when opening it locally. The session token protects both reads and writes. Keep it private and keep the single-user service off public proxies.

```bash
harborrl web --workspace "$WORKSPACE" --port 8765 --no-browser
```

```bash
ssh -N -L 127.0.0.1:8765:127.0.0.1:8765 "$CONTROLLER"
```
