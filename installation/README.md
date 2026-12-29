# Local installation helpers

This directory contains source for the optional Windows launchers, agent service and MCP integrations. The inference engine and UI source are at the repository root. Generated UI bundles, model weights, native binaries, local configuration, private replay traces, developer handoffs, and personal/reference skills are not included.

## Prepare a local installation

- Build the engine from the repository root using its documented build process and place the Windows executable and required runtime libraries in this installation directory.
- With Node.js 26+ (required by the agent service; UI CI uses Node.js 24), run npm ci and npm run build in ui/lib/harness at the repository root. Install the chat workspace dependencies (npm ci in ui/apps/chat) and run npm run build there. Copy the generated chat output (dist/) to installation/custom-ui/. Keep the source checkout and this installation subtree together so the agent service's relative imports resolve.
- Install the helper dependencies from their own package manifests or requirements files. Provide the model files and your own model/router configuration, such as models-router.ini. The sample scripts assume the installation directory is their root; adapt model selections and locations locally.
- Create your own mcp.json and other local configuration as needed, supplying credentials privately through environment variables or a secret store. Do not commit local configuration, tokens, model weights, generated bundles, or private skill/replay material.

Optional environment settings: LLAMACHAT_MODEL_LIBRARY (separate model library); LLAMACHAT_TOOLS_PYTHON and LLAMACHAT_COMPUTER_PYTHON (Python executables); LLAMACHAT_CHROMIUM_PATH (override Playwright Chromium executable); LLAMACHAT_UI_DIR (browser-test UI output); LLAMACHAT_PWSH (PowerShell test executable). Tests use synthetic replay input by default; a user-supplied productive trace can be tested via LLAMACHAT_REPLAY_TRACE. The optional actual-schema test accepts a private fixture directory via LLAMACHAT_SCHEMA_FIXTURE_DIR. These fixtures are not part of the public source.

The bundled third-party notice for LLVM OpenMP is retained. No new license has been assigned to these original installation helpers; do not infer a license for independently authored additions from the engine's upstream license. Third-party packages retain their respective licenses.

These helper scripts were adapted from a local Windows installation. Full deployment, generated UI and live integration behavior have not yet been verified in a clean checkout.
