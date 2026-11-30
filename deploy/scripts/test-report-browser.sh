#!/usr/bin/env bash
set -euo pipefail

repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repository_root"

# An explicitly requested browser gate must not silently pass through skips.
python - <<'PY'
try:
    from playwright.sync_api import Error, sync_playwright
except ImportError as exc:
    raise SystemExit(
        "Report browser tests require Playwright. Follow the browser setup in "
        "deploy/environments/ovlab-tester/README.md."
    ) from exc

with sync_playwright() as runtime:
    try:
        browser = runtime.chromium.launch(headless=True)
    except Error as exc:
        raise SystemExit(
            "Cannot launch Chromium for report browser tests. Install it with "
            "`python -m playwright install chromium --only-shell`; see "
            "deploy/environments/ovlab-tester/README.md for system dependencies.\n"
            + str(exc)
        ) from exc
    browser.close()
PY

exec bash "$repository_root/deploy/scripts/test.sh" \
    code/tests/reporting/test_export_browser.py \
    code/tests/reporting/test_interactive_browser.py "$@"
