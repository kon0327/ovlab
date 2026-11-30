# ovlab-tester

`ovlab-tester` is the lightweight default environment for OVLAB's CPU-only unit, contract, and integration tests. It is intentionally independent of the large and mutually incompatible policy environments.

The environment contains only the common test runtime:

- Python 3.10,
- NumPy,
- pytest,
- pip and setuptools for package/build checks.

Policy-specific tests that require CUDA, model checkpoints, LIBERO, OpenVLA, OFT, QuIC, or their native dependencies must remain explicit manual or service-level tests and must use their corresponding environment.

## Create or update

From the OVLAB repository root:

```bash
conda env create --file deploy/environments/ovlab-tester/environment.yml
```

For an existing environment:

```bash
conda env update --name ovlab-tester \
  --file deploy/environments/ovlab-tester/environment.yml \
  --prune
```

## Run tests

The shared runner adds OVLAB's local `src/` package directories to `PYTHONPATH`; it never adds `external/`:

```bash
conda run -n ovlab-tester deploy/scripts/test.sh
```

Pass normal pytest arguments to narrow the run or change verbosity:

```bash
conda run -n ovlab-tester deploy/scripts/test.sh \
  code/tests/unit/core/contracts -q
```

Local packages are tested from the working tree rather than installed into the environment. This keeps the test result aligned with the currently checked-out OVLAB source and avoids stale editable-install paths.

## Report browser tests

Browser checks use optional Playwright tooling and the standard report module's
locked rendering dependencies. Keep them in a separate local environment so
installing browsers does not alter a policy environment. From an existing
`ovlab-tester` environment:

```bash
conda run -n ovlab-tester python -m venv .ovlab-env/browser-tests
source .ovlab-env/browser-tests/bin/activate
python -m pip install --no-deps --require-hashes -r deploy/locks/reporting.requirements.txt
python -m pip install -r deploy/environments/ovlab-tester/browser.requirements.txt
export PLAYWRIGHT_BROWSERS_PATH="$PWD/.ovlab-env/playwright-browsers"
python -m playwright install chromium --only-shell
bash deploy/scripts/test-report-browser.sh -q
```

Activate this environment and set `PLAYWRIGHT_BROWSERS_PATH` on subsequent runs.
The dedicated command checks that Chromium actually launches and fails if the
browser setup is missing; the broad default suite can still skip optional
browser tests. Extra arguments are pytest options, such as `-k mobile` or `-vv`.
The tests open generated reports directly through `file://`, without a server,
GPU, model checkpoint or native benchmark. They cover keyboard interaction,
mobile layout, image previews, exact values and lazy evidence loading.

On Linux, if Playwright reports missing shared libraries, install the browser's
system dependencies with `python -m playwright install-deps chromium` using
the permissions required by the system package manager. Browser binaries stay
outside Git in the ignored `.ovlab-env/` directory; production image locks and
model environments do not include this tooling.
