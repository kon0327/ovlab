"""Host diagnostics stay read-only and identify incompatible deployment images."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

from ovlab_benchctl import cli
from ovlab_benchctl.command_protocol import ExitCode
from ovlab_benchctl.doctor import Doctor
from ovlab_benchctl.plugin_identity import PLUGIN_BUILD_LABEL, plugin_build_identity
from ovlab_benchctl.image_metadata import IMAGE_CONTRACT_LABEL


ROOT = Path(__file__).resolve().parents[4]
EXPERIMENT = "configs/.tests/evaluation/openvla.yaml"


def _docker(command, **kwargs):
    assert kwargs["timeout"] == 5
    if command[1:3] == ["compose", "version"]:
        return subprocess.CompletedProcess(command, 0, "2.30.0\n", "")
    if command[1] == "info":
        return subprocess.CompletedProcess(command, 0, "27.0.0\n", "")
    contracts = {
        "ovlab-benchmark-libero:local": "benchmark-rpc-v2-config-bundle-v5",
        "ovlab-policy-openvla:local": "policy-rpc-v2-config-bundle-v3",
        "ovlab-reporting:local": "canonical-readonly-reporting-v2",
    }
    assert command[1:3] == ["image", "inspect"]
    assert command[4] == '{{ json .Config.Labels }}'
    return subprocess.CompletedProcess(command, 0, json.dumps({IMAGE_CONTRACT_LABEL: contracts[command[-1]], "io.github.ovlab.role": "libero/benchmark" if command[-1] == "ovlab-benchmark-libero:local" else "openvla/policy-openvla", PLUGIN_BUILD_LABEL: plugin_build_identity(ROOT, "libero/benchmark" if command[-1] == "ovlab-benchmark-libero:local" else "openvla/policy-openvla")}), "")


def test_host_diagnosis_is_read_only_and_reports_docker_failure(tmp_path):
    (tmp_path / "VERSION").write_text("0.2.0\n")
    (tmp_path / "configs").mkdir()
    compose = tmp_path / "deploy/compose"
    compose.mkdir(parents=True)
    (compose / "compose.yaml").write_text("services: {}\n")
    (compose / ".env").write_text("OVLAB_RUNS_ROOT=/tmp/runs\n")
    before = sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*"))

    report = Doctor(tmp_path, which=lambda name: None).run()

    assert report["status"] == "error"
    assert {item["name"]: item["status"] for item in report["checks"]}["docker"] == "error"
    assert report["counts"]["skipped"] == 2
    assert before == sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*"))


def test_selected_experiment_checks_config_paths_and_current_image_labels(tmp_path):
    runs = tmp_path / "runs"
    exports = tmp_path / "exports"
    datasets = tmp_path / "datasets"
    for path in (runs, exports, datasets):
        path.mkdir()
    report = Doctor(
        ROOT,
        environment={
            "OVLAB_RUNS_ROOT": str(runs),
            "OVLAB_EXPORTS_ROOT": str(exports),
            "OVLAB_DATASETS_PATH": str(datasets),
        },
        runner=_docker,
        which=lambda name: "/usr/bin/docker",
    ).run(experiment=EXPERIMENT, env_file="deploy/compose/.env.example")

    assert report["status"] == "ok"
    assert {item["name"]: item["status"] for item in report["checks"]}["experiment"] == "ok"
    assert sum(item["name"].startswith("image:") for item in report["checks"]) == 3


def test_doctor_json_preserves_findings_and_failure_exit_code(monkeypatch, capsys):
    from ovlab_benchctl import doctor

    monkeypatch.setattr(doctor.Doctor, "run", lambda self, **kwargs: {
        "status": "error", "counts": {"ok": 0, "warning": 0, "error": 1, "skipped": 0},
        "checks": [{"name": "daemon", "status": "error", "message": "unavailable", "remedy": "Start Docker."}],
    })
    assert cli.main(["doctor", "--json"]) == ExitCode.RUNTIME
    output = json.loads(capsys.readouterr().out)
    assert output["command"] == "doctor"
    assert output["status"] == "error"
    assert output["result"]["checks"][0]["remedy"] == "Start Docker."
    assert output["errors"][0]["context"]["check"] == "daemon"
