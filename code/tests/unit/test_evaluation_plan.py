"""The host resolves one plan and selects exactly one independent executor."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from ovlab_benchctl import deployment
from ovlab_benchctl.compose_execution import ComposeDeployment
from ovlab_benchctl.evaluation_execution import EngineEvaluation
from ovlab_benchctl.evaluation_plan import EvaluationDeploymentError
from ovlab_benchctl.evaluation_preparation import environment_value


@pytest.mark.parametrize("backend, executor", [("compose", ComposeDeployment), ("engines", EngineEvaluation)])
@pytest.mark.parametrize("dry_run", [True, False])
def test_dispatch_preserves_plan_and_host_context(tmp_path, monkeypatch, backend, executor, dry_run):
    plan = SimpleNamespace(backend=backend)
    environment = {"OVLAB_RUNS_ROOT": str(tmp_path / "runs")}
    host = deployment.EvaluationDeployment(tmp_path, environment=environment, runner=pytest.fail)

    def run(self, received, **options):
        assert received is plan
        assert self.repository_root == tmp_path.resolve()
        assert self.environment == environment
        assert self.runner is pytest.fail
        return options

    monkeypatch.setattr(executor, "run", run)
    assert host.run(plan, dry_run=dry_run) == {"dry_run": dry_run}


def test_backend_is_explicit_and_never_redispatched(tmp_path):
    with pytest.raises(EvaluationDeploymentError, match="Unknown evaluation backend"):
        deployment.EvaluationDeployment(tmp_path).run(SimpleNamespace(backend="unknown"))
    with pytest.raises(EvaluationDeploymentError, match="Compose evaluation plan"):
        ComposeDeployment(tmp_path, environment={}).run(SimpleNamespace(backend="engines"))
    with pytest.raises(EvaluationDeploymentError, match="engines evaluation plan"):
        EngineEvaluation(tmp_path, environment={}).run(SimpleNamespace(backend="compose"))


@pytest.mark.parametrize("module", [
    "evaluation_plan", "evaluation_preparation", "compose_execution", "evaluation_execution",
])
def test_shared_logic_and_executors_do_not_import_cli_dispatch_or_peer_backend(module):
    path = Path(deployment.__file__).with_name(f"{module}.py")
    forbidden = {"deployment", "cli", "compose_execution", "evaluation_execution"}
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            names = [f"{node.module or ''}.{alias.name}" for alias in node.names]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        else:
            continue
        for name in names:
            if name.startswith(("ovlab_benchctl.", ".")) or getattr(node, "level", 0):
                assert name.lstrip(".").removeprefix("ovlab_benchctl.").split(".")[0] not in forbidden, name


def test_environment_lookup_preserves_host_precedence_and_first_assignment(tmp_path):
    env_file = tmp_path / "runtime.env"
    env_file.write_text("# comment\nIMAGE = 'one'\nIMAGE=two\n", encoding="utf-8")
    assert environment_value({}, env_file, "IMAGE") == "one"
    assert environment_value({"IMAGE": ""}, env_file, "IMAGE") == ""
    assert environment_value({}, env_file, "OTHER") is None
    assert environment_value({"IMAGE": "host"}, None, "IMAGE") == "host"
