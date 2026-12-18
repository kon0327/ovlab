"""Select the execution backend for a resolved evaluation plan."""

from .evaluation_plan import EvaluationDeploymentError, EvaluationPlan, EvaluationPlanner


class EvaluationDeployment(EvaluationPlanner):
    """Single host entry point for planning and executing evaluations."""

    def run(self, plan: EvaluationPlan, *, dry_run: bool = False) -> dict[str, object]:
        if plan.backend == "compose":
            from .compose_execution import ComposeDeployment
            backend = ComposeDeployment
        elif plan.backend == "engines":
            from .evaluation_execution import EngineEvaluation
            backend = EngineEvaluation
        else:
            raise EvaluationDeploymentError(f"Unknown evaluation backend: {plan.backend}")
        deployment = backend(self.repository_root, environment=self.environment, runner=self.runner)
        return deployment.run(plan, dry_run=dry_run)
