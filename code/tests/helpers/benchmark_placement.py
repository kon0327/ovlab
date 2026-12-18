"""Small placement provider with no native dependencies or simulator."""
from ovlab_benchmarks import BenchmarkDeploymentSpec, BenchmarkPlugin, BenchmarkPluginCompatibilityError


class AssignedBenchmark(BenchmarkPlugin):
    worker_placement_api = '1'

    def resolve_deployment(self, document, *, environment, **options):
        return BenchmarkDeploymentSpec('sample', 'sample:local', 'OVLAB_SAMPLE_IMAGE', True,
            {'SAMPLE_LANE': environment.get('SAMPLE_LANE', '0'), 'SAMPLE_MODE': 'reference'})

    def worker_environment(self, settings, *, device):
        return {'SAMPLE_LANE': device}

    def validate_worker_placement(self, settings, *, device):
        if settings['lane'] != device:
            raise BenchmarkPluginCompatibilityError('wrong lane')

    def runtime_identity(self, metadata):
        return {key: value for key, value in metadata.items() if key != 'lane'}

    def _unsupported(self, *args, **kwargs):
        raise AssertionError('placement must not need a simulator or a task catalog')

    validate_benchmark = resolve_settings = identity = _unsupported
    describe_capabilities = task_catalog = create_adapter = _unsupported
