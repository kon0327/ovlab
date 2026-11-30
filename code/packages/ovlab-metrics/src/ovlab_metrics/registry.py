"""Explicit deterministic registry of selected metric implementations."""

from .errors import MetricRegistryError
from types import MappingProxyType


class MetricRegistry:
    def __init__(self, plugins=(), *, dependencies=None) -> None:
        self._plugins = {}
        self.dependencies = MappingProxyType({key: tuple(value) for key, value in (dependencies or {}).items()})
        for plugin in plugins:
            self.register(plugin)

    def register(self, plugin) -> None:
        descriptor = plugin.descriptor
        if descriptor.metric_id in self._plugins:
            existing = self._plugins[descriptor.metric_id].descriptor
            if existing.metric_version != descriptor.metric_version:
                raise MetricRegistryError(
                    f"conflicting versions for {descriptor.metric_id}: {existing.metric_version} and {descriptor.metric_version}"
                )
            raise MetricRegistryError(f"duplicate metric ID: {descriptor.metric_id}")
        self._plugins[descriptor.metric_id] = plugin

    def resolve(self, metric_id: str):
        try:
            return self._plugins[metric_id]
        except KeyError as exc:
            raise MetricRegistryError(f"unknown metric ID: {metric_id}") from exc

    def plugins(self):
        return tuple(self._plugins[key] for key in sorted(self._plugins))

    def descriptors(self):
        return tuple(plugin.descriptor for plugin in self.plugins())

    def ordered_ids(self, metric_ids=None):
        """Validate explicit scoped dependencies and return a stable DAG order.

        An installed provider is never selected implicitly as a dependency.
        This operates on neutral descriptors and works for lightweight control
        declarations as well as initialized runtime implementations.
        """
        selected = tuple(sorted(self._plugins if metric_ids is None else metric_ids))
        if len(selected) != len(set(selected)):
            raise MetricRegistryError("selected metric IDs must be unique")
        selected_set = set(selected)
        for metric_id in selected:
            self.resolve(metric_id)
        state, ordered = {}, []

        def visit(metric_id):
            if state.get(metric_id) == "visiting":
                raise MetricRegistryError(f"metric result dependency cycle at {metric_id}")
            if state.get(metric_id) == "complete":
                return
            state[metric_id] = "visiting"
            consumer = self.resolve(metric_id).descriptor
            consumer_scopes = {scope.value for scope in consumer.supported_scopes}
            seen = set()
            for dependency in sorted(self.dependencies.get(metric_id, ()),
                                     key=lambda item: (item.metric_id, item.scope)):
                target, scope = dependency.metric_id, dependency.scope
                if (target, scope) in seen:
                    raise MetricRegistryError(f"duplicate metric result dependency: {metric_id} -> {target}/{scope}")
                seen.add((target, scope))
                if target not in selected_set:
                    raise MetricRegistryError(f"metric {metric_id} requires explicitly selected dependency {target}")
                descriptor = self.resolve(target).descriptor
                if descriptor.metric_version != dependency.method_version:
                    raise MetricRegistryError(f"metric {metric_id} requires incompatible method version for {target}")
                if scope not in {value.value for value in descriptor.supported_scopes}:
                    raise MetricRegistryError(f"metric {metric_id} requires unsupported scope {scope} from {target}")
                if scope == "run" or "run" in consumer_scopes:
                    raise MetricRegistryError("run-scope metric persistence is not supported by this canonical schema")
                if "episode" in consumer_scopes and scope != "episode":
                    raise MetricRegistryError(f"episode metric {metric_id} cannot consume a {scope} result")
                visit(target)
            state[metric_id] = "complete"
            ordered.append(metric_id)

        for metric_id in selected:
            if "run" in {scope.value for scope in self.resolve(metric_id).descriptor.supported_scopes}:
                raise MetricRegistryError("run-scope metric persistence is not supported by this canonical schema")
            visit(metric_id)
        return tuple(ordered)
