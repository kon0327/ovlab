"""Portable policy identity for cross-engine peers, independent of placement."""
from copy import deepcopy
import hashlib
import json
from .config_bundle import ConfigBundleBuilder
from .policy_plugins import plugin_for_type, call_plugin
from pathlib import Path


def policy_execution_identity(root, reference, environment, *, config_root=None):
    builder = ConfigBundleBuilder(root)
    if config_root is not None:
        from .config_references import ConfigReferences
        builder.config_root = Path(config_root)
        builder.references = ConfigReferences(root, config_root)
    reference = builder.references.reference(reference) if Path(str(reference)).is_absolute() else str(reference)
    from .strict_yaml import load
    kind = load(builder.references.source(str(reference))).get('kind')
    document = builder.load_component(str(reference), kind)
    policy = builder.load_component(document['components']['policy'], 'policy')
    policy = deepcopy(policy)
    if kind == 'deployment' and 'quantization' in document.get('runtime', {}):
        policy['settings']['runtime']['quantization'] = document['runtime']['quantization']
    plugin = plugin_for_type(policy['type'], root, provider=policy.get('provider'))
    portable = call_plugin(plugin, 'scientific_policy', policy)
    action = portable['settings']['action']
    interface = builder.load_component(action.pop('action_interface'), 'action_interface')
    action['resolved_action_interface'] = interface
    registry = builder.load_component(document['resources']['registry'], 'resource_registry')
    selected = {policy['settings'][key] for key in ('checkpoint_id', 'processor_id') if key in policy['settings']}
    checkpoints = {}
    for key in sorted(selected):
        entry = registry['checkpoints'][key]
        identity = {name: entry.get(name) for name in ('repo_id', 'revision', 'expected_sha256', 'artifact', 'method')}
        if key == environment.get('OVLAB_RESOLVED_CHECKPOINT_ID'):
            identity.update(revision=environment.get('OVLAB_CHECKPOINT_REVISION', identity['revision']),
                            expected_sha256=environment.get('OVLAB_CHECKPOINT_SHA256', identity['expected_sha256']))
        checkpoints[key] = identity
    from .plugin_identity import scientific_source_identities
    sources = scientific_source_identities(root, plugin.descriptor.get('sources', []), registry=plugin.registry)
    payload = {'policy': portable, 'checkpoints': checkpoints, 'sources': sources}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
