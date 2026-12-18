# Extension registrations

`registry.json` is OVLAB's default common source registry for plugins and modules.
Model and benchmark projects are independent GitHub repositories:

| Project | Repository |
| --- | --- |
| OpenVLA (Vanilla and LoRA) | https://github.com/kon0327/ovlab-plugin-openvla |
| OpenVLA-OFT | https://github.com/kon0327/ovlab-plugin-openvla-oft |
| OpenVLA-QuIC | https://github.com/kon0327/ovlab-plugin-openvla-quic |
| LIBERO benchmark and RLDS dataset | https://github.com/kon0327/ovlab-plugin-libero |

Each registration binds a full immutable commit. Model manifests additionally
pin [ovlab-openvla-support](https://github.com/kon0327/ovlab-openvla-support), a
Python library, not another registered plugin. Generic metric/report modules
remain in `modules/` and use the same registration mechanism.

```bash
./ovlab plugin list
./ovlab plugin sync --controls-only
./ovlab plugin check openvla
./ovlab plugin build openvla
bash deploy/scripts/build-images.sh
```

A build acquires selected sources in a temporary context. It does not require,
reuse or modify `external/`. `plugin sync` without `--controls-only` explicitly
materializes development sources under `external/`. `.cache/` is ignored and
stores verified pinned project/control checkouts; do not edit it.

Keep independent development checkouts outside OVLAB, for example in
`../ovlab-external/<project>`. Register each local path in an explicit user
registry. This keeps local branches separate from generated source trees
under `external/extensions/`. The managed source directory rejects symlinks
at managed destinations. Existing local aliases for independent projects
can be retained outside those destinations.

`ovlab plugin register PATH --registry configs/extensions/local.json` preserves conflicting registrations. To replace a
default source intentionally, copy `registry.json` to that ignored file, change
only its project's `source` to `{"kind":"local","path":"/absolute/project"}`,
and select the complete override with `OVLAB_EXTENSION_REGISTRY` or `--registry`.
Project-owned defaults keep their `plugin://PROJECT/...` addresses.

See the [plugin developer contract](../docs/POLICY_PLUGINS.md) and
[extraction qualification](../docs/PLUGIN_EXTRACTION.md). No weights, datasets,
user experiments or mutable development checkouts are stored here.
