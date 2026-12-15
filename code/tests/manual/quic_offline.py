"""Measure the LIBERO-10 H3-Q smoke profile with a trained PEFT and a derived overlay."""
import argparse
import gc
import json
from pathlib import Path

import torch

from ovlab_metrics_standard.offline_policy import compare_offline_actions
from ovlab_openvla_common import OpenVlaModelSource, libero_target_action_spec
from ovlab_openvla_quic import OpenVlaQuICSettings, descriptor_from_settings
from ovlab_openvla_quic.offline import PreparedChunks, evaluate_quic_offline, plan_quic_offline
from ovlab_openvla_quic.runtime import create_provider
from ovlab_openvla_training.training_data import make_partitioned_datasets
from ovlab_policy_sdk.episodes import verify_episode_manifest
from ovlab_policy_sdk.offline import measure_offline
from ovlab_policy_sdk.training_identity import atomic_json, sha256_file


def prepare(tfds, manifest):
    verify_episode_manifest(manifest)
    source = manifest["source"]
    test, = [e for e in manifest["episodes"] if e["split"] == "test"]
    length = test["source_frames"]
    if length < 22:
        raise ValueError("the smoke profile needs a test episode of at least 22 steps")
    config = dict(manifest["partition"], action_normalization="host", frame_stride=1, max_frames_per_episode=None)
    _, held, part = make_partitioned_datasets(
        tfds, source["tfds_name"], config, None, source_identity=source, resize_resolution=(256, 256),
        action_chunk_horizon=8, action_statistics=manifest["normalization"]["statistics"], holdout_split="test",
    )
    if part["source"] != source or test["id"] not in {e["id"] for e in part["episodes"] if e["split"] == "test"}:
        raise ValueError("test source differs from the training dataset")
    steps = (0, 8, length - 6, length - 1)
    rows = (row for row in held.raw_chunks() if row[0] == test["id"] and row[1] in steps)
    frames = PreparedChunks.from_partition(part, split="test", rows=rows)
    if [sum(frame.valid) for frame in frames.frames] != [8, 8, 6, 1]:
        raise ValueError("unexpected test coverage or instruction boundary")
    return frames


def predict(base_path, directory, frames, manifest, *, overlay):
    metadata = json.loads((directory / "adapter.json").read_bytes())["metadata"]
    base = metadata["base_checkpoint"]
    settings = OpenVlaQuICSettings(
        model=OpenVlaModelSource(base["repository"], base["revision"], local_path=str(base_path)),
        unnorm_key="libero_10", adapter_path=str(directory), target_action_spec=libero_target_action_spec(),
        adapter_manifest_sha256=sha256_file(directory / "adapter.json"),
        adapter_tensor_sha256=sha256_file(directory / "adapter.safetensors"),
        attention_implementation="sdpa", adaptation_state="none", input_image_shape=(256, 256, 3),
        overlay_manifest_sha256=sha256_file(directory / "overlay/manifest.json") if overlay else None,
        **metadata["preprocessing"],
    )
    desc = descriptor_from_settings(settings)
    provider = create_provider(variant="quic-peft", method_descriptor=desc.as_metadata())
    try:
        loaded = provider.load({"method_descriptor": desc.canonical_dict(), "scientific_identity_hash": desc.scientific_hash})
        plan = plan_quic_offline(provider, frames, peft_partition=manifest)

        def evaluate():
            return evaluate_quic_offline(provider, plan, frames, peft_partition=manifest)

        warm = evaluate()
        storage = loaded["runtime"].get("weight_overlay", {}).get("storage")
        pred = measure_offline(evaluate, device="cuda:0", storage=storage)
        if pred.predictions != warm.predictions:
            raise ValueError("offline predictions changed after warmup")
        return plan, pred
    finally:
        provider.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "tfds", "partition", "peft", "variant", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(7)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    manifest = json.loads(args.partition.read_bytes())
    frames = prepare(args.tfds, manifest)
    plan, ref = predict(args.base, args.peft, frames, manifest, overlay=False)
    gc.collect()
    torch.cuda.empty_cache()
    other, variant = predict(args.base, args.variant, frames, manifest, overlay=True)
    if plan != other:
        raise ValueError("policies disagree on the comparison plan")
    report = compare_offline_actions(plan, ref, variant)
    for name, result in (("peft", ref), ("variant", variant)):
        atomic_json(args.output / (name + ".json"), {
            "plan": plan.sha256, "policy": result.policy_sha256, "outputs": [r.output for r in result.predictions],
        })
    atomic_json(args.output / "report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
