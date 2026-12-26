from copy import deepcopy
import json
from pathlib import Path

import pytest

from helpers.training_profiles import training_document, write_training_profile
from ovlab_benchctl.strict_yaml import dumps, load, loads
from ovlab_benchctl.training_ablations import TrainingAblation
from ovlab_benchctl.training_composition import load_training_profile
from ovlab_policy_sdk.training_errors import TrainingProfileError, TrainingRuntimeError
from ovlab_policy_sdk.episodes import build_episode_manifest, verify_episode_manifest
from ovlab_core.artifact_identity import atomic_json, identity

ROOT = Path(__file__).resolve().parents[4]



def _partition():
    return {"seed": 42, "validation_fraction": .2, "max_episodes_per_group": 4, "frame_stride": 3, "max_frames_per_episode": 2}


def _records():
    return [{"id": f"tfds-{group}-{index}", "group": group, "frames": 10} for group in ("alpha", "beta") for index in range(8)]


def test_episode_partition_is_order_independent_stratified_and_disjoint():
    first = build_episode_manifest(_records(), _partition(), source_identity={"dataset_id": "dataset-a"})
    second = build_episode_manifest(list(reversed(_records())), _partition(), source_identity={"dataset_id": "dataset-a"})
    assert first == second
    verify_episode_manifest(first)
    train = {row["id"] for row in first["episodes"] if row["split"] == "train"}
    validation = {row["id"] for row in first["episodes"] if row["split"] == "validation"}
    assert train.isdisjoint(validation)
    assert first["counts"] == {"train": {"episodes": 6, "frames": 12}, "validation": {"episodes": 2, "frames": 4}}
    assert {row["group"] for row in first["episodes"] if row["split"] == "validation"} == {"alpha", "beta"}
    changed = build_episode_manifest(_records(), dict(_partition(), seed=43), source_identity={"dataset_id": "dataset-a"})
    assert changed["manifest_id"] != first["manifest_id"]


def test_seeded_id_ranking_applies_cap_then_validation_and_test():
    config = dict(_partition(), algorithm="seeded-id-sha256/v1", test_fraction=.2)
    manifest = build_episode_manifest(reversed(_records()), config, source_identity={})
    verify_episode_manifest(manifest, expected_partition=config)
    # First four SHA-256 ranks of "42:<episode ID>" in each group.
    splits = {row["id"]: row["split"] for row in manifest["episodes"]}
    assert splits == {
        "tfds-alpha-7": "validation", "tfds-alpha-5": "test",
        "tfds-alpha-4": "train", "tfds-alpha-0": "train",
        "tfds-beta-0": "validation", "tfds-beta-6": "test",
        "tfds-beta-2": "train", "tfds-beta-5": "train",
    }
    with pytest.raises(TrainingRuntimeError, match="declared configuration"):
        verify_episode_manifest(manifest, expected_partition=_partition())
    manifest["algorithm"] = "stratified-episode-sha256/v1"
    del manifest["manifest_id"]
    manifest["manifest_id"] = identity("episode-partition", manifest, 32)
    with pytest.raises(TrainingRuntimeError, match="declared configuration"):
        verify_episode_manifest(manifest)


@pytest.mark.parametrize("field", ["algorithm", "group_by", "index_order", "action_normalization_dtype"])
def test_partition_rejects_unknown_preprocessing_options(field):
    with pytest.raises(TrainingProfileError, match=field):
        build_episode_manifest(_records(), dict(_partition(), **{field: "typo"}), source_identity={})


def test_partition_rejects_duplicate_records_small_groups_and_tampering():
    with pytest.raises(TrainingRuntimeError, match="duplicate"):
        build_episode_manifest(_records() + [_records()[0]], _partition(), source_identity={})
    with pytest.raises(TrainingRuntimeError, match="at least two"):
        build_episode_manifest(_records(), dict(_partition(), max_episodes_per_group=1), source_identity={})
    manifest = build_episode_manifest(_records(), _partition(), source_identity={})
    manifest["episodes"][0]["split"] = "other"
    with pytest.raises(TrainingRuntimeError, match="identity mismatch"):
        verify_episode_manifest(manifest)


def test_training_profile_inheritance_and_quic_yaml_roundtrip(tmp_path):
    base = write_training_profile(tmp_path / "base.yaml", "quic")
    child = tmp_path / "child.yaml"
    child.write_text(dumps({"kind": "training", "extends": "base.yaml", "id": "child",
                           "training": {"peft": {"placement": {"id": "custom"}, "targets": [
                               {"names": ["vision_backbone.featurizer.blocks.0.attn.qkv"]},
                               {"names": ["language_model.model.layers.12.self_attn.o_proj"]}]}}}))
    profile = load_training_profile(child, config_root=tmp_path)
    assert profile.document["training"]["peft"]["placement"]["id"] == "custom"
    assert len(profile.document["training"]["peft"]["targets"]) == 2
    assert loads(dumps(profile.document)) == profile.document


def test_training_extends_cannot_escape_root_or_cycle(tmp_path):
    root = tmp_path / "configs"
    root.mkdir()
    outside = tmp_path / "outside.yaml"
    outside.write_text("id: outside\n")
    child = root / "child.yaml"
    child.write_text("kind: training\nextends: ../outside.yaml\n")
    with pytest.raises(TrainingProfileError, match="escapes"):
        load_training_profile(child, config_root=root)
    child.write_text("kind: training\nextends: parent.yaml\n")
    (root / "parent.yaml").write_text("kind: training\nextends: child.yaml\n")
    with pytest.raises(TrainingProfileError, match="cycle"):
        load_training_profile(child, config_root=root)


def test_training_kind_is_required_in_each_inheritance_layer(tmp_path):
    root = tmp_path / "configs"
    root.mkdir()
    base = training_document("lora")
    (root / "base.yaml").write_text(dumps(base))
    child = root / "child.yaml"
    child.write_text("extends: base.yaml\nid: child\n")
    with pytest.raises(TrainingProfileError, match="kind"):
        load_training_profile(child, config_root=root)
    child.write_text("kind: training\nextends: base.yaml\nid: child\n")
    assert load_training_profile(child, config_root=root).profile_id == "child"
    del base["kind"]
    (root / "base.yaml").write_text(dumps(base))
    with pytest.raises(TrainingProfileError, match="kind"):
        load_training_profile(child, config_root=root)


def _suite_copy(tmp_path, mutate):
    root = tmp_path / "configs"
    root.mkdir()
    base = training_document("quic")
    first = deepcopy(base)
    first["id"] = "first"
    first["training"]["peft"]["adapter"]["block_count"] = 4
    second = deepcopy(base)
    second["id"] = "second"
    mutate(second)
    for name, value in (("base", base), ("first", first), ("second", second)):
        (root / f"{name}.yaml").write_text(dumps(value))
    suite = {"schema_version": "ovlab.training-ablation/v1", "id": "test", "base_profile": "base.yaml", "factors": ["training.peft.adapter.block_count"], "variants": {"first": "first.yaml", "second": "second.yaml"}}
    (root / "suite.yaml").write_text(dumps(suite))
    return root


def test_ablation_rejects_optimizer_or_split_drift(tmp_path):
    root = _suite_copy(tmp_path, lambda document: document["training"].update(seed=5))
    with pytest.raises(TrainingProfileError, match="undeclared/shared fields: training.seed"):
        TrainingAblation(root / "suite.yaml", config_root=root)


def test_ablation_materializes_existing_profiles_without_model_imports(tmp_path, ablation_path):
    suite = TrainingAblation(ablation_path, config_root=ablation_path.parent)
    first, second = suite.plan(), suite.plan()
    assert first["ablation_id"] == second["ablation_id"]
    result = suite.materialize(tmp_path / "study")
    for path in result["profiles"].values():
        load_training_profile(path)
    assert json.loads((tmp_path / "study/plan.json").read_text())["ablation_id"] == first["ablation_id"]
    with pytest.raises(FileExistsError):
        suite.materialize(tmp_path / "study")


def test_ablation_runner_keeps_failure_evidence_for_partition_drift(tmp_path, ablation_path):
    suite = TrainingAblation(ablation_path, config_root=ablation_path.parent)
    class Deployment:
        count = 0
        def run(self, profile):
            self.count += 1
            child = tmp_path / f"run-{self.count}"
            child.mkdir()
            partition = build_episode_manifest(_records(), dict(_partition(), seed=self.count), source_identity={"dataset_id": "dataset-a"})
            atomic_json(child / "data-partition.json", partition)
            return {"run_id": child.name, "host_path": str(child), "result": {"status": "completed"}}
    with pytest.raises(TrainingRuntimeError, match="shared episode split"):
        suite.run(tmp_path / "study", Deployment(), plan=suite.plan())
    result = json.loads((tmp_path / "study/result.json").read_text())
    assert result["status"] == "failed"
    assert len(result["variants"]) == 1
    assert (tmp_path / "study/shared-data-partition.json").is_file()


def test_fit_override_changes_training_identity_without_mutating_profile_or_files(monkeypatch, tmp_path):
    from ovlab_benchctl.training_profiles import TrainingPlanner, with_fitted_action_normalization
    path = write_training_profile(tmp_path / "host.yaml", "quic")
    source = path.read_bytes()
    host_profile = load_training_profile(path)
    original = deepcopy(host_profile.document)
    fitted = with_fitted_action_normalization(host_profile, True)
    assert fitted.document["dataset"]["partition"]["action_normalization"] == "train-q99"
    assert host_profile.document == original
    assert path.read_bytes() == source
    assert with_fitted_action_normalization(host_profile, False) is host_profile
    assert with_fitted_action_normalization(fitted, True).document == fitted.document
    planner = TrainingPlanner(ROOT, tmp_path)
    monkeypatch.setattr(planner, "_model", lambda _profile: {
        "resource_id": "base", "repository": "repo/base", "revision": "a" * 40,
        "aggregate_sha256": "b" * 64, "source_kind": "fixture", "host_path": "/host/base",
    })
    monkeypatch.setattr(planner, "_dataset", lambda _profile, allow_dataset_download: {
        "dataset_id": "dataset-fixture", "raw_content_digest": "c" * 64,
        "prepared_content_digest": "d" * 64, "preparation": {"format": "openvla-rlds"}, "host_path": "/host/data",
    })
    host_plan, fit_plan = planner.plan(host_profile), planner.plan(fitted)
    assert fit_plan["scientific_training_id"] != host_plan["scientific_training_id"]
    assert fit_plan["scientific"]["dataset"]["partition"]["action_normalization"] == "train-q99"
    assert host_plan["scientific"]["dataset"]["partition"]["action_normalization"] == "host"
    assert host_profile.document == original
    assert path.read_bytes() == source


def test_fit_override_requires_explicit_partition(tmp_path):
    from ovlab_benchctl.training_profiles import with_fitted_action_normalization
    document = training_document("lora")
    document["dataset"].pop("partition")
    from ovlab_benchctl.training_profiles import TrainingProfile
    profile = TrainingProfile.from_document(document)
    with pytest.raises(TrainingProfileError, match="requires dataset.partition"):
        with_fitted_action_normalization(profile, True)


def test_fit_ablation_override_is_shared_materialized_and_separate_from_host_plan(tmp_path, ablation_path):
    source_paths = list(ablation_path.parent.glob("*.yaml"))
    source_bytes = {path: path.read_bytes() for path in source_paths}
    host = TrainingAblation(ablation_path, config_root=ablation_path.parent)
    fitted = TrainingAblation(ablation_path, config_root=ablation_path.parent, fit_action_normalization=True)
    host_plan, fitted_plan = host.plan(), fitted.plan()
    assert host_plan["ablation_id"] != fitted_plan["ablation_id"]
    assert host_plan["scientific"]["partition_contract_id"] != fitted_plan["scientific"]["partition_contract_id"]
    assert host.common["dataset"]["partition"]["action_normalization"] == "host"
    assert fitted.common["dataset"]["partition"]["action_normalization"] == "train-q99"
    materialized = fitted.materialize(tmp_path / "fitted-study", plan=fitted_plan)
    for variant, path in materialized["profiles"].items():
        profile = load_training_profile(path)
        assert profile.document["dataset"]["partition"]["action_normalization"] == "train-q99"
        assert profile.document == fitted_plan["scientific"]["variants"][variant]
    persisted_before = (tmp_path / "fitted-study/plan.json").read_bytes()
    assert host.plan() == host_plan
    assert fitted.plan() == fitted_plan
    assert (tmp_path / "fitted-study/plan.json").read_bytes() == persisted_before
    assert all(path.read_bytes() == contents for path, contents in source_bytes.items())


@pytest.fixture
def ablation_path(tmp_path):
    root = _suite_copy(tmp_path, lambda document: document["training"]["peft"]["adapter"].update(block_count=8))
    return root / "suite.yaml"
