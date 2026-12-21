"""Draft Playground records and lite reports. No canonical writer or report resolver."""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import shutil

import numpy as np


def plain(value):
    if isinstance(value, Mapping):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(item) for item in value]
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    return value


def _write(path, value):
    path.write_text(json.dumps(plain(value), indent=2, allow_nan=False, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def _lines(path, rows):
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Recorder:
    def __init__(self, runs: Path, exports: Path, composition: dict):
        self.document = {"schema_version": "ovlab.playground-session/v1", "exploratory": True,
                         **composition, "snapshots": [], "missions": []}
        self.root = runs / "playground" / composition["id"]
        self.reports = exports / "playground" / composition["id"]
        self.root.mkdir(parents=True, mode=0o700)
        (self.root / "missions").mkdir()
        (self.root / "snapshots").mkdir()
        self.reports.mkdir(parents=True, mode=0o700)
        self.video_encoder = None
        self.video = None
        self.video_step = None

    def sample_video(self, mission, frame):
        # Sample in simulation time (20 Hz). Pause, orbit and reconnect events
        # can render the same step several times.
        step = len(mission.steps)
        if step % 4 or step == self.video_step:
            return
        if self.video is None:
            height, width = frame.shape[:2]
            self.video = self.video_encoder(str(self.root / f".{mission.context.episode_id}.mp4"),
                                            (width, height), fps=5, macro_block_size=2, codec="libx264")
            self.video.send(None)
        self.video.send(np.ascontiguousarray(frame))
        self.video_step = step

    def _index(self):
        path = self.root / "session.json"
        temporary = path.with_suffix(".tmp")
        _write(temporary, self.document)
        temporary.replace(path)

    def select(self, simulator, policy, rpc):
        self.document.update(simulator=simulator, policy=policy, rpc=rpc)
        self._index()

    def snapshot(self, state, parent, label):
        snapshots = self.document["snapshots"]
        name = f"s{len(snapshots):03d}"
        path = self.root / "snapshots" / f"{name}.npz"
        np.savez_compressed(path, **state)
        snapshots.append({"id": name, "parent": parent, "label": label, "sha256": _digest(path)})
        self._index()
        return name

    def load(self, name):
        entry = next((item for item in self.document["snapshots"] if item["id"] == name), None)
        if entry is None:
            raise ValueError("Unknown snapshot")
        path = self.root / "snapshots" / f"{entry['id']}.npz"
        if _digest(path) != entry["sha256"]:
            raise ValueError("Snapshot checksum mismatch")
        with np.load(path, allow_pickle=False) as archive:
            return dict(archive)

    def save(self, mission, metrics, end_snapshot):
        name = str(mission.context.episode_id)
        directory = self.root / "missions" / name
        directory.mkdir()
        video = None
        if self.video is not None:
            self.video.close()
            self.video = self.video_step = None
            (self.root / f".{name}.mp4").replace(directory / "video.mp4")
            video = name + ".mp4"
            shutil.copyfile(directory / "video.mp4", self.reports / video)
        events = mission.timeline()
        summary = {"schema_version": "ovlab.playground-mission/v1", "exploratory": True,
                   "id": name, "start_snapshot": mission.start_snapshot, "end_snapshot": end_snapshot,
                   "policy": self.document["policy"], "rpc": self.document["rpc"], "robot": self.document["simulator"]["robot"],
                   "goal": mission.goal, "instruction_events": events, "metrics": metrics, "video": video}
        _write(directory / "mission.json", summary)
        _write(directory / "scene.json", mission.scene)
        _write(directory / "metrics.json", metrics)
        _lines(directory / "instructions.jsonl", events)
        _lines(directory / "introspection.jsonl", mission.chunks)
        held = mission.held_commands
        np.savez_compressed(
            directory / "trace_lite.npz",
            actions=np.asarray(held or [item.applied_action for item in mission.executed], dtype=np.float32),
            step_ns=np.asarray([item.timestamp_ns for item in (mission.steps if held else mission.executed)], dtype=np.int64),
            prediction_ids=np.asarray([""] * len(held) or [str(item.prediction_id) for item in mission.executed], dtype=str),
            chunk_indices=np.asarray([-1] * len(held) or [item.selected_chunk_index for item in mission.executed], dtype=np.int32),
        )
        _write(directory / "checksums.json", {p.name: _digest(p) for p in sorted(directory.iterdir())})
        self.document["missions"].append({"id": name, "start_snapshot": mission.start_snapshot,
                                          "end_snapshot": end_snapshot, "outcome": metrics["outcome"], "video": video})
        self._index()
        location = self.reports / f"{name}.html"
        location.write_text(lite_report(summary, self.document["policy"]), encoding="utf-8")
        return {"id": name, "metrics": metrics, "report": f"/reports/{location.name}"}


def lite_report(summary, policy):
    metrics = summary["metrics"]

    def show(value):
        return escape(f"{value:.4g}" if isinstance(value, float) else str(value))

    def row(*cells):
        return "<tr>" + "".join(f"<td>{show(cell)}</td>" for cell in cells) + "</tr>"

    timeline = "".join(row(event["requested_step"], event["effective_step"] if event["effective_step"]
                           is not None else "Unused", event["text"]) for event in summary["instruction_events"])
    values = "".join(row(key, result["value"] if result["value"] is not None else result["status"],
                         result["unit"], result["reason"] or "") for key, result in metrics["episode"].items())
    video = (f'<video controls muted playsinline style="width:100%" src="{show(summary["video"])}"></video>'
             if summary["video"] else "")
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Playground · {show(summary["id"])}</title>
<style>body{{margin:4vw auto;max-width:54rem;padding:1rem;background:#f7f8f6;color:#202e32;font:16px/1.5 system-ui}}
p:first-child{{color:#147264;font-weight:650}}td,th{{text-align:left;padding:.6rem;border-bottom:1px solid #dfe5e2}}
table{{width:100%;border-collapse:collapse;font-size:.9rem;overflow-wrap:anywhere}}section{{overflow:auto}}</style>
<p>OVLAB / Playground · Exploratory session</p>
<h1>{show(summary["id"])} · {show(metrics["outcome"])}</h1>
<p>{show(summary["robot"])} · {show(policy["name"])} · {show(policy.get("checkpoint") or "No checkpoint")}</p>
<p>Success criterion · {show(summary["goal"] or "Operator verdict")}</p>
<p>{metrics["steps"]} steps · {metrics["duration_s"]:.2f} s · {metrics["predictions"]} predictions ·
Verdict source {show(metrics["success_source"] or "unscored")}</p>
<p>Snapshots {show(summary["start_snapshot"])} → {show(summary["end_snapshot"])}</p>
{video}
<h2>Instruction timeline</h2><section><table><tr><th>Requested</th><th>Applied</th><th>Instruction</th></tr>
{timeline}</table></section>
<h2>Episode metrics</h2><section><table><tr><th>Method</th><th>Value</th><th>Unit</th><th>Notes</th></tr>
{values}</table></section></html>"""
