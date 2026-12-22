"""Best-effort local measurements. Never wait for Docker or NVIDIA in the physics loop."""

import asyncio
import math
import os
import re
import subprocess
import time


def _read(*command):
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=4, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return ""


def _number(text):
    try:
        value = float(text.strip().rstrip("%"))
        return value if math.isfinite(value) and value >= 0 else None
    except ValueError:
        return None


def gpu_metrics(devices, processes, activity, pids):
    """Match host PIDs and GPU UUIDs. Some drivers only report device totals."""
    cards = {}
    for line in devices.splitlines():
        fields = [s.strip() for s in line.split(",")]
        if len(fields) == 6 and fields[0].isdecimal():
            index, uuid, name, used, total, load = fields
            cards[uuid] = dict(index=index, name=name, vram=_number(used), total=_number(total),
                               gpu=_number(load), gpu_scope="device", vram_scope="device")
    if not cards:
        return {}
    matched = {}
    for line in processes.splitlines():
        fields = [s.strip() for s in line.split(",")]
        if len(fields) == 3 and fields[0] in cards and fields[1] in pids:
            matched.setdefault(fields[0], []).append(_number(fields[2]))
    uuid = next(iter(matched or cards))
    card = cards[uuid]
    if uuid in matched and None not in matched[uuid]:
        card.update(vram=sum(matched[uuid]), vram_scope="model")
    # pmon -s u reports GPU index, PID, type, SM utilization, then other engines.
    loads = []
    for line in activity.splitlines():
        fields = line.split()
        if len(fields) >= 4 and fields[0] == card["index"] and fields[1] in pids:
            loads.append(_number(fields[3]))
    if loads and None not in loads:
        card.update(gpu=min(100, sum(loads)), gpu_scope="model")
    return card


class ResourceMonitor:
    def __init__(self):
        self.wall, self.cpu = time.monotonic(), time.process_time()

    async def sample(self, identity, container):
        commands = [("nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu",
                     "--format=csv,noheader,nounits")]
        if container and re.fullmatch(r"[a-f0-9]{12,64}", container):
            commands.extend([
                ("docker", "stats", "--no-stream", "--format", "{{.CPUPerc}}", container),
                ("docker", "top", container, "-eo", "pid"),
                ("nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory", "--format=csv,noheader,nounits"),
                ("nvidia-smi", "pmon", "-s", "u", "-c", "1"),
            ])
        devices, *model = await asyncio.gather(*(asyncio.to_thread(_read, *args) for args in commands))
        data = {"type": "resources", "policy": identity["id"], "cpu": None, "cpu_scope": "model",
                "cores": os.cpu_count() or 1}
        if model:
            cpu, listing, processes, activity = model
            data["cpu"] = _number(cpu)
            pids = {s for s in listing.split() if s.isdecimal()}
        else:
            pids, processes, activity = set(), "", ""
            if not identity["remote"]:
                now, used = time.monotonic(), time.process_time()
                data.update(cpu=100 * (used - self.cpu) / max(.001, now - self.wall), cpu_scope="simulation")
                self.wall, self.cpu = now, used
        return {**data, **gpu_metrics(devices, processes, activity, pids)}
