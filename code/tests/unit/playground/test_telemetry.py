"""Hardware counters must identify the scope of every measurement."""

import asyncio

from ovlab_playground import telemetry


CARDS = "0, uuid-a, First, 500, 8192, 20\n1, uuid-b, Second, 3000, 16384, 40"


def test_model_usage_matches_container_pids_on_the_right_card(monkeypatch):
    results = {
        "stats": "167.40%",
        "top": "PID\n 20\n 30",
        "pmon": "# gpu pid type sm\n0 10 C 20 -\n1 20 C 24 -\n1 30 C 2 -",
        "--query-gpu": CARDS,
        "--query-compute-apps": "uuid-a, 10, 300\nuuid-b, 20, 600\nuuid-b, 30, 800\nuuid-b, 40, 1000",
    }
    monkeypatch.setattr(telemetry, "_read", lambda _, arg, *args: results[arg.split("=")[0]])
    data = asyncio.run(telemetry.ResourceMonitor().sample({"id": "tcp-8000", "remote": True}, "f" * 64))
    assert data["name"] == "Second" and data["total"] == 16384
    assert data["gpu"] == 26 and data["vram"] == 1400 and data["cpu"] == 167.4
    assert data["cpu_scope"] == data["gpu_scope"] == data["vram_scope"] == "model"


def test_device_totals_are_labelled_when_driver_lacks_process_data():
    data = telemetry.gpu_metrics(CARDS, "uuid-b, 20, [N/A]", "1 20 C - -", {"20"})
    assert data["vram"] == 3000 and data["gpu"] == 40
    assert data["gpu_scope"] == data["vram_scope"] == "device"
    assert telemetry.gpu_metrics("", "", "", set()) == {}


def test_unknown_endpoint_does_not_report_simulation_as_model_cpu(monkeypatch):
    monkeypatch.setattr(telemetry, "_read", lambda *args: "")
    monitor = telemetry.ResourceMonitor()
    remote = asyncio.run(monitor.sample({"id": "endpoint", "remote": True}, None))
    assert remote["cpu"] is None and "gpu" not in remote
    local = asyncio.run(monitor.sample({"id": "physics", "remote": False}, None))
    assert local["cpu_scope"] == "simulation" and local["cpu"] >= 0
