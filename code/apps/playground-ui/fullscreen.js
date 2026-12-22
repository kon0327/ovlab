"use strict";

const Fullscreen = (() => {
  let previousPolicy, tick, elapsed;
  const active = () => document.body.classList.contains("fullscreen");

  function set(enabled) {
    if (enabled === active()) return;
    cancelDrag();
    document.body.classList.toggle("fullscreen",enabled);
    const title = enabled ? "Exit fullscreen" : "Enter fullscreen";
    $("fullscreen").title = title;
    $("fullscreen").setAttribute("aria-label",title);
    $("fullscreen").querySelector("use").setAttribute("href",enabled ? "#collapse" : "#expand");
    $(enabled ? "focusTools" : "toolPanel").append($("sceneTools"));
    $(enabled ? "focusGoal" : "goalSlot").append($("goalPanel"));
    send("resources.watch",{enabled});
    if (enabled) {
      resources(null);
      update();
    }
  }

  async function toggle() {
    if (active()) {
      if (document.fullscreenElement) await document.exitFullscreen();
      set(false);
    } else {
      set(true);
      try {
        await document.documentElement.requestFullscreen();
      } catch {
        // Embedded browsers can deny native fullscreen. Keep the viewport layout.
      }
    }
  }

  function resources(sample) {
    if (!active() || (sample && sample.policy !== state.policy.id)) return;
    $("device").textContent = sample?.name ? "GPU " + sample.index + " · " + sample.name
      : sample ? "GPU counters unavailable" : "Reading hardware counters…";
    for (const key of ["vram","gpu","cpu"]) {
      const raw = sample?.[key], scope = sample?.[key+"_scope"];
      const value = key === "cpu" && raw != null ? raw / sample.cores : raw;
      const pct = key === "vram" ? value*100/sample?.total : value;
      $(key+"Scope").textContent = value == null ? "" : scope;
      $(key+"Bar").value = value != null && Number.isFinite(pct) ? Math.min(100,pct) : 0;
      $(key+"Use").textContent = value == null ? "—" : key === "vram"
        ? (value/1024).toFixed(1) + (sample.total ? " / " + (sample.total/1024).toFixed(1) : "") + " GiB"
        : value.toFixed(key === "cpu" ? 1 : 0) + "%";
    }
    $("usageNote").textContent = (sample?.gpu_scope === "device" || sample?.vram_scope === "device"
      ? "Device readings include other applications. " : "") +
      (sample?.cores ? "CPU share across " + sample.cores + " logical cores." : "");
  }

  function update() {
    if (!active() || !state) return;
    if (previousPolicy !== state.policy.id) resources(null);
    previousPolicy = state.policy.id;
    $("activeModel").textContent = state.policy.checkpoint || state.policy.name;
    $("activeRobot").textContent = state.scene.robot + " · " + state.scene.controller;
    const metrics = state.live || state.last?.metrics;
    $("predictions").textContent = metrics?.predictions ?? 0;
    $("interventions").textContent = metrics?.interventions ?? 0;
    $("priorRun").hidden = !state.live || !state.last;
    if (state.last && state.live) {
      const last = state.last.metrics;
      $("priorTitle").textContent = "Last run · " + state.last.id + " · " + label(last.outcome);
      $("priorStats").textContent = last.steps + " steps · " + last.duration_s.toFixed(1) + " s · p50 " + ms(last.latency_p50_ms);
    }
    elapsed = metrics?.duration_s || 0;
    tick = performance.now();
  }

  function init() {
    $("fullscreen").onclick = toggle;
    document.addEventListener("fullscreenchange",()=>set(!!document.fullscreenElement));
    document.addEventListener("keydown",event=>{
      if (event.key === "Escape" && active() && !document.fullscreenElement && !document.querySelector("dialog[open]")) set(false);
    });
    setInterval(()=>{
      if (active() && state?.live && socket.readyState === WebSocket.OPEN) {
        $("elapsed").textContent = (elapsed + (performance.now()-tick)/1000).toFixed(1) + " s";
      }
    },200);
  }
  return {init,update,resources};
})();
