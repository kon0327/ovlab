"use strict";

const $ = id => document.getElementById(id);
const svg = "http://www.w3.org/2000/svg";
const socket = new WebSocket("ws://" + location.host + "/session");
socket.binaryType = "arraybuffer";
let state, selected, drag, errorTimer, lastChunk, lastSnapshot, previewOwner;
let tool = "move";
let stopping = false;
const initialCamera = {azimuth:231, elevation:-35, distance:1.65};
let camera = {...initialCamera};
const slots = [[.18,.18],[.30,0],[.32,-.25],[.25,.36],[.30,-.42],[.37,.22],
               [.08,.40],[-.10,.4],[-.28,.4],[-.16,-.44],[.04,-.45],[-.35,-.43]];

function send(type, fields = {}) {
  if (stopping || socket.readyState !== WebSocket.OPEN) return;
  if (state?.mission_id && ["pick","scene.preview","scene.update"].includes(type)) {
    fields = {...fields, mission_id:state.mission_id};
  }
  if (type === "mission.start") {
    for (const field of document.querySelectorAll("fieldset")) field.disabled = true;
  }
  if (!state?.mission_id && ["scene.add", "scene.update", "scene.remove", "snapshot.restore", "robot.select", "robot.jog"].includes(type)) {
    $("busy").textContent = type === "robot.select" ? "Loading " + fields.name + "…" : "Applying scene…";
    $("busy").hidden = false;
    for (const field of document.querySelectorAll("fieldset")) field.disabled = true;
  }
  socket.send(JSON.stringify({type, ...fields}));
}

function error(text, sticky = false) {
  $("error").textContent = text;
  $("error").hidden = false;
  clearTimeout(errorTimer);
  if (!sticky) errorTimer = setTimeout(() => $("error").hidden = true, 6000);
}

const label = value => value[0].toUpperCase() + value.slice(1).replaceAll("_", " ");
const ms = value => value == null ? "—" : value.toFixed(1) + " ms";

function objectIcon(asset) {
  const icon = document.createElementNS(svg, "svg");
  const use = document.createElementNS(svg, "use");
  const kind = ["bowl", "plate", "mug", "bottle", "book", "cylinder", "sphere"].find(s => asset.includes(s));
  use.setAttribute("href", "#" + (kind || "cube"));
  icon.append(use);
  return icon;
}

function library() {
  const term = $("filter").value.trim().toLowerCase();
  const visible = state.assets.filter(name => label(name).toLowerCase().includes(term));
  $("assetCount").textContent = visible.length;
  const shapes = ["box", "sphere", "cylinder"];
  $("assets").replaceChildren();
  for (const heading of ["Shapes", "LIBERO objects"]) {
    const group = visible.filter(a => shapes.includes(a) === (heading === "Shapes"));
    if (!group.length) continue;
    const title = document.createElement("h3");
    title.textContent = heading;
    $("assets").append(title);
    for (const asset of group) {
      const button = document.createElement("button");
      button.dataset.asset = asset;
      button.draggable = true;
      button.title = "Add " + label(asset);
      button.append(objectIcon(asset), label(asset));
      button.onclick = () => addAsset(asset);
      button.ondragstart = event => {
        event.dataTransfer.setData("application/x-ovlab-asset", asset);
        event.dataTransfer.effectAllowed = "copy";
      };
      $("assets").append(button);
    }
  }
  if (!visible.length) $("assets").textContent = "No matching assets";
}

function configure() {
  const physics = state.policy.id === "physics";
  $("robot").value = state.scene.robot;
  $("start").textContent = physics ? "Run physics" : state.policy.remote ? "Run task" : "Run preview";
  $("checkpoint").textContent = physics
    ? "Physics only. Task text is recorded. Connect a model to follow instructions."
    : state.policy.remote ? state.policy.checkpoint || "Connected policy service"
    : "Scripted motion. This preview does not interpret task text.";
  if (state.policy.adaptation_suite && state.policy.adaptation_suite !== "LIBERO-Goal") {
    $("checkpoint").textContent += " · Cross-suite probe";
  }
  if (state.scene.robot !== "Mounted Panda") $("checkpoint").textContent += " Model connections require Mounted Panda.";
}

function selectObject(id) {
  const item = state.scene.objects.find(object => object.id === id);
  selected = item?.id;
  for (const button of $("objects").children) {
    button.setAttribute("aria-pressed", String(button.dataset.id === selected));
  }
  for (const field of ["move","posX","posY","posZ","ground","rotate","axis","degrees"]) $(field).disabled = !item;
  $("remove").disabled = !item?.removable;
  $("remove").title = item?.removable ? "Remove object" : "Original task objects can be moved";
  $("posX").value = item ? item.pose[0].toFixed(3) : "";
  $("posY").value = item ? item.pose[1].toFixed(3) : "";
  $("posZ").value = item ? item.pose[2].toFixed(3) : "";
}

function sceneControls() {
  const objects = state.scene.objects;
  $("count").textContent = objects.length;
  $("objects").replaceChildren(...objects.map(item => {
    const button = document.createElement("button");
    button.dataset.id = item.id;
    button.append(objectIcon(item.asset), label(item.id));
    button.onclick = () => {
      if (tool === "orbit") chooseTool("move");
      if (state.view) send("pick", {id:item.id});
      else selectObject(item.id);
    };
    return button;
  }));
  selectObject(state.selected);
  $("snapshot").replaceChildren(...state.snapshots.map(snap => {
    const branch = snap.parent ? snap.id + " ← " + snap.parent : snap.id;
    return new Option(branch + " · " + snap.label, snap.id);
  }));
  $("snapshot").value = state.snapshot;
  $("snapshotInfo").textContent = "Current branch · " + state.snapshot;
}

function chunk(state) {
  const prediction = state.prediction;
  const actions = prediction?.actions || [];
  const count = actions.length || state.policy.horizon;
  const position = state.scene.eef_position;
  $("actionTitle").textContent = count ? "Action sequence" : "End-effector position";
  $("position").hidden = !!count || !position;
  if (!count && position) {
    for (const [i, axis] of ["X", "Y", "Z"].entries()) $("eef" + axis).textContent = position[i].toFixed(4);
  }
  $("heat").hidden = !count;
  $("explain").textContent = state.policy.remote
    ? "The camera views show the last policy input. The line estimates the remaining translation commands."
    : state.speed === "max" ? "Camera previews refresh on pause at maximum speed."
    : "Camera previews refresh once a second during local playback.";
  $("chunkInfo").textContent = prediction
    ? state.remaining + " of " + count + " actions queued"
    : count ? "Horizon · " + count + " steps" : "No model selected. The arm holds its pose.";
  const key = prediction?.prediction_id || "empty-" + count;
  if (lastChunk !== key) {
    const cells = [];
    for (let i = 0; i < Math.min(count, 16); i++) {
      for (const [j, name] of ["X", "Y", "Z", "Roll", "Pitch", "Yaw", "Gripper"].entries()) {
        const cell = document.createElement("span");
        const value = actions[i]?.[j];
        if (value != null) {
          const color = value < 0 ? "191,107,48" : "20,93,145";
          cell.style.backgroundColor = "rgba(" + color + "," + (.09 + .91 * Math.min(1, Math.abs(value))) + ")";
          cell.title = "Action " + (i + 1) + " · " + name + " " + value.toFixed(3);
        }
        cells.push(cell);
      }
    }
    $("heat").replaceChildren(...cells);
    lastChunk = key;
  }
  Array.from($("heat").children).forEach((cell, i) => {
    cell.classList.toggle("spent", !!prediction && i < (count - state.remaining) * 7);
  });
  const points = state.trajectory.map(([x, y]) => [x * 800, y * 500]);
  $("path").replaceChildren();
  if (points.length) {
    const line = document.createElementNS(svg, "polyline");
    line.setAttribute("points", points.map(point => point.join(",")).join(" "));
    $("path").append(line);
    for (const [x, y] of points) {
      const dot = document.createElementNS(svg, "circle");
      dot.setAttribute("cx", x);
      dot.setAttribute("cy", y);
      dot.setAttribute("r", 2.6);
      $("path").append(dot);
    }
  }
}

function selectClip() {
  const clip = state.recordings.find(item => item.id === $("clip").value);
  if (!clip) return;
  for (const id of ["downloadVideo", "saveReplay"]) {
    $(id).href = clip.url;
    $(id).download = state.session + "-" + clip.id + ".mp4";
  }
  $("replayTitle").textContent = "Mission " + clip.id + " · " + clip.fps + " fps";
}

function updateVideo(previous) {
  // An existing server can still be running when the UI files are upgraded.
  if (!Array.isArray(state.recordings)) {
    $("recordVideo").closest(".recordControls").hidden = true;
    return;
  }
  const fps = state.video_fps;
  const edit = state.phase === "EDIT";
  $("recordVideo").checked = !!fps;
  $("videoFps").disabled = !fps;
  if (fps) $("videoFps").value = String(fps);
  $("videoHint").hidden = !fps;
  $("videoError").hidden = !state.video_error;
  $("videoError").textContent = state.video_error || "";
  $("recording").hidden = edit || !fps || !!state.video_error;
  const paused = state.phase === "PAUSED";
  $("recording").classList.toggle("paused", paused);
  $("recording").textContent = (paused ? "Recording paused" : "REC") + " · " + fps + " fps";
  $("recordings").hidden = !edit || !state.recordings.length;
  if (edit && state.recordings.length && state.recordings.length !== previous?.recordings?.length) {
    $("clip").replaceChildren(...state.recordings.slice().reverse().map(clip =>
      new Option(clip.id + " · " + clip.fps + " fps", clip.id)));
    selectClip();
  }
}

function update(message) {
  const first = !state;
  const previous = state;
  state = message;
  const edit = state.phase === "EDIT";
  if (drag && (previous?.mission_id !== state.mission_id || previous?.live_mode !== state.live_mode)) cancelDrag();
  if (state.view && !drag) {
    const {azimuth,elevation,distance} = state.view;
    camera = {azimuth,elevation,distance};
  }
  const paused = state.phase === "PAUSED";
  if (edit || state.live_mode) {
    for (const id of ["rotateTool","heightField","ground","rotationFields"]) $(id).hidden = !state.view;
  }
  if (first) {
    $("connection").textContent = "Local session";
    for (const button of document.querySelectorAll(".shutdown")) button.disabled = !state.session_models;
    $("connection").className = "on";
    $("robot").replaceChildren(...state.robots.map(name => new Option(name, name)));

    library();
    if (state.live) {
      $("instruction").value = state.instruction;
      $("limit").value = state.live.max_steps;
    }
  }
  if (first || previous.models.length !== state.models.length || previous.policy.id !== state.policy.id ||
      previous.scene.robot !== state.scene.robot) configure();
  if (Array.isArray(state.services)) Connector.update(previous);
  else if (first) error("Restart Playground to load the updated model connector.", true);
  const snapshotsKey = [state.snapshots.length, state.snapshot, state.phase].join("-");
  if (snapshotsKey !== lastSnapshot) {
    sceneControls();
    lastSnapshot = snapshotsKey;
  } else if (state.selected !== previous?.selected || state.live?.interventions !== previous?.live?.interventions) {
    selectObject(state.selected);
  }
  $("controls").disabled = $("speed").disabled = $("after").disabled = false;
  $("robot").disabled = !edit;
  $("liveMode").disabled = state.live_mode == null;
  $("liveMode").checked = !!state.live_mode;
  for (const field of ["configuration","assets","editor","jog","snapshots","setup"]) $(field).disabled = !edit;
  updateVideo(previous);
  $("speed").value = state.speed;
  $("rate").textContent = state.phase === "RUNNING" ? state.step_hz.toFixed(1) + " steps/s" : "";
  $("moveTool").disabled = $("rotateTool").disabled = !edit && !state.live_mode;
  updateTools();
  $("phase").textContent = $("phase").dataset.phase = state.phase;
  $("after").value = state.after_mission;
  $("start").hidden = !edit;
  $("active").hidden = edit;
  if (typeof Criteria !== "undefined" && state.goal_options) Criteria.update();
  else $("criterion").textContent = "Restart Playground to load the criterion builder.";
  $("pause").textContent = paused ? "Resume" : "Pause";
  $("step").disabled = !paused || state.stepping;
  $("instruction").disabled = !edit && !state.policy.dynamic;
  $("revise").hidden = $("flush").parentElement.hidden = !state.policy.dynamic;
  $("pending").textContent = state.pending ? "Queued for the next prediction" : state.waiting ? "Waiting for model…" : "";
  const metrics = state.live || state.last?.metrics;
  $("metricTitle").textContent = state.live ? "Live metrics" : metrics ? "Last run" : "Run metrics";
  $("steps").textContent = metrics ? metrics.steps + " / " + metrics.max_steps : "0";
  $("stepProgress").max = metrics?.max_steps || 1;
  $("stepProgress").value = metrics?.steps || 0;
  if (typeof Fullscreen !== "undefined") Fullscreen.update();
  $("elapsed").textContent = (metrics?.duration_s || 0).toFixed(1) + " s";
  $("p50").textContent = ms(metrics?.latency_p50_ms);
  $("p95").textContent = ms(metrics?.latency_p95_ms);
  $("summary").hidden = !state.last || !edit;
  if (state.last) {
    $("result").textContent = state.last.id + " · " + label(state.last.metrics.outcome);
    $("report").href = state.last.report;
  }
  chunk(state);
  if (drag?.waiting && (state.picked || !state.view)) {
    drag.waiting = false;
    drag.object = state.selected;
    if (drag.released) finishDrag();
    else applyDrag(false);
  }
}

const shutdownDialog = $("shutdownDialog");
for (const button of document.querySelectorAll(".shutdown")) {
  button.onclick = () => {
    $("shutdownInfo").textContent = state.mission_id
      ? "This will stop and save the current mission, finish any recording and close this session."
      : "This will close this session. Saved missions and recordings will stay on disk.";
    const models = state.session_models;
    const current = state.services.find(service => "tcp-" + service.port === state.policy.id);
    const notes = [];
    if (state.deploying) notes.push("Playground will cancel model startup.");
    if (models.length) notes.push("Models to stop · " + models.join(", ") + ".");
    if (current && !models.includes(current.id)) notes.push(current.id + " will keep running.");
    $("shutdownModels").textContent = notes.join(" ") || "Only models started by this session will stop.";
    shutdownDialog.showModal();
  };
}
$("cancelShutdown").onclick = () => shutdownDialog.close();
shutdownDialog.oncancel = event => { if (stopping) event.preventDefault(); };
$("confirmShutdown").onclick = () => {
  send("session.shutdown",{session:state.session});
  $("confirmShutdown").disabled = true;
};

function shutdownStatus(title, info) {
  stopping = true;
  for (const dialog of document.querySelectorAll("dialog[open]")) {
    if (dialog !== shutdownDialog) dialog.close();
  }
  $("shutdownTitle").textContent = title;
  $("shutdownInfo").textContent = info;
  $("shutdownModels").textContent = "";
  $("shutdownActions").hidden = true;
  if (!shutdownDialog.open) shutdownDialog.showModal();
}

socket.onmessage = event => {
  if (stopping) return;
  if (typeof event.data === "string") {
    const message = JSON.parse(event.data);
    if (message.type === "session.stopping") {
      return shutdownStatus("Shutting down Playground…","Finishing any recording and closing services. Each local model can take up to 30 seconds to stop.");
    }
    if (message.type === "goal.preview") return Criteria.preview(message);
    if (message.type === "preview") {
      const owner = previewOwner;
      previewOwner = null;
      if (owner?.hint && owner === drag) {
        $("frame3").hidden = !!message.error;
        drawGizmo(message.position, message.error);
      }
      flushPreview();
      return;
    }
    if (message.type === "resources") return Fullscreen.resources(message);
    if (typeof Connector !== "undefined" && Connector.receive(message)) return;
    if (message.type === "error") {
      if (shutdownDialog.open && $("confirmShutdown").disabled) {
        $("confirmShutdown").disabled = false;
        shutdownDialog.close();
      }
      previewOwner = null;
      cancelDrag();
      error(message.message);
      if (state) configure();
    }
    else update(message);
    return;
  }
  const index = new Uint8Array(event.data, 0, 1)[0];
  if (index === 3 && (!drag || previewOwner !== drag)) return;
  const img = $("frame" + index);
  const old = img.src;
  img.src = URL.createObjectURL(new Blob([event.data.slice(1)], {type:"image/jpeg"}));
  if (old) URL.revokeObjectURL(old);
  if (index === 0) $("busy").hidden = true;
};
socket.onclose = event => {
  cancelDrag();
  $("endpoint").close();
  $("goalBuilder").close();
  for (const button of document.querySelectorAll(".shutdown")) button.disabled = true;
  const stopped = event.code === 1000 && event.reason === "Playground stopped";
  $("connection").textContent = stopped ? "Stopped" : "Offline";
  $("connection").className = "";
  for (const field of document.querySelectorAll("fieldset")) field.disabled = true;
  $("after").disabled = $("speed").disabled = $("robot").disabled = $("liveMode").disabled = true;
  $("busy").hidden = true;
  if (stopped) return shutdownStatus("Playground stopped","You can close this tab. Run ./ovlab playground to start a new session.");
  if (stopping) return shutdownStatus("Shutdown unconfirmed","Check the Playground terminal for details.");
  shutdownDialog.close();
  error(event.reason || "Local session disconnected. Reload to reconnect.", true);
};

function addAsset(asset) {
  const point = slots.find(([x,y]) => state.scene.objects.every(o => Math.hypot(x-o.pose[0], y-o.pose[1]) > .15));
  if (!point) return error("Move or remove an object to free a placement slot.");
  send("scene.add", {asset, x:point[0], y:point[1]});
}
$("filter").oninput = () => { if (state) library(); };
$("robot").onchange = () => send("robot.select", {name:$("robot").value});
$("liveMode").onchange = () => {
  if ($("liveMode").checked && tool === "orbit") tool = "move";
  send("live.set",{enabled:$("liveMode").checked});
};
$("speed").onchange = () => send("engine.speed", {speed:$("speed").value});
if (typeof Connector !== "undefined") Connector.init();
if (typeof Criteria !== "undefined") Criteria.init();
if (typeof Fullscreen !== "undefined") Fullscreen.init();
for (const button of $("jog").children) {
  button.onclick = () => send("robot.jog", {axis:Number(button.dataset.axis), direction:Number(button.dataset.direction)});
}
function drawGizmo(position, warning) {
  const view = state?.view;
  const center = tool !== "orbit" && view?.centers[selected];
  const info = $("poseInfo");
  info.hidden = !center;
  if (!center) {
    if ($("gizmo").childElementCount) $("gizmo").replaceChildren();
    return;
  }
  Gizmo.draw($("gizmo"),view,position || center,tool === "rotate",drag?.handle);
  info.classList.toggle("invalid",!!warning);
  info.textContent = warning || drag?.hint || label(selected);
}
function updateTools() {
  const mode = state?.phase === "EDIT" || state?.live_mode ? tool : "orbit";
  for (const name of ["move","rotate","orbit"]) $(name+"Tool").setAttribute("aria-pressed",String(name === mode));
  $("stage").classList.toggle("orbit", mode === "orbit");
  $("hint").textContent = mode === "orbit" ? "Drag to orbit · Scroll to zoom"
    : !selected || !state.view ? "Select an object · Drag background to orbit · Scroll to zoom"
    : mode === "rotate" ? "Drag a ring to rotate · Shift snaps to 15° · W to move"
    : "Drag arrows or center · Shift snaps to 1 cm · E to rotate";
  if (!drag?.hint) drawGizmo();
}
function chooseTool(name) {
  if (drag || (state?.phase !== "EDIT" && !state?.live_mode)) return;
  tool = name;
  updateTools();
}
for (const name of ["move","rotate","orbit"]) $(name+"Tool").onclick = () => chooseTool(name);
document.addEventListener("keydown", event => {
  if (event.ctrlKey || event.altKey || event.metaKey || document.querySelector("dialog[open]")) return;
  if (event.key === "Escape" && drag) return cancelDrag();
  if (!state?.view || event.target.matches("input,textarea,select")) return;
  if (event.key === "Escape") send("pick",{id:null});
  if (event.key.toLowerCase() === "w") chooseTool("move");
  if (event.key.toLowerCase() === "e") chooseTool("rotate");
});
$("instruction").onkeydown = event => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    $(state.phase === "EDIT" ? "start" : "revise").click();
  }
};
function selectedItem() { return state.scene.objects.find(item => item.id === selected); }
$("move").onclick = () => send("scene.update", {id:selected, x:$("posX").valueAsNumber, y:$("posY").valueAsNumber,
                                                z:state.view ? $("posZ").valueAsNumber : undefined});
$("ground").onclick = () => {
  const [x,y] = selectedItem().pose;
  send("scene.update",{id:selected,x,y});
};
$("rotate").onclick = () => {
  const [x,y,z] = selectedItem().pose;
  send("scene.update",{id:selected,x,y,z:state.view.grounded.includes(selected) ? undefined : z,
                       axis:$("axis").value.toLowerCase(),degrees:$("degrees").valueAsNumber});
};
$("remove").onclick = () => send("scene.remove", {id:selected});
$("save").onclick = () => send("snapshot.save");
$("restore").onclick = () => send("snapshot.restore", {id:$("snapshot").value});
$("after").onchange = () => send("session.set", {after_mission:$("after").value});
$("recordVideo").onchange = $("videoFps").onchange = () => {
  send("video.configure", {fps:$("recordVideo").checked ? Number($("videoFps").value) : 0});
};
$("clip").onchange = selectClip;
$("playVideo").onclick = () => {
  $("playbackError").hidden = true;
  $("player").src = $("downloadVideo").href;
  $("replay").showModal();
  $("player").play().catch(() => { if ($("replay").open) $("playbackError").hidden = false; });
};
$("closeReplay").onclick = () => $("replay").close();
$("replay").onclose = () => {
  $("player").pause();
  $("player").removeAttribute("src");
  $("player").load();
};
$("start").onclick = () => send("mission.start", {text:$("instruction").value, max_steps:$("limit").valueAsNumber});
$("revise").onclick = () => send("mission.update_instruction", {text:$("instruction").value, flush:$("flush").checked});
$("pause").onclick = () => send(state.phase === "PAUSED" ? "mission.resume" : "mission.pause");
$("step").onclick = () => send("mission.step");
$("stop").onclick = () => send("mission.stop");
$("success").onclick = () => send("mission.verdict", {success:true});
$("failure").onclick = () => send("mission.verdict", {success:false});

const stage = $("stage");
new ResizeObserver(() => drawGizmo()).observe(stage);
stage.ondragover = event => {
  if (state?.phase !== "EDIT" || !event.dataTransfer.types.includes("application/x-ovlab-asset")) return;
  event.preventDefault();
  stage.classList.add("over");
};
stage.ondragleave = () => stage.classList.remove("over");
stage.ondrop = event => {
  event.preventDefault();
  stage.classList.remove("over");
  const asset = event.dataTransfer.getData("application/x-ovlab-asset");
  if (state?.phase !== "EDIT" || !state.assets.includes(asset)) return;
  const {x,y} = point(event);
  send("scene.add", {asset, u:x, v:y});
};
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
function point(event) {
  const rect = stage.getBoundingClientRect();
  return {x:clamp((event.clientX - rect.x) / rect.width, 0, 1), y:clamp((event.clientY - rect.y) / rect.height, 0, 1)};
}
function orbit() {
  camera.azimuth %= 360;
  camera.elevation = clamp(camera.elevation, -88, -8);
  camera.distance = clamp(camera.distance, .6, 3.2);
  send("camera.orbit", camera);
}
function zoom(delta) { camera.distance += delta; orbit(); }
$("zoomIn").onclick = () => zoom(-.16);
$("zoomOut").onclick = () => zoom(.16);
$("resetView").onclick = () => { camera = {...initialCamera}; orbit(); };
stage.onwheel = e => { e.preventDefault(); if (!drag) zoom(Math.sign(e.deltaY) * .09); };
stage.onpointerdown = e => {
  if (!state || e.button !== 0 || drag || !$("busy").hidden) return;
  const handle = e.target.closest("[data-handle]")?.dataset.handle;
  stage.setPointerCapture(e.pointerId);
  const start = point(e);
  drag = {start, end:start, camera:{...camera}, pointer:e.pointerId, handle,
          object:handle ? selected : null, waiting:!handle && (state.phase === "EDIT" || state.live_mode) && tool !== "orbit",
          view:state.view, item:handle ? selectedItem() : null, last:0};
  if (handle && handle !== "xy") $("axis").value = handle.toUpperCase();
  if (drag.waiting) send("pick", start);
};
function flushPreview() {
  if (previewOwner || !drag?.preview) return;
  previewOwner = drag;
  send("scene.preview",drag.preview);
  drag.preview = null;
}
function applyDrag(final) {
  const dx = drag.end.x - drag.start.x, dy = drag.end.y - drag.start.y;
  if (drag.waiting) return;
  if (Math.hypot(dx, dy) < .004) {
    if (drag.hint) {
      drag.preview = drag.hint = null;
      $("frame3").hidden = true;
      drawGizmo();
    }
    return;
  }
  if (drag.object) {
    if (!state.view) {
      if (final) send("scene.update", {id:drag.object, u:drag.end.x, v:drag.end.y});
      return;
    }
    drag.item ||= selectedItem();
    const {command,hint} = Gizmo.transform(drag.view,drag.item,drag.handle || "xy",tool === "rotate",
                                           drag.start,drag.end,drag.snap);
    if (final) send("scene.update",command);
    else {
      drag.hint = hint;
      drag.preview = command;
      flushPreview();
    }
  } else if (final || performance.now() - drag.last > 100) {
    camera.azimuth = drag.camera.azimuth - dx * 200;
    camera.elevation = drag.camera.elevation + dy * 95;
    drag.last = performance.now();
    orbit();
  }
}
function cancelDrag() {
  drag = null;
  $("frame3").hidden = true;
  drawGizmo();
}
function finishDrag() { applyDrag(true); cancelDrag(); }
stage.onpointermove = e => {
  if (drag?.pointer !== e.pointerId || drag.released) return;
  drag.end = point(e);
  drag.snap = e.shiftKey;
  applyDrag(false);
};
stage.onpointerup = e => {
  if (drag?.pointer !== e.pointerId) return;
  drag.end = point(e);
  drag.snap = e.shiftKey;
  drag.released = true;
  if (!drag.waiting) finishDrag();
};
stage.onpointercancel = cancelDrag;
window.addEventListener("blur",cancelDrag);
