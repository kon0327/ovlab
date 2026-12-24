"use strict";

const Connector = (() => {
  const precision = q => q === "none" ? "Unquantized" : q;
  const key = row => "tcp-" + row.port;
  let recipes, local, pending, selectedId, closing, step = 0, searching = false, reading = false;

  function selector() {
    const model = $("model");
    const remote = state.models.filter(row => row.remote);
    const options = new Map(state.services.map(row =>
      [key(row), row.id + " · " + precision(row.quantization)]));
    for (const item of remote) {
      if (!options.has(item.id)) options.set(item.id,item.checkpoint || item.name);
    }
    const empty = new Option(options.size ? "No model" : "No deployments available", "physics");
    model.replaceChildren(empty, ...Array.from(options, ([value,name])=>new Option(name,value)));
    model.value = state.policy.remote ? state.policy.id : "physics";
    const panda = state.scene.robot === "Mounted Panda";
    model.disabled = !options.size || !panda;
    $("attach").disabled = !panda || !state.can_deploy || !state.can_connect;
    $("attach").title = panda ? "Start or connect a local deployment" : "Select Mounted Panda in Assets";
    $("previewOption").hidden = state.policy.remote || !state.models.some(row=>row.id === "preview");
    $("previewMode").checked = state.policy.id === "preview";
  }

  function progress(index, message, failed = false) {
    step = index;
    for (const [i,node] of Array.from($("connectSteps").children).entries()) {
      const current = i+1 === index;
      node.className = i+1 < index ? "done" : current ? (failed ? "failed" : "current") : "";
      node.firstElementChild.textContent = i+1 < index ? "✓" : current && failed ? "!" : String(i+1);
      if (current) node.setAttribute("aria-current","step");
      else node.removeAttribute("aria-current");
    }
    $("modelProgress").textContent = failed ? "" : message;
    $("connectError").textContent = failed ? message : "";
  }

  function busy(value) {
    pending = value;
    $("modelSetup").disabled = $("cancelConnect").disabled = $("connect").disabled = value;
    $("endpoint").classList.toggle("connecting",value);
  }

  function existing() {
    const services = state.services;
    if (!services.some(row=>row.id === selectedId)) selectedId = services[0]?.id;
    $("services").replaceChildren(...services.map(row=>{
      const label = document.createElement("label");
      const radio = document.createElement("input");
      radio.type = "radio";
      radio.name = "service";
      radio.checked = row.id === selectedId;
      radio.onchange = () => { selectedId = row.id; progress(0,""); };
      const title = document.createElement("strong");
      title.textContent = row.id;
      const details = document.createElement("small");
      details.textContent = row.project + " · " + precision(row.quantization) + " · Port " + row.port;
      label.append(radio,title,details);
      return label;
    }));
    $("discoveryNote").textContent = searching ? "Looking for local OVLAB deployments…" :
      services.length ? "The connector verifies the service and pairs its port automatically." :
      "No healthy local deployments found. Start a model with Start locally.";
    $("refreshServices").disabled = searching;
    $("connect").disabled = pending || searching || !selectedId;
  }

  function discover() {
    if (pending || searching || state?.phase !== "EDIT" || !state.can_deploy) return;
    searching = true;
    if ($("endpoint").open && !local) existing();
    send("model.discover");
  }

  function recipe() {
    const row = recipes?.find(item => item.target === $("recipe").value);
    const blocked = !row || !!row.error;
    $("weights").hidden = $("launchOptions").hidden = $("precisionField").hidden = blocked;
    $("connect").disabled = blocked || pending;
    const message = recipes ? row?.error || (row ? "" : "No additional deployment configurations available.") : "";
    progress(0, message, !!message);
    if (blocked) return;
    $("precision").replaceChildren(...row.precisions.map(q => new Option(precision(q), q)));
    $("precision").value = row.quantization;
    $("precision").disabled = row.precisions.length === 1;
    $("weightRepo").textContent = row.repo;
    $("weightSource").textContent = [row.source, row.bytes && (row.bytes / 1e9).toFixed(1) + " GB",
      row.revision.length === 40 ? row.revision.slice(0, 10) : row.revision].filter(Boolean).join(" · ");
    $("weightSource").title = row.revision;
    $("weightSuite").textContent = row.suite && row.suite !== "LIBERO-Goal"
      ? "Tuned for " + row.suite + ". This scene uses LIBERO-Goal." : "";
    $("downloads").checked = $("buildImage").checked = false;
    $("downloads").disabled = row.offline;
    $("buildImage").disabled = !row.build;
    $("portHint").textContent = row.alternative
      ? "Port " + row.port + " is busy. A free port will be paired automatically."
      : "Automatic port pairing · preferred port " + row.port;
    $("serviceInfo").textContent = "New models stop when you shut down this Playground session. Closing the tab keeps them running.";
  }

  function mode(start, refresh = true) {
    local = start;
    progress(0,"");
    $("launchMode").setAttribute("aria-pressed",String(local));
    $("attachMode").setAttribute("aria-pressed",String(!local));
    $("existingSettings").hidden = local;
    $("launchSettings").hidden = !local;
    $("connect").textContent = local ? "Start & connect" : "Connect";
    if (!local) {
      existing();
      if (refresh) discover();
    } else {
      if (!recipes && !reading) {
        reading = true;
        $("recipe").replaceChildren(new Option("Reading deployment configurations…",""));
        send("model.catalog");
      }
      recipe();
    }
  }

  function open(service) {
    clearTimeout(closing);
    recipes = null;
    selectedId = service?.id;
    busy(false);
    $("endpoint").showModal();
    mode(!service && !state.services.length, !service);
    if (service) begin();
  }

  function begin() {
    busy(true);
    progress(1,"Checking deployment and configuration…");
    if (local) send("model.launch", {target:$("recipe").value, quantization:$("precision").value,
      download:$("downloads").checked, build:$("buildImage").checked});
    else send("model.attach",{id:selectedId});
  }

  function receive(message) {
    if (message.type === "model.catalog") {
      reading = false;
      recipes = message.rows.filter(row=>!row.running);
      $("recipe").replaceChildren(...recipes.map(row => new Option(
        row.target.startsWith("plugin://") ? row.project + " · default" : row.target, row.target)));
      if (local && !pending) recipe();
    } else if (message.type === "model.progress") {
      progress(message.step,message.message);
    } else if (message.type === "model.connected") {
      progress(4,"Connected · " + message.project + " · Port " + message.port);
      closing = setTimeout(()=>{ $("endpoint").close(); busy(false); },650);
    } else if (message.type === "error") {
      searching = reading = false;
      if (!$("endpoint").open) return false;
      busy(false);
      if (!local) existing();
      progress(step,message.message,true);
    } else return false;
    return true;
  }

  function update(previous) {
    const changed = !previous || JSON.stringify(previous.services) !== JSON.stringify(state.services);
    if (changed || previous.policy.id !== state.policy.id || previous.scene.robot !== state.scene.robot ||
        previous.models.length !== state.models.length) selector();
    if (state.deploying) {
      if (!$("endpoint").open) $("endpoint").showModal();
      busy(true);
      progress(state.deploy_step,state.deploying);
    }
    if (state.discovered || state.phase !== "EDIT") searching = false;
    if ($("endpoint").open && !local && !pending && (changed || state.discovered)) existing();
    if (!previous || (previous.phase !== "EDIT" && state.phase === "EDIT")) discover();
  }

  function init() {
    $("model").onchange = () => {
      const target = $("model").value;
      const service = state.services.find(row => key(row) === target);
      $("model").value = state.policy.remote ? state.policy.id : "physics";
      if (service) open(service);
      else send("model.select", {id:target});
    };
    $("previewMode").onchange = () => send("model.select",{id:$("previewMode").checked ? "preview" : "physics"});
    $("attach").onclick = () => open();
    $("launchMode").onclick = () => mode(true);
    $("attachMode").onclick = () => mode(false);
    $("recipe").onchange = recipe;
    $("refreshServices").onclick = discover;
    $("endpoint").oncancel = event => { if (pending) event.preventDefault(); };
    $("cancelConnect").onclick = () => $("endpoint").close();
    $("connect").onclick = begin;
    setInterval(() => {
      if (!document.hidden && !$("endpoint").open && !drag && socket.readyState === WebSocket.OPEN) discover();
    },15000);
  }
  return {init,receive,update};
})();
