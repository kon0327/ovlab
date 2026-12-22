"use strict";

const Criteria = (() => {
  const predicates = {
    on:"On", inside:"Inside", touching:"Touching", distance:"Distance less than",
    lifted:"Lifted above table", open:"Is open"
  };
  const hints = {
    on:"Contact and alignment on a surface or object",
    inside:"Center inside a drawer or estimated vessel opening",
    touching:"Physical contact between the two objects",
    distance:"Straight-line distance between centers",
    lifted:"Height of the bottom above the table",
    open:"Uses the drawer’s opening threshold"
  };
  const node = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text) n.textContent = text;
    return n;
  };
  const button = (text, cls, click) => {
    const b = node("button",cls,text);
    b.onclick = click;
    return b;
  };
  const field = (name, control) => {
    const wrap = node("label",null,name);
    wrap.append(control);
    return wrap;
  };
  const leaves = group => group.conditions.flatMap(item=>item.conditions ? leaves(item) : [item]);
  const reading = check => (check.cm == null ? "" : check.cm.toFixed(1) + " cm · ") +
    (check.met ? "Met" : "Unmet");
  const display = id => {
    if (!state.goal_options.drawers.includes(id)) return label(id.replace(/_region$/,""));
    const parts = id.replace(/_region$/,"").split("_");
    const level = parts.pop();
    return label(level) + " drawer · " + label(parts.join("_"));
  };
  let draft, revision = 0, timer, lastChecks, lastRun;

  function newRule() {
    const objects = state.goal_options.objects;
    return {object:objects.includes(selected) ? selected : objects[0], predicate:"on", target:""};
  }

  function targets(rule) {
    const {objects, containers, surfaces} = state.goal_options;
    if (rule.predicate === "inside") return containers.filter(id=>id !== rule.object);
    if (rule.predicate === "on") return [...objects,...surfaces].filter(id=>id !== rule.object);
    if (["touching","distance"].includes(rule.predicate)) return objects.filter(id=>id !== rule.object);
    return null;
  }

  function select(cls, options, value, change) {
    const input = node("select",cls);
    for (const [id,title] of options) input.add(new Option(title,id));
    if (!options.some(([id])=>id === value)) {
      const missing = new Option(value ? "Missing · " + display(value) : "Choose target…",value || "");
      missing.disabled = true;
      input.add(missing,0);
    }
    input.value = value || "";
    input.onchange = () => { change(input.value); render(); };
    return input;
  }

  function changePredicate(rule, predicate) {
    rule.predicate = predicate;
    const valid = targets(rule);
    if (!valid) delete rule.target;
    else if (!valid.includes(rule.target)) rule.target = "";
    if (["distance","lifted"].includes(predicate)) rule.cm ??= 5;
    else delete rule.cm;
  }

  function ruleRow(rule, parent) {
    const row = node("div","condition");
    const {objects, drawers} = state.goal_options;
    const subject = select("subject",[...objects,...drawers].map(id=>[id,display(id)]),rule.object,id=>{
      rule.object = id;
      changePredicate(rule, drawers.includes(id) ? "open" : rule.predicate === "open" ? "on" : rule.predicate);
    });
    const options = Object.entries(predicates).filter(([id]) =>
      drawers.includes(rule.object) ? id === "open" : id !== "open" && targets({...rule,predicate:id})?.length !== 0);
    const predicate = select("predicate",options,rule.predicate,id=>changePredicate(rule,id));
    const negate = button("NOT","negate",()=>{
      rule.not = !rule.not;
      negate.setAttribute("aria-pressed",String(rule.not));
      requestPreview();
    });
    negate.setAttribute("aria-pressed",String(!!rule.not));
    negate.title = "Invert this condition";
    const remove = button("×","removeRule",()=>{
      parent.conditions.splice(parent.conditions.indexOf(rule),1);
      if (!parent.conditions.length) draft.conditions.splice(draft.conditions.indexOf(parent),1);
      render();
    });
    remove.setAttribute("aria-label","Remove condition");
    remove.disabled = leaves(draft).length === 1;
    const inputs = node("div","ruleInputs");
    inputs.append(field("Object",subject),field("Condition",predicate));
    const choices = targets(rule);
    if (choices) {
      const target = select("target",choices.map(id=>[id,display(id)]),rule.target,id=>{rule.target = id;});
      inputs.append(field("Target",target));
    }
    if ("cm" in rule) {
      const input = node("input","threshold");
      input.type = "number";
      input.min = "0.1";
      input.max = "300";
      input.step = "any";
      input.value = rule.cm ?? "";
      input.oninput = () => {
        rule.cm = input.value === "" ? null : input.valueAsNumber;
        requestPreview();
      };
      inputs.append(field("cm",input));
    }
    const actions = node("div","ruleActions");
    actions.append(negate,remove);
    inputs.append(actions);
    const guide = node("div","ruleGuide");
    guide.append(node("span",null,hints[rule.predicate]),node("strong","ruleReading"));
    row.append(inputs,guide);
    return row;
  }

  function groupView(group, nested = false) {
    const box = node("div",nested ? "ruleGroup nested" : "ruleGroup");
    const bar = node("div","matchBar");
    const mode = select("match",[["all","All · AND"],["any","Any · OR"]],group.match,id=>{group.match = id;});
    mode.setAttribute("aria-label",nested ? "Match group" : "Match conditions");
    bar.append(node("strong",null,nested ? "Group" : "Match"),mode);
    if (nested) bar.append(button("Remove group","removeGroup",()=>{
      draft.conditions.splice(draft.conditions.indexOf(group),1);
      if (!draft.conditions.length) draft.conditions.push(newRule());
      render();
    }));
    box.append(bar);
    for (const item of group.conditions) {
      box.append(item.conditions ? groupView(item,true) : ruleRow(item,group));
    }
    const add = node("div","addRules");
    add.append(button("+ Condition","addCondition",()=>{
      group.conditions.push(newRule());
      render();
    }));
    if (!nested) add.append(button("+ Group","addGroup",()=>{
      group.conditions.push({match:group.match === "all" ? "any" : "all",conditions:[newRule()]});
      render();
    }));
    if (leaves(draft).length >= 12) for (const b of add.children) b.disabled = true;
    box.append(add);
    return box;
  }

  function requestPreview() {
    clearTimeout(timer);
    revision++;
    $("applyGoal").disabled = true;
    for (const n of document.querySelectorAll(".ruleReading")) n.textContent = "";
    if (leaves(draft).some(rule=>rule.target === "")) {
      $("goalPreview").textContent = "Choose a target for each condition.";
      return;
    }
    $("goalPreview").textContent = "Checking the current scene…";
    timer = setTimeout(()=>send("goal.preview",{goal:draft,revision}),80);
  }

  function preview(message) {
    if (!$("goalBuilder").open || message.revision !== revision) return;
    const status = message.status;
    $("goalPreview").textContent = status.error || (status.met
      ? "Already met. The run can finish on the first step."
      : "Not yet met in this scene.");
    if (status.error) return;
    const checks = leaves(status);
    document.querySelectorAll(".ruleReading").forEach((el,i)=>{
      el.textContent = reading(checks[i]);
      el.classList.toggle("met",checks[i].met);
    });
    $("applyGoal").disabled = false;
  }

  function render() {
    $("goalRules").replaceChildren(groupView(draft));
    requestPreview();
  }

  function init() {
    $("editGoal").onclick = () => {
      draft = state.goal ? structuredClone(state.goal) : {match:"all",conditions:[newRule()]};
      $("manualGoal").hidden = !state.goal;
      render();
      $("goalBuilder").showModal();
    };
    $("goalBuilder").onclose = () => clearTimeout(timer);
    $("cancelGoal").onclick = () => $("goalBuilder").close();
    function save(goal) {
      send("goal.set",{goal});
      $("goalBuilder").close();
    }
    $("manualGoal").onclick = () => save(null);
    $("applyGoal").onclick = () => save(draft);
  }

  function checklist(status) {
    const list = node("ul","goalList");
    for (const item of status.conditions) {
      const li = node("li",item.met ? "met" : "");
      const text = item.label || (item.match === "all" ? "All of" : "Any of");
      li.append(node("span","checkMark",item.met ? "✓" : "○"),node("span",null,text));
      li.setAttribute("aria-label",text + " · " + reading(item));
      if (item.cm != null) li.append(node("span","measure",item.cm.toFixed(1) + " cm"));
      if (item.conditions) li.append(checklist(item));
      list.append(li);
    }
    return list;
  }

  function update() {
    const edit = state.phase === "EDIT", status = state.goal_status;
    $("goalPanel").disabled = false;
    $("editGoal").hidden = !edit;
    $("editGoal").textContent = state.goal ? "Edit" : "Build";
    $("verdict").hidden = edit || !!state.goal;
    $("start").disabled = !!status?.error;
    const final = state.last?.metrics.goal_status;
    $("finalCriteria").hidden = !edit || !final;
    if (final && state.last.id !== lastRun) {
      lastRun = state.last.id;
      $("finalChecks").replaceChildren(checklist(final));
      $("finalCriteria").querySelector("summary").textContent =
        "Final conditions · " + (final.match === "all" ? "All" : "Any") + " · " + (final.met ? "Met" : "Unmet");
    }
    const key = JSON.stringify([status,edit], (name,v) => name === "cm" ? v.toFixed(1) : v);
    if (key === lastChecks) return;
    lastChecks = key;
    $("goalChecks").hidden = !status?.conditions;
    $("criterion").classList.toggle("invalid",!!status?.error);
    if (!status || status.error) {
      $("criterion").textContent = status?.error || "Operator verdict";
      return;
    }
    const mode = status.match === "all" ? "All" : "Any";
    $("criterion").textContent = (edit ? "Scene · " : "") + mode + " · " + (status.met ? (edit ? "Already met" : "Met") : "Unmet");
    $("goalChecks").replaceChildren(checklist(status));
  }
  return {init,update,preview};
})();
