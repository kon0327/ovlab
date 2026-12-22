"""Bounded scene conditions. The simulator supplies object IDs and measurements."""

from copy import deepcopy
import math


MAX_CONDITIONS = 12


def validate(goal, options):
    """Check all references before starting an episode, including negated rules."""
    if goal is None:
        return None
    count = 0

    def group(node, nested=False):
        nonlocal count
        if (not isinstance(node, dict) or set(node) != {"match", "conditions"}
                or node["match"] not in ("all", "any") or not isinstance(node["conditions"], list)
                or not node["conditions"]):
            raise ValueError("Choose All or Any and add at least one condition per group.")
        for rule in node["conditions"]:
            if not isinstance(rule, dict):
                raise ValueError("Expected a condition.")
            if "match" in rule:
                if nested:
                    raise ValueError("Only one level of subgroups is supported.")
                group(rule, True)
                continue
            count += 1
            if count > MAX_CONDITIONS:
                raise ValueError(f"Choose at most {MAX_CONDITIONS} conditions.")
            predicate, subject = rule.get("predicate"), rule.get("object")
            fields = {"predicate", "object", "not"}
            objects = options["objects"]
            if predicate not in ("on", "inside", "touching", "distance", "lifted", "open"):
                raise ValueError("Choose a supported condition.")
            if subject not in (options["drawers"] if predicate == "open" else objects):
                raise ValueError(f"Condition {count} needs a valid object in this scene.")
            if predicate in ("on", "inside", "touching", "distance"):
                fields.add("target")
                targets = objects
                if predicate == "on":
                    targets = objects + options["surfaces"]
                elif predicate == "inside":
                    targets = options["containers"]
                if rule.get("target") not in targets or rule["target"] == subject:
                    raise ValueError(f"Condition {count} needs a different, available target.")
            if predicate in ("distance", "lifted"):
                fields.add("cm")
                cm = rule.get("cm")
                if type(cm) not in (int, float) or not 0.1 <= cm <= 300:
                    raise ValueError("Enter a threshold between 0.1 and 300 cm.")
            if set(rule) - fields or type(rule.get("not", False)) is not bool:
                raise ValueError(f"Invalid fields in condition {count}.")

    group(goal)
    return deepcopy(goal)


def describe(rule):
    def name(key):
        identifier = rule[key]
        if identifier.endswith("_region") and rule["predicate"] in ("open", "inside"):
            identifier = identifier.removesuffix("_region") + "_drawer"
        return identifier.replace("_", " ").capitalize()

    predicate = rule["predicate"]
    text = name("object")
    if predicate == "distance":
        text += f" less than {rule['cm']:g} cm from {name('target')}"
    elif predicate == "lifted":
        text += f" more than {rule['cm']:g} cm above table"
    elif predicate == "open":
        text += " is open"
    else:
        text += f" {predicate} {name('target')}"
    return f"NOT ({text})" if rule.get("not") else text


def evaluate(goal, measure):
    """Return all readings so even a short-circuited branch has live feedback."""
    if goal is None:
        return None
    checks = []
    for rule in goal["conditions"]:
        if "match" in rule:
            checks.append(evaluate(rule, measure))
            continue
        value = measure(rule)
        check = {"label": describe(rule)}
        if "cm" in rule:
            if not math.isfinite(value):
                raise ValueError("Invalid scene measurement.")
            check["cm"] = float(value)
            value = value < rule["cm"] if rule["predicate"] == "distance" else value > rule["cm"]
        check["met"] = bool(value) != rule.get("not", False)
        checks.append(check)
    combine = all if goal["match"] == "all" else any
    return {"match": goal["match"], "conditions": checks, "met": combine(item["met"] for item in checks)}
