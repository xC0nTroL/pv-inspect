"""World 5 – the knowledge-based decision system for PV thermal anomalies.

Input: the detections of the World 3 ensemble for one image (normalised xyxy boxes, scores, classes).
Output: a maintenance report: validated findings, their diagnosis (cause, effect, severity, action),
image-level patterns, one verdict with a priority, the flags that need a human, and an explanation of
every conclusion.

Knowledge lives in `knowledge_base.yaml`, the inference engine in `kbs_engine.py`; this file holds the
rule base (IF-THEN rules, grouped in stages by salience) and the evaluation helpers.

    Stage            salience  rules
    1 validation        100    R1 reject_low_confidence, R2 accept_detection, R3 possible_detection
    2 consistency        80    R4 part_of_larger_fault, R5 single_inside_multi, R6 same_object_conflict
    3 trust              60    R7 low_reliability_class
    4 diagnosis          40    R8 diagnose_finding
    5 patterns           30    R9 hotspot_cluster, R10 multiple_modules_out, R12 diodes_suggest_string_fault
    6 decision           10    R11 image_verdict
"""
from __future__ import annotations

from itertools import permutations
from pathlib import Path

import numpy as np
import yaml

from kbs_engine import Engine, Fact, Rule, WorkingMemory, explain

KB_PATH = Path(__file__).with_name("knowledge_base.yaml")


def load_kb(path: Path = KB_PATH) -> dict:
    kb = yaml.safe_load(path.read_text(encoding="utf-8"))
    kb["level_rank"] = {lvl: i for i, lvl in enumerate(kb["levels"])}
    assert set(kb["classes"]) == set(kb["defects"]), "every class needs an entry under defects"
    return kb


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
def _area(b) -> float:
    return max(b[2] - b[0], 0) * max(b[3] - b[1], 0)


def _inter(a, b) -> float:
    return max(min(a[2], b[2]) - max(a[0], b[0]), 0) * max(min(a[3], b[3]) - max(a[1], b[1]), 0)


def ioa(a, b) -> float:
    """Share of box a lying inside box b."""
    return _inter(a, b) / max(_area(a), 1e-12)


def iou(a, b) -> float:
    i = _inter(a, b)
    return i / max(_area(a) + _area(b) - i, 1e-12)


# --------------------------------------------------------------------------- #
# Rule base
# --------------------------------------------------------------------------- #
def build_rules(kb: dict) -> list[Rule]:
    P, D, rank = kb["parameters"], kb["defects"], kb["level_rank"]
    level = lambda f: rank[D[f["cls"]]["level"]]
    findings = lambda wm: wm.query("finding")
    confirmed = lambda wm: wm.query("finding", status="confirmed")

    def flag(f: Fact, reason: str):
        if reason not in f["flags"]:
            f["flags"].append(reason)

    def new_finding(wm, rule, det, status, flags):
        cls = det["cls"]
        wm.add("finding", rule, [det], cls=cls, score=det["score"], box=det["box"], area=det["area"],
               level=D[cls]["level"], status=status, flags=flags, parts=[], alternative=None)

    # ---- Stage 1: validation of the raw detections ------------------------------------------ #
    def r1_cond(wm):
        return [(d,) for d in wm.query("detection") if d["score"] < P["conf_possible"]]

    def r1_act(wm, d):
        wm.retract(d, "R1")
        return f"rejected {d['cls']} ({d['score']:.2f} < {P['conf_possible']})"

    def r2_cond(wm):
        return [(d,) for d in wm.query("detection") if d["score"] >= P["conf_accept"]]

    def r2_act(wm, d):
        new_finding(wm, "R2", d, "confirmed", [])
        return f"accepted {d['cls']} ({d['score']:.2f})"

    def r3_cond(wm):
        return [(d,) for d in wm.query("detection")
                if P["conf_possible"] <= d["score"] < P["conf_accept"]
                and (D[d["cls"]]["reliability"]["recall"] < P["min_recall_possible"] or d["area"] < P["small_area"])]

    def r3_act(wm, d):
        why = ("class often missed" if D[d["cls"]]["reliability"]["recall"] < P["min_recall_possible"]
               else "small object, often missed")
        new_finding(wm, "R3", d, "possible", [f"possible {d['cls']}: score {d['score']:.2f} below "
                                              f"{P['conf_accept']}, kept because {why}"])
        return f"possible {d['cls']} ({d['score']:.2f}, {why})"

    # ---- Stage 2: consistency between findings ------------------------------------------------ #
    def r4_cond(wm):
        return [(a, b) for a, b in permutations(findings(wm), 2)
                if b["status"] == "confirmed" and level(a) < level(b) and ioa(a["box"], b["box"]) >= P["nested_ioa"]]

    def r4_act(wm, part, whole):
        whole["parts"].append(part["cls"])
        wm.retract(part, "R4")
        return f"{part['cls']} is part of the {whole['level']}-level {whole['cls']}"

    def family(cls):
        return cls.removeprefix("Single").removeprefix("Multi")

    def r5_cond(wm):
        return [(a, b) for a, b in permutations(findings(wm), 2)
                if a["cls"].startswith("Single") and b["cls"].startswith("Multi") and b["status"] == "confirmed"
                and family(a["cls"]) == family(b["cls"]) and ioa(a["box"], b["box"]) >= P["nested_ioa"]]

    def r5_act(wm, single, multi):
        multi["parts"].append(single["cls"])
        wm.retract(single, "R5")
        return f"{single['cls']} is one of the {multi['cls']}"

    def r6_cond(wm):
        return [(a, b) for a, b in permutations(findings(wm), 2)
                if a["cls"] != b["cls"] and (a["score"], -a.id) < (b["score"], -b.id)
                and iou(a["box"], b["box"]) >= P["overlap_iou"]]

    def r6_act(wm, weaker, stronger):
        stronger["alternative"] = weaker["cls"]
        if stronger["status"] == "possible" and weaker["status"] == "confirmed":
            stronger["status"] = "confirmed"
        flag(stronger, f"ambiguous: {stronger['cls']} ({stronger['score']:.2f}) or {weaker['cls']} "
                       f"({weaker['score']:.2f})")
        wm.retract(weaker, "R6")
        return f"same object: kept {stronger['cls']}, dropped {weaker['cls']}"

    # ---- Stage 3: trust in the model ----------------------------------------------------------- #
    def r7_cond(wm):
        return [(f,) for f in confirmed(wm)
                if D[f["cls"]]["reliability"]["precision"] < P["min_precision"] and f["score"] < P["conf_high"]]

    def r7_act(wm, f):
        prec = D[f["cls"]]["reliability"]["precision"]
        flag(f, f"low-reliability class: {f['cls']} detections are right {prec:.0%} of the time; "
                f"confirm the ones scoring below {P['conf_high']}")
        return f"{f['cls']} needs confirmation"

    # ---- Stage 4: diagnosis --------------------------------------------------------------------- #
    def r8_cond(wm):
        return [(f,) for f in findings(wm) if "severity" not in f.attrs]

    def r8_act(wm, f):
        k = D[f["cls"]]
        f.attrs |= dict(severity=k["severity"], impact=k["impact"], action=k["action"],
                        causes=k["probable_causes"], effect=k["effect"])
        return f"{f['cls']}: severity {k['severity']} ({kb['severity_levels'][k['severity']]['name']})"

    # ---- Stage 5: image-level patterns ---------------------------------------------------------- #
    def r9_cond(wm):
        hot = [f for f in confirmed(wm) if f["cls"] in ("SingleHotSpot", "MultiHotSpot")]
        done = wm.query("pattern", name="widespread hotspots")
        return [tuple(hot)] if len(hot) >= P["hotspot_cluster"] and not done else []

    def r9_act(wm, *hot):
        wm.add("pattern", "R9", hot, name="widespread hotspots", severity=3,
               action="hot spots on many cells point to a common cause: clean the array, check shading and test "
                      "for potential-induced degradation (PID)")
        return f"{len(hot)} hotspot findings form a pattern"

    def r10_cond(wm):
        big = [f for f in confirmed(wm) if rank[f["level"]] >= rank["module"]]
        done = wm.query("pattern", name="several modules or strings out")
        return [tuple(big)] if len(big) >= P["module_cluster"] and not done else []

    def r10_act(wm, *big):
        wm.add("pattern", "R10", big, name="several modules or strings out", severity=3,
               action="several modules or strings are out of production: check the shared combiner box, "
                      "fuses and inverter inputs first")
        return f"{len(big)} module/string findings form a pattern"

    def r12_cond(wm):
        md = [f for f in confirmed(wm) if f["cls"] == "MultiDiode"]
        strings = [f for f in confirmed(wm) if f["level"] == "string"]
        done = wm.query("pattern", name="possible string-level fault")
        return [tuple(md)] if len(md) >= P["diode_string_cluster"] and not strings and not done else []

    def r12_act(wm, *md):
        wm.add("pattern", "R12", md, name="possible string-level fault", severity=3,
               action="many modules of the same row show bypassed substrings: measure the string's voltage and "
                      "polarity before replacing diodes",
               flags=[f"{len(md)} MultiDiode findings and no string-level finding: the whole string may be "
                      "reversed or open (a string-level fault is often seen module by module)"])
        return f"{len(md)} MultiDiode findings suggest a string-level fault"

    # ---- Stage 6: decision ----------------------------------------------------------------------- #
    def r11_cond(wm):
        pending = any("severity" not in f.attrs for f in findings(wm))
        return [] if wm.query("verdict") or pending else [()]

    def r11_act(wm):
        conf, poss, pats = confirmed(wm), wm.query("finding", status="possible"), wm.query("pattern")
        items = conf + pats
        severity = max((x["severity"] for x in items), default=0)
        review = sorted({r for f in conf + poss + pats for r in f.get("flags", [])})
        if not conf and not poss:
            status = "no anomaly"
        elif not conf:
            status = "review: possible anomalies only"
        else:
            status = "anomalies, human review needed" if review else "anomalies"
        actions = []
        for x in sorted(items, key=lambda x: -x["severity"]):
            if x["action"] not in actions:
                actions.append(x["action"])
        lvl = kb["severity_levels"].get(severity)
        wm.add("verdict", "R11", conf + poss + pats, severity=severity, status=status,
               priority=lvl["priority"] if lvl else "—", response=lvl["response"] if lvl else "none",
               n_confirmed=len(conf), n_possible=len(poss), needs_review=bool(review), review=review,
               actions=actions)
        return f"verdict: severity {severity}, {status}"

    R = lambda *a: Rule(*a)
    return [
        R("R1", "IF a detection scores below conf_possible THEN reject it", 100, r1_cond, r1_act),
        R("R2", "IF a detection scores at least conf_accept THEN it is a confirmed finding", 100, r2_cond, r2_act),
        R("R3", "IF a detection scores between conf_possible and conf_accept AND its class is often missed or "
                "the object is small THEN it is a possible finding", 100, r3_cond, r3_act),
        R("R4", "IF a finding lies inside a confirmed finding of a larger physical level THEN it is part of it",
          80, r4_cond, r4_act),
        R("R5", "IF a Single-X finding lies inside a confirmed Multi-X finding THEN it is one of them",
          80, r5_cond, r5_act),
        R("R6", "IF two findings of different classes cover the same object THEN keep the stronger one and "
                "flag the ambiguity", 70, r6_cond, r6_act),
        R("R7", "IF a confirmed finding belongs to a low-precision class AND its score is not high THEN it needs "
                "human confirmation", 60, r7_cond, r7_act),
        R("R8", "IF a finding has no diagnosis THEN attach cause, effect, severity and action from the "
                "knowledge base", 40, r8_cond, r8_act),
        R("R9", "IF there are at least hotspot_cluster confirmed hotspot findings THEN report a widespread-hotspot "
                "pattern", 30, r9_cond, r9_act),
        R("R10", "IF there are at least module_cluster confirmed module- or string-level findings THEN report "
                 "a shared-cause pattern", 30, r10_cond, r10_act),
        R("R12", "IF there are at least diode_string_cluster confirmed MultiDiode findings AND no string-level "
                 "finding THEN suspect a string-level fault and ask for a check", 30, r12_cond, r12_act),
        R("R11", "IF every finding is diagnosed THEN decide the image verdict: highest severity, priority, "
                 "review flags and ordered actions", 10, r11_cond, r11_act),
    ]


# --------------------------------------------------------------------------- #
# Running the system
# --------------------------------------------------------------------------- #
def diagnose(boxes, scores, labels, kb: dict | None = None, classes: list[str] | None = None) -> dict:
    """Run the expert system on one image's detections and return the report."""
    kb = kb or load_kb()
    classes = classes or kb["classes"]  # index order of the model's output, NOT the order of `defects`
    wm = WorkingMemory()
    for b, s, l in zip(boxes, scores, labels):
        b = [float(x) for x in b]
        wm.add("detection", cls=classes[int(l)], score=float(s), box=b, area=_area(b))
    engine = Engine(build_rules(kb))
    engine.run(wm)
    verdict = wm.query("verdict")[0]
    return dict(verdict=verdict.attrs, findings=wm.query("finding"), patterns=wm.query("pattern"),
                absorbed=[f for f in wm.facts if f.kind == "finding" and not f.alive],
                trace=engine.trace, wm=wm, verdict_fact=verdict)


def report_text(report: dict) -> str:
    """Human-readable maintenance report of one image."""
    v = report["verdict"]
    out = [f"VERDICT: {v['status']} | severity {v['severity']} | priority {v['priority']} | {v['response']}"]
    groups: dict[tuple, list[Fact]] = {}
    for f in report["findings"]:
        groups.setdefault((f["status"], f["cls"]), []).append(f)
    for (status, cls), fs in sorted(groups.items(), key=lambda kv: (-kv[1][0]["severity"], kv[0])):
        f, scores = fs[0], [x["score"] for x in fs]
        parts = sorted({p for x in fs for p in x["parts"]})
        score = f"score {scores[0]:.2f}" if len(fs) == 1 else f"scores {min(scores):.2f}–{max(scores):.2f}"
        out.append(f"  [{status}] {len(fs)} × {cls}" + (f" (includes {', '.join(parts)})" if parts else "")
                   + f", {score} -> severity {f['severity']}, impact {f['impact']}")
        out.append(f"      effect: {f['effect']}")
        out.append(f"      causes: {'; '.join(f['causes'])}")
    for p in report["patterns"]:
        out.append(f"  [pattern] {p['name']} -> severity {p['severity']}")
    if v["review"]:
        out.append("  NEEDS HUMAN REVIEW:")
        out += [f"    - {r}" for r in v["review"]]
    if v["actions"]:
        out.append("  ACTIONS (most urgent first):")
        out += [f"    {i}. {a}" for i, a in enumerate(v["actions"], 1)]
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# Evaluation helpers
# --------------------------------------------------------------------------- #
def findings_as_arrays(report: dict, classes: list[str], status=("confirmed",)):
    fs = [f for f in report["findings"] if f["status"] in status]
    return (np.array([f["box"] for f in fs], dtype=float).reshape(-1, 4), np.array([f["score"] for f in fs]),
            np.array([classes.index(f["cls"]) for f in fs], dtype=int))


__all__ = ["load_kb", "build_rules", "diagnose", "report_text", "explain", "findings_as_arrays", "ioa", "iou"]
