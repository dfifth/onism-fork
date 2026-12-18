"""Own or call the frontier: one deterministic decision per workflow, each judged on what decides that kind of work.

The rules, in order, for each workflow type (advisor_workflows) and, inside it, each kind of task:

1. Benchmarks from the task. Each request's task label maps to a public benchmark family (extraction, classification, code,
   ...); agent work maps to agentic and code benchmarks. A label with no family falls back to the workflow's families.
2. Against your current model. The open model is compared with the model you use now on the same benchmarks. When the
   bundled table has no scores for it (some providers are left out by repository policy), the reference is the median of the
   closed models priced within a factor of two of it; failing that, the median of all closed models. Never the best of each.
3. A bar set by the work. Routine tasks (Onism's routine flag: a trusted label or a repeated template) need an owned model
   within ROUTINE points of the reference. Other work within GAP; work where one failure is expensive (tool loops of LONG_LOOP
   calls or more at the 90th percentile, a planner, writing with a tenth or more correcting prompts) within STRICT.
   A quality check measured on your own requests (profile `outcomes`, local route) replaces the public comparison for its
   task: it passes when its success rate reaches `minimum_success` (0.9 when not stated).
4. Context needed, not carried. Each session is split into tasks at pauses over TASK_GAP; a task needs the session's
   starting context plus what the task itself adds, never more than it carried. An owned model covers the tasks whose
   needed context fits its window.
5. Own, split or frontier. Among the open models that pass the bar, the one covering the most requests, then the smallest.
   It covers OWN_ALL or more of the workflow's requests: own. SPLIT_MIN or more: split (own what fits, frontier the rest).
   Less: frontier.
6. Cost. A model that fits the computer Onism ran on (detected, or stated in the profile) costs its power and upkeep
   (`local_monthly`, stated or not). Otherwise `purchase` and `local_monthly` from the profile are compared with what the
   covered work costs you; without them, when that work costs at least MIN_OWN a month, the cheapest machine that holds
   the model at public prices (renting for the hours you work, or buying; advisor_machines) must cost less, and otherwise
   it is frontier. Metered savings use the actual covered requests. Retained subscriptions have no avoidable
   cost. Only coverage of every request supports a conditional plan cancellation.
7. Training. TRAIN_MIN repeats of one routine template point at training a small model on that task. Its base is the
   smallest open model that fits; its gap on general benchmarks does not matter, since it is trained for one task, and
   `onism check-quality` measures it. In agent work, TOOL_MIN tool calls of which three tools make 80% point at a narrow
   tool-use specialist, which must close the agentic gap shown.

Every verdict is HEURISTIC until a quality check runs on your own requests. Thresholds are round values, stated, not derived.
"""
import math
import re
import statistics
from collections import Counter, defaultdict

from . import advisor_confidence, advisor_hardware, advisor_machines, advisor_speed, advisor_votes, portfolio
from .advisor_agent import _tool
from .advisor_agentcost import kind
from .advisor_bars import (CORRECTIONS, DEFAULT_SUCCESS, GAP, JUDGED, LONG_LOOP, MINOR, MIN_BASE, MIN_OWN, MIN_PEERS,
                           OWN_ALL, PEERS, PEER_DAYS, ROUTINE, SPLIT_MIN, STRICT, TASK_GAP, WORKSTATION)
# Bars the hand-off and training modules use, still readable here as advisor_decide.<NAME>.
from .advisor_bars import (BOSS_EXTRA, CORRECTIONS_MIN, KEEP_MIN, MAX_STEP, MIN_HANDOFF, MIN_HOLDOUT,  # noqa: F401
                           MIN_OUTPUT, MIN_TRAIN, SUBAGENT_BASE, SUBAGENT_FAMILIES, SUMMARY_HIGH, SUMMARY_LOW, TOOL_MIN,
                           TRAIN_MIN, TRAIN_REACH)
from .advisor_offload import _missing_reference, offload, _p90, _pull, _short_id, _tag, _tier
from .advisor_offload import _saving_span  # noqa: F401 - read by tests as advisor_decide._saving_span
from .advisor_training import _training
from .advisor_workflows import SUBAGENT, _type
from .stats import cp_lower

Q4_BITS = 4.85
GIB = 1024 ** 3


def _speed(bench, model, local, hw, memory, machine, covered, sessions):
    """How fast the owned model would run where the answer puts it: this computer when it fits, else the machine priced
    for it. (estimate, None) or (None, why not). Speed never changes a verdict; it can make one less sure."""
    if local and model in advisor_hardware.MODELS:
        spec = advisor_hardware.MODELS[model]
        total, active = spec["parameters_billion"], spec.get("active_parameters_billion") or spec["parameters_billion"]
        weights = spec["download_gb"] * 1e9 / GIB * active / total
        kv = 2 * spec["layers"] * spec["kv_heads"] * spec["head_dim"] * 2
        shape = dict(params_b=active, kv_bytes=kv, attention_layers=spec["layers"], moe=False)
    elif model in bench.hosted:
        record = bench.hosted[model]
        rec = bench.open_index.get((record.get("huggingface") or "").lower()) or {}
        params, kv = _params(record, bench.open_index)
        if not params:
            return None, "the model's size is not known"
        arch = rec.get("architecture") or {}
        weights = params * 1e9 * Q4_BITS / 8 / GIB
        shape = dict(params_b=params, kv_bytes=kv, attention_layers=arch.get("attention_layers") or arch.get("layers"),
                     moe=bool(arch.get("experts")))
    else:
        return None, "the model's size is not known"
    kv_factor = advisor_hardware.KV_BYTES[hw.get("kv_cache", "f16")] / 2 if hw else 1.0
    best = (machine or {}).get("cheapest")
    if best:   # the machine priced for this work: one or more identical GPUs
        name = best.get("gpu") or re.sub(r"^an? (PC|workstation) with (an?|two) |\s\d+ GB$", "", best["name"])
        ref = advisor_speed.lookup(name, "CUDA" if re.search(r"rtx|^[ahlb]\d", name, re.I) else None)
        where = f"on {best['name']}"
        if not ref:
            return None, f"{name} is not on the public llama.cpp boards Onism carries"
    elif hw:
        ref, why = advisor_speed.device(hw, advisor_hardware.place(hw, memory + 1)["placement"] if memory else None)
        where = "on this computer"
        if not ref:
            return None, why
    else:
        return None, "no machine is known"
    return advisor_speed.estimate(ref, weights, calls=covered, sessions=sessions, kv_factor=kv_factor, where=where, **shape), None


def _scores(table):
    out = defaultdict(dict)
    for r in table.get("scores", ()):
        if isinstance(r.get("v"), (int, float)):
            out[r["m"]][r["b"]] = max(r["v"], out[r["m"]].get(r["b"], -math.inf))
    return out


def _params(record, open_index):
    rec = open_index.get((record.get("huggingface") or "").lower())
    if rec and rec.get("parameters_billion"):
        return rec["parameters_billion"], rec.get("kv_bytes_per_token_fp16")
    total = re.findall(r"(?<![\w.])(\d+(?:\.\d+)?)[bB](?![a-zA-Z])", record["id"])
    return (float(total[0]), None) if total else (None, None)


def needed_context(sessions):
    """(context needed per task, context carried per request) over `sessions` (lists of calls in time order)."""
    needed, carried = [], []
    for rows in sessions:
        if not rows:
            continue
        base = start = peak = rows[0].input_tokens
        previous = rows[0].timestamp
        for c in rows[1:]:
            if c.timestamp is not None and previous is not None and c.timestamp - previous > TASK_GAP:
                needed.append(min(peak, base + max(0, peak - start)))
                start = peak = c.input_tokens
            peak = max(peak, c.input_tokens)
            previous = c.timestamp if c.timestamp is not None else previous
        needed.append(min(peak, base + max(0, peak - start)))   # never more than the task carried at its largest
        carried.extend(c.input_tokens for c in rows)
    return needed, carried


def task_needs(sessions):
    """The needed context of the task each request belongs to, per request (same order as the flattened sessions)."""
    out = []
    for rows in sessions:
        if not rows:
            continue
        base = start = peak = rows[0].input_tokens
        previous, members = rows[0].timestamp, [0]
        for j, c in enumerate(rows[1:], 1):
            if c.timestamp is not None and previous is not None and c.timestamp - previous > TASK_GAP:
                out.extend([min(peak, base + max(0, peak - start))] * len(members))
                start = peak = c.input_tokens
                members = []
            members.append(j)
            peak = max(peak, c.input_tokens)
            previous = c.timestamp if c.timestamp is not None else previous
        out.extend([min(peak, base + max(0, peak - start))] * len(members))
    return out


def _loops(sessions):
    lengths = []
    for rows in sessions:
        run = 0
        for c in rows:
            if _tool(c.output) is not None:
                run += 1
            elif run:
                lengths.append(run)
                run = 0
        if run:
            lengths.append(run)
    return lengths


class _Bench:
    def __init__(self, snapshot, table, catalog):
        self.table, self.scores = table, _scores(table)
        self.labels = table.get("_labels") or {}
        self.hosted = {h["id"]: h for h in snapshot.get("hosted", [])}
        self.open_index = {(o.get("huggingface") or "").lower(): o for o in snapshot.get("open_weights", []) if o.get("huggingface")}
        self.closed = [m for m, h in self.hosted.items() if not h.get("open_weight") and m in self.scores]
        self.owned = [m for m, h in self.hosted.items() if h.get("open_weight") and m in self.scores]
        self.catalog = catalog or {}
        self.votes, self.votes_source = advisor_votes.load()

    def price(self, model):
        spec = self.catalog.get(model) or {}
        if spec.get("output") is not None:
            return spec["output"]
        h = self.hosted.get(model) or {}
        return (h.get("price") or {}).get("output")

    def reference(self, incumbent, bench):
        """benchmark -> score of what you use now, and how that reference was made. When the table has no scores for your
        model: the median of contemporary closed models priced like it (released within PEER_DAYS of it, or of the table
        date), on benchmarks where at least MIN_PEERS of them have scores. Never older models, never the best of each."""
        if incumbent in self.scores and any(b in self.scores[incumbent] for b in bench):
            return {b: self.scores[incumbent][b] for b in bench if b in self.scores[incumbent]}, f"your current model ({incumbent})"
        price = self.price(incumbent)
        anchor = _day((self.hosted.get(incumbent) or {}).get("released")) or (_day(self.table.get("retrieved")) or 0) - PEER_DAYS // 2
        peers = [m for m in self.closed
                 if (not price or (self.price(m) and price / PEERS <= self.price(m) <= price * PEERS))
                 and _day(self.hosted[m].get("released")) is not None and abs(_day(self.hosted[m].get("released")) - anchor) <= PEER_DAYS]
        ref = {}
        for b in bench:
            values = [self.scores[m][b] for m in peers if b in self.scores[m]]
            if len(values) >= MIN_PEERS:
                ref[b] = statistics.median(values)
        return ref, (f"the median of closed models priced like {incumbent} and released within a year of it" if price else
                     f"the median of recent closed models ({incumbent} has no listed price to match)")

    def strict_reference(self, incumbent, bench):
        """A stricter stand-in when no fair reference exists: the best closed model released within PEER_DAYS of yours, of any
        price, on benchmarks where at least MIN_PEERS of them have scores. An open model that comes within the bar of the best
        closed model of its time comes within it of yours too, so passing it decides; failing it decides nothing."""
        anchor = _day((self.hosted.get(incumbent) or {}).get("released")) or (_day(self.table.get("retrieved")) or 0) - PEER_DAYS // 2
        peers = [m for m in self.closed if _day(self.hosted[m].get("released")) is not None
                 and abs(_day(self.hosted[m].get("released")) - anchor) <= PEER_DAYS]
        ref = {}
        for b in bench:
            values = [self.scores[m][b] for m in peers if b in self.scores[m]]
            if len(values) >= MIN_PEERS:
                ref[b] = max(values)
        return ref, f"the best closed model released within a year of {incumbent} (a stricter bar, since no fair one exists)"

    def families(self, task, default):
        fam = self.labels.get(task)
        return (fam,) if fam and fam in self.table.get("families", {}) else tuple(f for f in default if f in self.table.get("families", {}))

    def run_tag(self, model):
        """(tag, source) that a local runtime can pull for `model` at the quantization the memory screen assumes, or (None, None).
        A bundled build keeps its own tag. Another open model uses the most downloaded GGUF conversion with a Q4_K_M file, which
        Ollama pulls as hf.co/REPO:Q4_K_M: a third-party conversion, so its card and license are the reader's to check."""
        if model in advisor_hardware.LOCALS:
            return model, None
        rec = self.open_index.get(((self.hosted.get(model) or {}).get("huggingface") or "").lower()) or {}
        for repo in sorted(rec.get("gguf_repos") or [], key=lambda r: -(r.get("downloads") or 0)):
            name = repo.get("repo")
            if (repo.get("validated") is not False and isinstance((repo.get("files") or {}).get("Q4_K_M"), int)
                    and isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", name)):
                return f"hf.co/{name}:Q4_K_M", f"a third-party GGUF conversion ({name}): check its card and license"
        return None, None

    def memory(self, model, context):
        params, kv = _params(self.hosted[model], self.open_index)
        if not params:
            return None, False
        return params * 1e9 * Q4_BITS / 8 / GIB + (kv * context / GIB if kv else 0), bool(kv)

    def small_here(self, hw, context, largest=False):
        """The smallest open model of at least MIN_BASE billion parameters whose window holds `context` and that fits this
        computer with its cache, or None. A candidate to measure, not a recommendation."""
        options = []
        for m in self.owned:
            params, _ = _params(self.hosted[m], self.open_index)
            if not params or params < MIN_BASE or (self.hosted[m].get("context") or 0) < context:
                continue
            need = self.memory(m, context)[0]
            if need and hw and advisor_hardware.place(hw, need + 1)["status"] == "LIKELY_USABLE":
                options.append((params, m))
        return (max(options) if largest else min(options))[1] if options else None

    def gap(self, model, fams, ref):
        bench = [b for f in fams for b in self.table["families"][f]["benchmarks"]]
        need = max((self.table["families"][f]["min_benchmarks"] for f in fams), default=math.inf)
        shared = [b for b in bench if b in self.scores[model] and b in ref]
        if len(shared) < need:
            return None, shared
        return statistics.fmean(self.scores[model][b] - ref[b] for b in shared), shared


def _day(value):
    """Days since 2000-01-01 of an ISO date, or None."""
    from datetime import date
    try:
        return (date.fromisoformat(str(value)[:10]) - date(2000, 1, 1)).days
    except ValueError:
        return None


def _measured(p, task):
    """(model, rate, passes) of a quality check on your own requests for this task on a local model, else None. It passes when
    the one-sided 95% lower bound clears the bar, not the rate itself: 28 of 30 is 93%, but its lower bound is about 80%. Counts
    from a test double (provenance "simulated") are fixtures, never a measurement, so they decide nothing."""
    bar = p.get("minimum_success", DEFAULT_SUCCESS)
    for o in p.get("outcomes") or ():
        if (isinstance(o, dict) and o.get("task") == task and o.get("route") == "local" and o.get("total")
                and o.get("provenance") != "simulated"):
            rate = o["successes"] / o["total"]
            lower = o.get("lower")
            if lower is None:
                lower = cp_lower(o["successes"], o["total"], .05)
            return o["model"], rate, lower >= bar, lower
    return None


def _judge(name, sessions, idx, calls, rows, bench, money, owning, extra, p, hw, costs):
    def compare(ids, local=None):
        return costs.compare(ids, local, money if len(ids) == len(idx) else None)

    def value(ids):
        bill = compare(ids)
        return bill["covered_api"] if bill["basis"] == "list estimate" else bill["avoidable"]

    spec = JUDGED[name]
    flat = [c for s in sessions for c in s]
    needs = task_needs(sessions)
    needed, carried = needed_context(sessions)
    reasons = [f"Your logs: {len(idx):,} requests in {len(sessions)} session(s) of {spec['label']}. They carry a median "
               f"{int(statistics.median(carried)):,} tokens of context (90th percentile {_p90(carried):,}); a new session per task "
               f"would need about {int(statistics.median(needed)):,} (90th percentile {_p90(needed):,})."]
    strict, why = False, None
    loops = _loops(sessions)
    if name in ("agent: build and run", "planner"):
        p90_loop = _p90(loops)
        reasons.append(f"Tool loops: 90th percentile {p90_loop} calls in a row, longest {max(loops) if loops else 0}; "
                       f"{sum(kind(c) == 'edit' for c in flat):,} edits and {sum(kind(c) == 'run' for c in flat):,} commands run.")
        if name == "planner" or p90_loop >= LONG_LOOP:
            strict = True
            why = "the planner decides what every subagent does" if name == "planner" else f"loops of {p90_loop} or more steps repeat on a single failure"
    elif name == "conversation and writing":
        corrected = sum(bool(rows[i].get("correction")) for i in idx)
        reasons.append(f"Writing: median answer {int(statistics.median(c.output_tokens for c in flat)):,} tokens; {corrected:,} of "
                       f"{len(idx):,} prompts correct an earlier answer.")
        if corrected >= CORRECTIONS * len(idx):
            strict, why = True, "you correct a tenth or more of the answers"
    elif name == "subagents":
        reasons.append(f"Subagent steps: median answer {int(statistics.median(c.output_tokens for c in flat)):,} tokens.")
    reasons.extend(extra)
    # Group the requests by task: each group gets its own benchmarks, reference and bar.
    groups = defaultdict(list)
    for j, i in enumerate(idx):
        task = "agent" if spec["agent"] else rows[i]["task"]
        groups[task].append(j)
    incumbent = Counter(c.model for c in flat).most_common(1)[0][0]
    covered = [False] * len(idx)
    to_measure = [False] * len(idx)
    chosen, notes, trial, minor, bars, plain = {}, [], {}, [], {}, {}
    deciding = []   # for each part Onism cannot settle yet: the public score that is missing and the result that would flip it
    for task, members in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        routine = sum(rows[idx[j]]["routine"] for j in members) >= 0.5 * len(members) and not spec["agent"]
        elevated = sum(rows[idx[j]].get("difficulty") == "elevated" for j in members) >= 0.5 * len(members)
        bar = STRICT if strict or elevated else ROUTINE if routine else GAP
        measured = _measured(p, task)
        fams = (tuple(f for f in spec["families"] if f in bench.table.get("families", {})) if spec["agent"]
                else bench.families(task, spec["families"]))
        bars[task] = bar
        candidates = []
        if measured and measured[2]:
            model = measured[0]
            local = advisor_hardware.MODELS.get(model, {})
            window = local.get("context") or (bench.hosted.get(model) or {}).get("context") or 0
            fits = sum(needs[j] <= window for j in members)
            candidates.append((fits, -(local.get("download_gb") or 0), model, None, None, window,
                               f"measured on your own requests: {measured[1]:.0%} success on {task}, at least {measured[3]:.0%} with 95% confidence "
                               f"(bar {p.get('minimum_success', DEFAULT_SUCCESS):.0%})"))
        else:
            if measured:
                notes.append(f"{task}: the quality check on your own requests ({measured[0]}, {measured[1]:.0%}, at least "
                             f"{measured[3]:.0%} with 95% confidence) is below the bar.")
            closest = None
            bench_ids = [b for f in fams for b in bench.table["families"][f]["benchmarks"]]
            ref, ref_label = bench.reference(incumbent, bench_ids)
            strict_ref = None
            if not ref:
                strict_ref, strict_label = bench.strict_reference(incumbent, bench_ids)
                if strict_ref and any(bench.gap(m, fams, strict_ref)[0] is not None and bench.gap(m, fams, strict_ref)[0] >= -bar
                                      for m in bench.owned):
                    ref, ref_label = strict_ref, strict_label   # an open model passes even the stricter bar: that decides it
            if not ref:
                missing = _missing_reference(bench, incumbent, fams, bench_ids, strict_ref)
                if not plain:
                    plain.update(task=task, requests=len(members), bar=bar, why=why, model=None, gap=None, passes=False,
                                 measured=False, no_reference=True)
                note = (f"{task} ({len(members):,} requests): no fair public reference for {incumbent} on {', '.join(fams) or 'mapped'} "
                        f"benchmarks: {missing['missing']}.")
                # A check on your own requests below the bar settles it: frontier, with nothing left to measure.
                local = bench.small_here(hw, max(needs[j] for j in members)) if routine and not elevated and not measured else None
                if missing.get("closest"):
                    c = missing["closest"]
                    note += (f" Against {strict_label}, the closest open model, {c['model']}, is {-c['gap'] * 100:.0f} points lower, "
                             f"more than the {bar * 100:.0f} this work allows; that stricter bar cannot rule it out.")
                if local:
                    for j in members:
                        to_measure[j] = True
                    trial[task] = local
                    deciding.append(dict(about=task, requests=len(members), flips_to="own", missing=missing["missing"],
                                         short_missing=f"a public {missing['names']} score for {_short_id(incumbent)}",
                                         short_flip=(f"if an open model that fits your computer comes within {bar * 100:.0f} "
                                                     f"points of it, run your own model for your {task} requests"),
                                         public=f"if a public score shows an open model that fits within {bar * 100:.0f} points of "
                                                f"{incumbent} (or of closed models priced like it) on {missing['names']}, these "
                                                "requests move to your own model",
                                         test=dict(model=local, task=task, bar=p.get("minimum_success", DEFAULT_SUCCESS),
                                                   **_pull(bench, local),
                                                   command=f"onism check-quality LOGS --candidate {_tag(bench, local)} "
                                                           f"--catalog-id {local} --out quality",
                                                   then="onism analyze LOGS --validation quality/validation.json",
                                                   flips=f"if {_short_id(local)} succeeds on at least "
                                                         f"{p.get('minimum_success', DEFAULT_SUCCESS):.0%} of your {task} requests "
                                                         "(95% lower bound), they move to your own model; if not, they stay on the "
                                                         "frontier")))
                    note += (f" It is routine work, and {local} fits the computer Onism ran on, so a public score, or a test on "
                             "your own requests, would decide it.")
                else:
                    note += " Until a public score exists it stays on the frontier."
                (notes if len(members) >= MINOR * len(idx) else minor).append((task, len(members), "measure" if local else "frontier", note))
                continue
            closest = None
            ranked, short_window, every, vetoed = [], 0, [], []
            for m in bench.owned:
                gap, shared = bench.gap(m, fams, ref)
                if gap is not None:
                    every.append((gap, m, bench.hosted[m].get("context") or 0))
                holds = (bench.hosted[m].get("context") or 0) >= max(needs[j] for j in members)
                if gap is not None and holds:
                    ranked.append((gap, m))
                elif gap is not None:
                    short_window += 1
                if gap is not None and holds and (closest is None or gap > closest[0]):
                    closest = (gap, m, shared)
                if gap is None or gap < -bar:
                    continue
                window = bench.hosted[m].get("context") or 0
                fits = sum(needs[j] <= window for j in members)
                if not fits:
                    continue   # a model that holds none of these tasks is no candidate for them
                vote = advisor_votes.against(bench.votes, m, incumbent, task, spec["agent"])
                if advisor_votes.contradicts(vote, bar):
                    vetoed.append((gap, m, vote))   # the benchmarks pass it, people's votes on real prompts do not
                    continue
                mem = bench.memory(m, statistics.median([needs[j] for j in members]))[0] or math.inf
                names = ", ".join(f"{bench.table['benchmarks'][b]['name']} {bench.scores[m][b]:.2f} vs {ref[b]:.2f}" for b in shared[:3])
                candidates.append((fits, -mem, m, gap, shared, window,
                                   f"{gap * 100:+.1f} points against {ref_label} on {len(shared)} public benchmark(s): {names}"))
        if not plain:   # the largest task group: what a plain summary explains
            top = max(candidates) if candidates else None
            if not measured:
                median_need = int(statistics.median([needs[j] for j in members]))
                plain["contenders"] = [dict(model=m, gap=round(g, 4), tier=_tier(bench.memory(m, median_need)[0])
                                            if bench.memory(m, median_need)[0] else None) for g, m in sorted(ranked, reverse=True)[:3]]
                plain["short_window"] = short_window
                desk = [(g, m, bench.memory(m, median_need)[0]) for g, m, window in every if window >= median_need]
                desk = [x for x in desk if x[2] and x[2] <= WORKSTATION]
                small = [(g, m, bench.memory(m, min(window, median_need))[0], window) for g, m, window in every]
                small = [x for x in small if x[2] and x[2] <= WORKSTATION]
                if small and not desk:
                    g, m, mem, window = max(small)
                    plain["workstation_short"] = dict(model=m, gap=round(g, 4), tier=_tier(mem), window=window)
                if desk:
                    g, m, mem = max(desk)
                    window = bench.hosted[m].get("context") or 0
                    plain["workstation"] = dict(model=m, gap=round(g, 4), memory_gib=round(mem, 1), tier=_tier(mem), window=window,
                                                holds=round(sum(needs[j] <= window for j in members) / len(members), 4))
                plain["widest"] = max(needs[j] for j in members)
            plain.update(task=task, requests=len(members), bar=bar, why=why,
                         model=(top[2] if top else (closest[1] if not measured and closest else None)),
                         gap=(top[3] if top else (closest[0] if not measured and closest else None)),
                         passes=bool(top), measured=bool(measured and measured[2]), no_reference=False)
        if not candidates and vetoed and not measured:
            gap, m, vote = max(vetoed, key=lambda x: x[0])
            for j in members:
                to_measure[j] = True
            trial[task] = m
            said = (f"{_short_id(incumbent)} wins about {vote['share']:.0%} of people's votes against {_short_id(m)} on "
                    f"{vote['words']} (public Arena votes on real prompts)")
            deciding.append(dict(about=task, requests=len(members), flips_to="own", conflict=True, model=m,
                                 missing=f"agreement between public benchmarks and people's votes: {m} is {gap * 100:+.1f} points "
                                         f"against {ref_label} on benchmarks, but {said}",
                                 short_missing=f"agreement between benchmarks and people's votes ({said})",
                                 short_flip=f"a test on your own {task} requests decides whether {_short_id(m)} is enough",
                                 public=f"if newer votes put {_short_id(m)} within {bar * 100:.0f} points of an even split with "
                                        f"{_short_id(incumbent)}, or a test on your own requests passes, these requests move to your own model",
                                 test=dict(model=m, task=task, bar=p.get("minimum_success", DEFAULT_SUCCESS), **_pull(bench, m),
                                           command=f"onism check-quality LOGS --candidate {_tag(bench, m)} --catalog-id {m} --out quality",
                                           then="onism analyze LOGS --validation quality/validation.json",
                                           flips=f"if {_short_id(m)} succeeds on at least {p.get('minimum_success', DEFAULT_SUCCESS):.0%} "
                                                 f"of your {task} requests (95% lower bound), they move to your own model; if not, they "
                                                 "stay on the frontier")))
            line = (f"{task} ({len(members):,} requests, bar {bar * 100:.0f} points): {m} passes on public benchmarks "
                    f"({gap * 100:+.1f} points against {ref_label}), but {said}, more than the {50 + bar * 100:.0f}% this bar "
                    "allows even at the edges of the vote intervals. Public evidence disagrees, so a test on your own requests decides.")
            (notes if len(members) >= MINOR * len(idx) else minor).append((task, len(members), "measure", line))
            continue
        if not candidates:
            near = ""
            if not measured and closest:
                names = ", ".join(f"{bench.table['benchmarks'][b]['name']} {bench.scores[closest[1]][b]:.2f} vs {ref[b]:.2f}" for b in closest[2][:3])
                near = f"; the closest that holds the context is {closest[1]}, {closest[0] * 100:+.1f} points against {ref_label}: {names}"
            widest = max(needs[j] for j in members)
            if not any((bench.hosted[m].get("context") or 0) >= widest for m in bench.owned):
                line = f"{task} ({len(members):,} requests): no open-weight model in the catalog with public scores has a window of {widest:,} tokens."
            else:
                line = (f"{task} ({len(members):,} requests): no open model comes within {bar * 100:.0f} points of what you use now on "
                        f"{', '.join(fams) or 'mapped'} benchmarks" + (f" (the limit here because {why})" if why else "") + near + ".")
            (notes if len(members) >= MINOR * len(idx) else minor).append((task, len(members), "frontier", line))
            continue
        best = max(candidates)
        for j in members:
            if needs[j] <= best[5]:
                covered[j] = True
        chosen[task] = best
        line = (f"{task} ({len(members):,} requests, {'elevated difficulty' if elevated else 'routine' if routine else 'not routine'}, "
                f"bar {bar * 100:.0f} points): {best[2]} ({best[5]:,}-token window) holds {best[0]:,} of them; {best[6]}.")
        (notes if len(members) >= MINOR * len(idx) else minor).append((task, len(members), "owned", line))
    reasons.extend(n[3] if isinstance(n, tuple) else n for n in notes)
    if minor:
        owned_minor = [f"{t} {n:,}" for t, n, k, _ in minor if k == "owned"]
        reasons.append(f"Smaller groups, under {MINOR:.0%} of this workflow each ({sum(n for _, n, _, _ in minor):,} requests): "
                       + (f"an owned model passes for {', '.join(owned_minor)}; " if owned_minor else "")
                       + (f"frontier for {', '.join(f'{t} {n:,}' for t, n, k, _ in minor if k == 'frontier')}." if any(k == "frontier" for *_, k, _ in minor) else ""))
    # Each task's own model must fit this computer, or its work must plausibly pay for a machine; otherwise it stays on the frontier.
    for task, best in list(chosen.items()):
        members = groups[task]
        if best[3] is None:   # a measured local build
            mem = (advisor_hardware.MODELS.get(best[2], {}).get("download_gb") or 0) * 1e9 / GIB or None
        else:
            mem = bench.memory(best[2], _p90([needs[j] for j in members]))[0]
        if not mem or (hw and advisor_hardware.place(hw, mem + 1)["status"] == "LIKELY_USABLE"):
            continue
        task_money = value([idx[j] for j in members if covered[j]])
        if task_money is not None and ((owning is not None and owning < task_money) or (owning is None and task_money >= MIN_OWN)):
            continue
        for j in members:
            covered[j] = False
        del chosen[task]
        why_cost = ("some prices are missing" if task_money is None else
                    "the fixed fee would stay the same" if costs.plan is not None and task_money == 0 else
                    f"the covered work is worth only about ${task_money:,.2f} per 30 days at these rates")
        reasons.append(f"{task}: {best[2]} would need about {mem:,.0f} GB ({_tier(mem)}). "
                       f"Keep it hosted because {why_cost}.")
        if plain.get("task") == task:   # the figures behind it, for how sure the answer is
            plain["kept_hosted"] = dict(cost=task_money, owning=owning, fixed=costs.plan is not None and task_money == 0)
    share = sum(covered) / len(idx) if idx else 0.
    trial_share = sum(to_measure) / len(idx) if idx else 0.
    verdict = "own" if share >= OWN_ALL else "split" if share >= SPLIT_MIN else "frontier"
    if verdict == "frontier" and share + trial_share >= SPLIT_MIN and trial:
        verdict = "measure first"
        reasons.append(f"{trial_share:.0%} of this workflow's requests are routine work that public tests cannot settle yet; they "
                       "stay on the frontier until a public score or your own test decides them (add --next to see both).")
    memory = machine = billing = None
    if verdict in ("own", "split"):
        reasons.append(f"Owned models cover {share:.0%} of this workflow's requests.")
        main = max(chosen.values())
        context = _p90([needs[j] for j in range(len(idx)) if covered[j]])
        if main[3] is None:   # a measured local build
            local = advisor_hardware.MODELS.get(main[2], {})
            memory = (local.get("download_gb") or 0) * 1e9 / GIB or (
                bench.memory(main[2], context)[0] if main[2] in bench.hosted else None)
        else:
            memory = bench.memory(main[2], context)[0]
        covered_ids = [i for i, moves in zip(idx, covered) if moves]
        cost_now = value(covered_ids)
        # A model measured on your own requests ran locally (the local route), so it runs on a machine you have.
        fits_here = main[3] is None or bool(memory and hw and advisor_hardware.place(hw, memory + 1)["status"] == "LIKELY_USABLE")
        if memory:
            reasons.append(f"To own {main[2]}: about {memory:,.0f} GB, which is {_tier(memory)}"
                           + ("; it fits the computer Onism ran on." if fits_here else "."))
        local = p.get("local_monthly") if fits_here else owning
        billing = compare(covered_ids, local)
        if billing["basis"] == "fixed plan":
            verdict = "frontier"
            reasons.append("Your fixed plan stays in place. Moving these requests saves $0 in subscription fees.")
        elif cost_now is None:
            verdict = "frontier"
            reasons.append("The history is short or undated. State its length with --days before comparing monthly costs."
                           if billing["basis"] == "unknown period" else
                           "Some covered calls have no price. Add rates before comparing costs.")
        elif fits_here or owning is not None:
            if cost_now == 0 or (local is not None and (local >= cost_now or math.isclose(local, cost_now))):
                verdict = "frontier"
            label = {"metered": "metered charges", "list estimate": "estimated API usage at list prices",
                     "cancel plan": "subscription fees only if the plan is cancelled"}[billing["basis"]]
            amount = f"${local:,.2f} per month" if local is not None else "an unknown amount"
            reasons.append(f"Running locally costs {amount} against ${cost_now:,.2f} in {label} for the covered work.")
        elif cost_now is not None and cost_now >= MIN_OWN:
            hours = advisor_machines.work_hours([calls[i].timestamp for i in covered_ids], p.get("history_days"))
            machine = advisor_machines.price(memory, hours)
            if machine:
                machine["covered_cost"] = round(cost_now, 2)
            best = (machine or {}).get("cheapest")
            if best:
                billing = compare(covered_ids, best["monthly"])
            if best and best["monthly"] < cost_now:
                verdict += " (rent a machine)" if best["kind"] == "rent" else " (buy a machine)"
                reasons.append(f"That work costs you ${cost_now:,.2f} per 30 days now, and the cheapest machine that holds it costs "
                               f"about {advisor_machines.usd(best['monthly'])} a month ({'renting' if best['kind'] == 'rent' else 'buying'}, public prices):")
            else:
                verdict = "frontier"
                reasons.append(f"That work costs you ${cost_now:,.2f} per 30 days now, less than the cheapest machine that holds it "
                               f"(about {advisor_machines.usd(best['monthly'])} a month at public prices):" if best else
                               f"That work costs you ${cost_now:,.2f} per 30 days now, and no public price was found for a machine "
                               "that holds it, so it stays on the frontier.")
            if machine:
                reasons.extend("  " + x for x in advisor_machines.words(machine))
        else:
            verdict = "frontier"
            reasons.append(f"That work costs you ${cost_now or 0:,.2f} per 30 days now; under ${MIN_OWN:.0f} buying a machine for it is not plausible.")
    speed = speed_why = None
    if verdict.split(" ")[0] in ("own", "split"):
        speed, speed_why = _speed(bench, main[2], main[3] is None, hw, memory, None if fits_here else machine,
                                  [calls[i] for i in covered_ids], sessions)
        if speed and machine:
            reasons = [x for x in reasons if x.strip() != advisor_machines.NOT_CHECKED]
        reasons.extend(advisor_speed.words(speed) if speed else [f"Speed not estimated: {speed_why}."])
    hybrid = offload(sessions, bench, hw, money, owning, incumbent, p.get("helper_check"), p.get("history_days"),
                     fixed=costs.plan is not None) if name in ("agent: build and run", "planner") else None
    if hybrid and costs.plan == 0:
        hybrid = None
        reasons.append("Your plan is free. Paying for a helper cannot lower your bill.")
    if hybrid:
        reasons.extend(hybrid["reasons"])
        if verdict == "frontier" and hybrid["verdict"] != "frontier":
            verdict = hybrid["verdict"]
            hybrid["drives_verdict"] = True
            deciding += hybrid.get("deciding") or []
    if not memory and plain.get("model") and plain["model"] in bench.hosted:
        memory = bench.memory(plain["model"], int(statistics.median(needed)))[0]   # what owning the closest model would take
    plain.update(memory_gib=round(memory, 1) if memory else None, tier=_tier(memory) if memory else None,
                 loop_p90=_p90(loops) if loops else 0, needed=int(statistics.median(needed)), carried=int(statistics.median(carried)))
    training = _training(name, idx, calls, rows, bench, hw, plain, hybrid, value(idx), verdict,
                         p.get("local_monthly"), value)
    return dict(workflow=name, verdict=verdict, plain=plain, offload=hybrid, covered_share=round(share, 4), requests=len(idx), needed_context=int(statistics.median(needed)),
                needed_p90=_p90(needed), carried_context=int(statistics.median(carried)), carried_p90=_p90(carried),
                owned_candidate=max(chosen.values())[2] if chosen else None, memory_gib=round(memory, 1) if memory else None,
                machine=machine, billing=billing, speed=speed, speed_unknown=speed_why,
                strict=strict, bars=bars, reasons=reasons, training=training, tasks={t: c[2] for t, c in chosen.items()},
                deciding=deciding if verdict == "measure first" else [])


def _verify(bench, w, p):
    """The check on your own requests that confirms an own or split verdict made from public tests, or None.

    Public scores transfer poorly to one person's work (docs/reference/ADVISOR-LIMITATIONS.md), so an answer that says
    "run your own model" always comes with the command that measures it before anything changes. A verdict a check on
    your own requests already decided needs none."""
    if w.get("verdict", "").split(" ")[0] not in ("own", "split") or (w.get("plain") or {}).get("measured"):
        return None
    tasks = w.get("tasks") or {}
    if not tasks:
        return None
    task = (w.get("plain") or {}).get("task")
    task = task if task in tasks else sorted(tasks)[0]
    model, bar = tasks[task], p.get("minimum_success", DEFAULT_SUCCESS)
    where = "rent" if "(rent" in w["verdict"] else "buy" if "(buy" in w["verdict"] else "here"
    return dict(model=model, task=task, bar=bar, where=where, **_pull(bench, model),
                command=f"onism check-quality LOGS --candidate {_tag(bench, model)} --catalog-id {model} --out quality",
                then="onism analyze LOGS --validation quality/validation.json",
                flips=f"if {_short_id(model)} succeeds on at least {bar:.0%} of your {task} requests (95% lower bound), "
                      "the switch is measured; if not, keep your current model for them")


def decide(calls, session_ids, rows, snapshot, table, p, days, workflow_costs, catalog=None, hw=None):
    """The decision per workflow type, or None when the catalog or benchmark table is missing."""
    if not snapshot or not table:
        return None
    bench = _Bench(snapshot, table, catalog)
    p = dict(p, history_days=days)   # for the hours a rented machine must be up
    by_session = defaultdict(list)
    for i, s in enumerate(session_ids):
        by_session[s].append(i)
    members = defaultdict(list)
    for s, idx in by_session.items():
        idx.sort(key=lambda i: (calls[i].timestamp is None, calls[i].timestamp or 0))
        members[_type([calls[i] for i in idx])].append(idx)
    costs = portfolio.RoutingCosts(calls, catalog, p, days)
    plan = costs.plan
    total_cost = (math.fsum(x for x in costs.prices if x is not None) * 30 / days if costs.prices is not None
                  else math.fsum(w["cost"] for w in workflow_costs.values()) * 30 / days)
    owning = (p["local_monthly"] + (p["purchase"] - p.get("resale", 0)) / p.get("horizon", 36)
              if "local_monthly" in p and "purchase" in p else None)

    def usage(ids, aggregate=None):
        # Capacity estimates for long tool outputs use plan usage, separate from avoidable charges.
        listed = costs.equivalent(ids, aggregate)
        share = listed / total_cost if total_cost and listed is not None else None
        if plan is not None and share is not None:
            return min(plan * share, listed), share
        return listed, share

    out = []
    for name, groups in members.items():
        flat = [i for g in groups for i in g]
        money, share = usage(flat, workflow_costs.get(name, {}).get("cost", 0.) * 30 / days)
        head = dict(workflow=name, share_of_cost=round(share, 4) if share is not None else None,
                    cost_per_30_days=round(money, 2) if money is not None else None, requests=len(flat))
        if name == "orchestration":
            planner = [[i for i in g if not calls[i].workflow.startswith(SUBAGENT)] for g in groups]
            helpers = [[i for i in g if calls[i].workflow.startswith(SUBAGENT)] for g in groups]
            parts = []
            if any(helpers):
                for part, sets in (("planner", planner), ("subagents", helpers)):
                    ids = [i for g in sets for i in g]
                    if not ids:
                        continue
                    parts.append(_judge(part, [[calls[i] for i in g] for g in sets if g], ids, calls, rows, bench,
                                        usage(ids)[0], owning, [], p, hw, costs))
            else:
                parts.append(_judge("planner", [[calls[i] for i in g] for g in groups], flat, calls, rows, bench, money, owning,
                                    ["Subagent requests are not marked in this history, so the whole workflow is judged as its planner."], p, hw, costs))
            kinds = {x["verdict"] for x in parts}
            heads = {k.split(" ")[0] for k in kinds}
            # Parts that differ: owning part of the work is a split; otherwise the most hopeful verdict a part reached.
            verdict = (kinds.pop() if len(kinds) == 1 else "split" if heads & {"own", "split"} else
                       next(k for k in sorted(kinds) if k.startswith("hybrid")) if "hybrid" in heads else
                       "measure first" if "measure" in heads else "frontier")
            out.append(dict(head, verdict=verdict, parts=parts, covered_share=round(
                sum(x["covered_share"] * x["requests"] for x in parts) / max(1, sum(x["requests"] for x in parts)), 4)))
            continue
        flat_sessions = [[calls[i] for i in g] for g in groups]
        judged = _judge(name if name in JUDGED else "agent: research and reading", flat_sessions, flat, calls, rows, bench, money,
                        owning, [], p, hw, costs)
        out.append(dict(judged, **head))
    # Incomplete prices cannot rank workflows by cost. Lead with the largest by volume.
    if costs.prices is not None and None in costs.prices:
        for item in out:
            item["share_of_cost"] = None
    out.sort(key=lambda d: (d["share_of_cost"] or 0, d["requests"]), reverse=True)
    for item in out:
        item["confidence"] = advisor_confidence.assess(item)
        for part in item.get("parts") or [item]:
            check = _verify(bench, part, p)
            if check:
                part["verify"] = check
    owns = [d["workflow"] for d in out if d["verdict"].split(" ")[0] in ("own", "split")]
    mixes = [d["workflow"] for d in out if d["verdict"].startswith("hybrid")]
    trials = [d["workflow"] for d in out if d["verdict"] == "measure first"]
    requests = sum(d["requests"] for d in out) or 1
    owned_requests = sum(d["requests"] * d.get("covered_share", 0) for d in out if d["workflow"] in owns)
    rest = [d["workflow"] for d in out if d["workflow"] not in owns + mixes + trials]
    parts = []
    if owns:
        parts.append(f"Own or split {', '.join(owns)}.")
    if mixes:
        parts.append(f"Keep the frontier model as the boss of {', '.join(mixes)}, with a helper for its long tool outputs.")
    if trials:
        parts.append(f"Measure first: {', '.join(trials)}; frontier calls until then.")
    if rest:
        parts.append("Frontier calls for " + ("all of your work." if len(rest) == len(out) else "the rest."))
    summary = " ".join(parts)
    if plan and not costs.short and owned_requests == requests:
        summary += f" The ${plan:,.2f} fee only disappears if you cancel the plan. Check quality and any unlogged use first."
    basis = "fixed plan" if plan is not None else "metered" if costs.metered else "list estimate"
    return dict(summary=summary, billing_basis=basis, basis="Deterministic rules per kind of work: benchmarks from each task, compared with what you use now, "
                                       "a bar set by how routine and how failure-prone the work is, the context a new session per task "
                                       "would need, then own, split or frontier and its cost; training from repeats. HEURISTIC until a "
                                       "quality check runs on your own requests (onism check-quality).",
                frontier_reference="your current model, or closed models priced like it when the table has no scores for it",
                workflows=out)
