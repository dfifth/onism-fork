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

from . import advisor_confidence, advisor_hardware, advisor_machines, advisor_speed, datafiles, portfolio
from .advisor_agent import _tool
from .advisor_agentcost import kind
from .advisor_workflows import SUBAGENT, _type
from .stats import cp_lower

ROUTINE = 0.15      # routine work needs an owned model within 15 points of your current model
GAP = 0.10          # other work: within 10 points
STRICT = 0.05       # work where one failure is expensive: within 5 points
LONG_LOOP = 10      # tool calls in a row: from here a failed step costs a long retry
CORRECTIONS = 0.10  # share of prompts that correct an earlier answer, from which writing is quality-sensitive
TASK_GAP = 1800     # seconds: a pause this long starts a new task in the same session
OWN_ALL = 0.90      # share of a workflow's requests an owned model must cover to own the workflow
SPLIT_MIN = 0.50    # share it must cover to split the workflow
MINOR = 0.05        # task groups under this share of a workflow are summed up in one line
MIN_OWN = 150.      # USD per month: below this, buying and running a machine for the work is not plausible
TRAIN_MIN = 200     # repeats of one routine template before training a small model on it is worth planning
TOOL_MIN = 2000     # tool calls before a narrow tool-use specialist is worth considering
MIN_TRAIN = 500     # examples of one job before fine-tuning a model on it is worth planning (rule of thumb, unverified)
MIN_HOLDOUT = 100   # of them kept aside to test the trained model against what you use now
TRAIN_REACH = 0.15  # points: training on your own examples is only worth trying on a base this close to the bar
WORKSTATION = 96    # GB: the largest model one person can reasonably fine-tune and run (one workstation)
CORRECTIONS_MIN = 50  # corrected answers before tuning a writer on your corrections is worth planning
PEERS = 2.0         # closed models priced within this factor of your current model are its peers
PEER_DAYS = 365     # and released within a year of it
MIN_PEERS = 3       # a benchmark counts for the reference only with at least three peer scores
SUBAGENT_FAMILIES = ("tool_calling", "summarization")
KEEP_MIN = 0.80   # a measured helper must keep this share of the key facts (errors, file names, counts) to be trusted
SUMMARY_HIGH, SUMMARY_LOW = 0.25, 0.10   # a subagent's summary as a share of the raw output: a range, not one figure
MIN_HANDOFF = 0.05  # share of a job's cost: a hand-off plan that saves less even at its hopeful end is not worth the change
def _delegation():
    """Overheads of a hand-off, from published experiments (onism/data/delegation-evidence-*.json)."""
    import json
    try:
        doc = json.loads(datafiles.latest("delegation-evidence").read_text())
        par = doc["parameters"]
        return int(par["helper_start_tokens"]["value"]), float(par["boss_extra_output_per_helper_token"]["high"])
    except (OSError, ValueError, KeyError, AttributeError):
        return 30_000, 0.018


# A helper cannot read the boss's cache: each hand-off starts by writing its own instructions and tools (median about 30,000
# tokens, measured). The boss also writes more: briefs, reading reports back, re-checking. Measured, from none to 1.8% of what
# the helper reads, as extra boss output. Both are subtracted from what a hand-off saves.
SUBAGENT_BASE, BOSS_EXTRA = _delegation()
MIN_OUTPUT = 2_000      # tokens: shorter tool outputs stay with the planner; a hand-off would cost about as much as it saves
MAX_STEP = 200_000      # a rise above this between two requests is not one step's output
MIN_BASE = 3        # billion parameters: the smallest model offered as a base to measure or train
Q4_BITS = 4.85
GIB = 1024 ** 3
DEFAULT_SUCCESS = 0.9

JUDGED = {
    "agent: build and run": dict(families=("agentic", "code"), label="tool loops and edits", agent=True),
    "planner": dict(families=("agentic", "code"), label="planning and checking subagent work", agent=True),
    "subagents": dict(families=("agentic", "code"), label="bounded steps handed out by the planner", agent=True),
    "agent: research and reading": dict(families=("long_context", "knowledge"), label="reading and searching", agent=True),
    "conversation and writing": dict(families=("instruction_following", "summarization"), label="writing and answers", agent=False),
    "quick question": dict(families=("knowledge",), label="short requests", agent=False),
}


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


def _tier(gib):
    for limit, name in ((16, "a 16 GB GPU or a 32 GB laptop"), (24, "a 24 GB GPU"), (48, "48 GB of GPU memory"),
                        (96, "96 GB of GPU memory or a 128 GB unified-memory computer"), (192, "192 GB of GPU memory"),
                        (640, "a server with eight 80 GB GPUs")):
        if gib <= limit:
            return name
    return "more than eight 80 GB GPUs"


def _p90(values):
    values = sorted(values)
    return values[min(len(values) - 1, int(0.9 * len(values)))] if values else 0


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
            ranked, short_window, every = [], 0, []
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


def _helper_options(bench, flat, planner):
    """Hosted models you already use that are cheaper than the planner: a helper you can try today, without hardware."""
    used = Counter(c.model for c in flat)
    price = lambda m: (bench.catalog.get(m) or {}).get("output")
    top = price(planner)
    return sorted((m for m in used if price(m) is not None and top is not None and price(m) < top and used[m] >= 0.02 * len(flat)),
                  key=price)


def _family_score(bench, scores, fam):
    marks = [scores[b] for b in bench.table["families"][fam]["benchmarks"] if b in scores]
    return statistics.fmean(marks) if marks else None


def _missing_reference(bench, incumbent, fams, bench_ids, strict_ref):
    """What public data lacks to judge a task against what you use now: in words, the benchmarks by name, and the closest open
    model against the stricter bar when there is one."""
    names = ", ".join(dict.fromkeys(bench.table["benchmarks"][b]["name"] for b in bench_ids[:4] if b in bench.table["benchmarks"]))
    names = names or "the " + "/".join(fams) + " benchmarks"
    missing = (f"no public score for {incumbent} on {names}, and fewer than {MIN_PEERS} closed models priced like it and released "
               "within a year of it have one")
    closest = None
    if strict_ref:
        for m in bench.owned:
            gap = bench.gap(m, fams, strict_ref)[0]
            if gap is not None and (closest is None or gap > closest["gap"]):
                closest = dict(model=m, gap=round(gap, 4))
    return dict(missing=missing, names=names, closest=closest)


def _helper_reference(bench, incumbent, fam):
    """The bar a helper is held to on one family, per benchmark: your boss model's own score where it was tested, else the
    median of every model the benchmark tested (at least MIN_PEERS of them), so a helper must do at least as well as a
    typical model. (scores, label)"""
    marks = bench.table["families"][fam]["benchmarks"]
    mine = bench.scores.get(incumbent, {})
    ref, own = {}, 0
    for b in marks:
        if b in mine:
            ref[b], own = mine[b], own + 1
            continue
        values = [sc[b] for sc in bench.scores.values() if b in sc]
        if len(values) >= MIN_PEERS:
            ref[b] = statistics.median(values)
    if own and own == len(ref):
        return ref, f"your boss model ({_short_id(incumbent)})"
    if own:
        return ref, f"your boss model ({_short_id(incumbent)}) where it was tested, else the median model"
    return ref, "the median model on these tests"


def _helper_evidence(bench, m, refs):
    """A model's public scores against the helper bars: (scores, failures, missing families)."""
    sc = bench.scores.get(m, {})
    got, fail, missing = {}, [], []
    bars = {}
    for fam, (ref, _) in refs.items():
        shared = [b for b in bench.table["families"][fam]["benchmarks"] if b in sc]
        if not shared:
            missing.append(fam)
            continue
        mine = statistics.fmean(sc[b] for b in shared)
        known = [b for b in shared if b in ref]
        bar = statistics.fmean(ref[b] for b in known) if known else None   # the same benchmarks only, never another mix
        got[fam], bars[fam] = mine, bar
        if bar is not None and mine < bar - GAP:
            fail.append(fam)
    return got, fail, missing, bars


FAMILY_WORDS = {"compaction": "condensing an agent's history", "summarization": "faithful summaries", "tool_calling": "tool use"}


def _hosted_helper(bench, incumbent, flat, context):
    """A paid model to run the hand-offs, from public scores: the job is condensing a tool output for the boss, so a
    compaction score is required, and summaries and tool use must not fall below the bar where they are known. A model
    you already use is preferred, else the cheapest that passes. Returns the choice and what was found for the models you use."""
    fams = [f for f in ("compaction", "summarization", "tool_calling") if f in bench.table.get("families", {})]
    if "compaction" not in fams:
        return None
    refs = {f: _helper_reference(bench, incumbent, f) for f in fams}
    top = bench.price(incumbent)
    used = Counter(c.model for c in flat)
    pool = [m for m in bench.closed if m != incumbent and bench.price(m) is not None and top and bench.price(m) < top
            and (bench.hosted[m].get("context") or 0) >= context]
    for m in used:   # the models you use count even when the table has no score for them
        if m != incumbent and m not in pool and bench.price(m) is not None and top and bench.price(m) < top and m in bench.hosted:
            pool.append(m)
    rows = []
    for m in pool:
        got, fail, missing, bars = _helper_evidence(bench, m, refs)
        rows.append(dict(model=m, price=bench.price(m), used=used.get(m, 0) >= 0.02 * len(flat), scores=got, fail=fail,
                         bars={f: round(v, 3) for f, v in bars.items() if v is not None},
                         missing=missing, passes="compaction" in got and not fail))
    passing = sorted((x for x in rows if x["passes"]), key=lambda x: (not x["used"], x["price"]))
    mine = [x for x in rows if x["used"]]
    return dict(choice=passing[0] if passing else None, yours=mine, refs={f: dict(score=round(_family_score(bench, r, f), 3)
                if r else None, label=lab) for f, (r, lab) in refs.items()})


def _owned_helper(bench, incumbent, context, hw):
    """Which open model to run as the helper, and why, from public scores only. A helper reads a long tool output and
    reports back, and runs the next command: it needs a window of `context` tokens, faithful summaries and tool use.

    Rule, the same as for a paid helper: what public tests vouch for is the helper's real job, condensing an agent's history
    (a compaction score within GAP of the bar), or, when closed models priced like yours have public tool-use scores, tool
    use within GAP of them with faithful summaries. A known score below its bar always disqualifies; a missing one does not.
    Without either kind of vouching, tool use within GAP of the best open model that passes the rest, and the helper is
    "measure first". Among those that qualify, a vouched helper that fits this computer comes first, then the one that needs
    the least memory, so the smallest machine. Every other open model with scores is listed with why it lost."""
    fams = bench.table.get("families", {})
    if not all(f in fams for f in SUBAGENT_FAMILIES):
        return None
    ref, ref_label = bench.reference(incumbent, [b for f in SUBAGENT_FAMILIES for b in fams[f]["benchmarks"]])
    s_ref = _family_score(bench, ref, "summarization") if ref else None
    t_ref = _family_score(bench, ref, "tool_calling") if ref else None
    c_ref = (_helper_reference(bench, incumbent, "compaction") if "compaction" in fams else ({}, ""))

    def compaction(sc):
        """A model's compaction score and its bar, on the benchmarks both have (never another mix)."""
        shared = [b for b in fams["compaction"]["benchmarks"] if b in sc and b in c_ref[0]] if "compaction" in fams else []
        if not shared:
            return None, None
        return statistics.fmean(sc[b] for b in shared), statistics.fmean(c_ref[0][b] for b in shared)

    pool, lost = [], []
    for m in bench.owned:
        sc = bench.scores[m]
        tool, summ = _family_score(bench, sc, "tool_calling"), _family_score(bench, sc, "summarization")
        comp, c_bar = compaction(sc)
        if comp is not None and comp < c_bar - GAP:
            lost.append((m, tool, f"it condenses an agent's history less well ({comp:.2f} against {c_bar:.2f})"))
            continue
        condenses = comp is not None
        if tool is None and summ is None and not condenses:
            continue
        window = bench.hosted[m].get("context") or 0
        mem, kv = bench.memory(m, context)
        if window < context:
            lost.append((m, tool, f"its window of {window:,} tokens is smaller than your hand-offs ({context:,})"))
        elif tool is None and not condenses:
            lost.append((m, tool, "it has no public tool-use score"))
        elif summ is None and not condenses:
            lost.append((m, tool, "it has no public summary score"))
        elif summ is not None and s_ref is not None and summ < s_ref - GAP:
            lost.append((m, tool, f"its summaries are less faithful ({summ:.2f} against {s_ref:.2f})"))
        elif not mem:
            lost.append((m, tool, "its size is not known"))
        else:
            fits = bool(hw and advisor_hardware.place(hw, mem + 1)["status"] == "LIKELY_USABLE")
            pool.append(dict(model=m, tool=tool, summary=summ, memory=mem, kv=kv, compaction=comp, compaction_bar=c_bar,
                             condenses=condenses, fits=fits))
    if not pool and not any(_family_score(bench, bench.scores[m], "tool_calling") is not None for m in bench.owned):
        return dict(model=None, no_tool_data=True, lines=[], passes=False,
                    why="no open model has public tool_calling scores, so a helper cannot be chosen on paper.")
    if not pool:
        return dict(model=None, why=f"no open model with public scores holds your {context:,}-token "
                    "hand-offs with faithful summaries.", lines=[], passes=False)
    fair = t_ref is not None
    scored = [x for x in pool if x["tool"] is not None]
    top = max(scored, key=lambda x: x["tool"]) if scored else None
    bar = t_ref if fair else (top["tool"] if top else None)
    bar_label = ref_label if fair else (f"the best open model here ({_short_id(top['model'])})" if top else "")
    for x in pool:
        x["tool_ok"] = x["tool"] is not None and bar is not None and x["tool"] >= bar - GAP
        x["vouched"] = (fair and x["tool_ok"]) or x["condenses"]
    ok = [x for x in pool if x["tool_ok"] or (x["tool"] is None and x["condenses"])]
    best = min(ok, key=lambda x: (not (x["vouched"] and x["fits"]), x["memory"], -(x["tool"] or 0))) if ok else None
    if not best:
        return dict(model=None, why=f"no open model comes within {GAP * 100:.0f} points of {bar_label} on public tool-use tests.",
                    lines=[], passes=False)
    fits, condenses = best["fits"], best["condenses"]
    c_bar = best["compaction_bar"]
    if best["tool"] is not None:
        first = (f"Public tests: tool use {best['tool']:.2f} (the bar is {bar:.2f} minus {GAP * 100:.0f} points, from {bar_label})"
                 + (f"; summaries {best['summary']:.2f}" + (f" against {s_ref:.2f} for {ref_label}" if s_ref is not None else "")
                    if best["summary"] is not None else "; no public summary score") + ".")
    else:
        first = (f"Public tests: condensing an agent's history {best['compaction']:.2f} (the bar is {c_bar:.2f} minus "
                 f"{GAP * 100:.0f} points, from {c_ref[1]}); no public tool-use score"
                 + (f"; summaries {best['summary']:.2f}" if best["summary"] is not None else "") + ".")
    lines = [first]
    lines.append(f"About {best['memory']:,.0f} GB with your hand-offs, which is {_tier(best['memory'])}"
                 + ("; it fits the computer Onism ran on." if fits else "."))
    others = []
    for x in sorted(pool, key=lambda x: (-(x["tool"] or 0), x["memory"])):
        if x is best:
            continue
        if x in ok:
            why = f"it also qualifies but needs about {x['memory']:,.0f} GB ({_tier(x['memory'])})"
            if best["vouched"] and not x["vouched"]:
                why = "no public compaction score vouches for it" + ("" if x["memory"] >= best["memory"] else
                                                                     f", although it needs less memory ({x['memory']:,.0f} GB)")
            others.append((x["model"], x["tool"], why))
        else:
            others.append((x["model"], x["tool"], f"its tool use is {(bar - x['tool']) * 100:.0f} points under the bar ({x['tool']:.2f})"))
    others += sorted(lost, key=lambda x: -(x[1] or 0))
    lines += [f"Not {_short_id(m)}: {why}." for m, _, why in others[:5]]
    if not fair and condenses:
        lines.append(f"No closed model has public tool-use scores, but its compaction score ({best['compaction']:.2f} against "
                     f"{c_bar:.2f} for {c_ref[1]}) vouches for the helper's real job.")
    elif not fair:
        lines.append("No closed model has public tool-use scores, so the bar comes from open models only, and it has no public "
                     "compaction score: public tests cannot vouch for it yet.")
    smaller = [x for x in pool if x["memory"] < best["memory"] and x["tool"] is not None]
    near = sorted((x for x in smaller if x not in ok), key=lambda x: -x["tool"])
    trainable = (dict(model=near[0]["model"], tool=round(near[0]["tool"], 3), short_by=round(bar - GAP - near[0]["tool"], 4),
                      summary=round(near[0]["summary"], 3) if near[0]["summary"] is not None else None,
                      memory_gib=round(near[0]["memory"], 1), tier=_tier(near[0]["memory"]), kv_known=near[0]["kv"])
                 if near else None)
    r3 = lambda v: round(v, 3) if v is not None else None
    return dict(model=best["model"], tool=r3(best["tool"]), summary=r3(best["summary"]), bar=r3(bar),
                bar_label=bar_label, summary_ref=r3(s_ref), fair_reference=fair,
                memory_gib=round(best["memory"], 1), tier=_tier(best["memory"]), fits_here=fits, passes=fair and best["tool_ok"] or condenses,
                trainable=trainable, condenses=condenses, compaction_benchmarks=", ".join(
                    bench.table["benchmarks"][b]["name"] for b in fams["compaction"]["benchmarks"]) if "compaction" in fams else None,
                tool_benchmarks=", ".join(bench.table["benchmarks"][b]["name"] for b in fams["tool_calling"]["benchmarks"]),
                compaction=r3(best["compaction"]), compaction_bar=r3(c_bar), compaction_label=c_ref[1],
                smaller=[dict(model=x["model"], tool=round(x["tool"], 3), memory_gib=round(x["memory"], 1)) for x in
                         sorted(smaller, key=lambda x: -x["tool"])[:1]],
                rejected=[dict(model=m, tool=r3(t), why=w) for m, t, w in others[:5]],
                why=("It is the smallest open model that public compaction tests vouch for"
                     + (", and it fits this computer." if fits else ".") if best["tool"] is None else
                     "It is the smallest open model that keeps up with "
                     + ("models priced like yours" if fair else "the best open model") + " on tool use and writes faithful summaries."),
                lines=lines)


def _saving_span(a, b):
    """A share of cost a change would save, as words: "saves 4% to 9%", or, when the cautious end is a loss, "saves up to 9%,
    or costs up to 2% more"."""
    if a < 0 <= b:
        return f"saves up to {b:.0%}, or costs up to {-a:.0%} more"
    if b < 0:
        return f"costs {-b:.0%} to {-a:.0%} more" if round(a, 2) != round(b, 2) else f"costs {-a:.0%} more"
    return f"saves {a:.0%}" if round(a, 2) == round(b, 2) else f"saves {a:.0%} to {b:.0%}"


def _helper_deciding(model, pick, incumbent, hybrid_saved=None, bench=None):
    """What would settle an owned helper that public tests cannot vouch for yet: the missing score and the flip."""
    comp = pick.get("compaction_benchmarks") or "a context-compaction benchmark"
    tools = pick.get("tool_benchmarks") or "a tool-use benchmark"
    saved = f" (it would save {hybrid_saved[0]:.0%} to {hybrid_saved[1]:.0%} of this work's cost)" if hybrid_saved else ""
    short_saved = f" (saves {hybrid_saved[0]:.0%} to {hybrid_saved[1]:.0%})" if hybrid_saved else ""
    return dict(about="helper", flips_to="hybrid", model=model,
                short_missing=f"a public score for how well {_short_id(model)} condenses an agent's history ({comp})",
                short_flip=f"if it reaches the bar, give it the long steps{short_saved}",
                missing=(f"no public compaction score for {_short_id(model)} ({comp}), and no public tool-use score ({tools}) for "
                         f"closed models priced like {_short_id(incumbent)}"),
                public=(f"if {_short_id(model)} scores within {GAP * 100:.0f} points of the compaction bar on {comp}, this becomes "
                        f"hybrid with {_short_id(model)} as helper{saved}"),
                test=dict(model=model, **_pull(bench, model),
                          command=f"onism check-helper SESSION_LOGS --helper {_tag(bench, model)} --out helper",
                          then="onism analyze LOGS --helper-check helper/helper.json",
                          flips=(f"if its reports keep at least {KEEP_MIN:.0%} of the key facts, this becomes hybrid with "
                                 f"{_short_id(model)}; if not, frontier")))


def _short_id(model):
    return str(model).split("/")[-1]


def _tag(bench, model):
    """The runtime tag to test `model` with, or a placeholder naming it when the catalog has no build to pull."""
    return (bench.run_tag(model)[0] if bench is not None else None) or f"LOCAL_TAG_OF_{_short_id(model)}"


def _pull(bench, model):
    tag, source = bench.run_tag(model) if bench is not None else (None, None)
    return dict(pull=f"ollama pull {tag}", **({"build": source} if source else {})) if tag else {}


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


def _write_price(spec):
    """USD per million tokens written to the cache: the listed write price, else the input price (providers without a
    separate write price bill a cache write as input)."""
    return spec.get("write") if spec.get("write") is not None else spec.get("input") or 0.


def offload(sessions, bench, hw, money, owning, incumbent, measured=None, days=None, fixed=False):
    """A specific plan for agent work: which steps an owned or cheaper helper should run for the frontier planner, why,
    what each would save, and with which helper. Returns the analysis, or None when there is nothing to hand off.

    What a step adds is the rise of context from the request that made the tool call to the next one: the tool's output
    entering the conversation. Every later request of the same task re-reads it from the cache (never more than it read, and
    less after a compaction), so a helper's summary of SUMMARY_HIGH to SUMMARY_LOW of it saves the rest on each of them,
    plus its one cache write. A hand-off costs the planner a call and the summary it reads back, so only outputs of
    MIN_OUTPUT tokens or more are handed off; shorter ones stay with the planner. Savings are kept per tool."""
    high, low = ((measured["report_share"]["p90"], measured["report_share"]["median"]) if measured
                 else (SUMMARY_HIGH, SUMMARY_LOW))   # a helper's report as a share of the output: measured, else assumed
    from . import portfolio
    flat = [c for s in sessions for c in s]
    per_tool = defaultdict(lambda: dict(steps=0, handed=0, sizes=[], saved=[0., 0.], helper_tokens=[0, 0], write_full=0.,
                                        overhead=[0., 0.]))
    total_cost, sizes = 0., []
    parts = Counter()   # where the money of this work goes, at list prices: the boss's answers, re-reads, cache writes, new input
    for rows in sessions:
        live = []   # [tool, cut at SUMMARY_HIGH, cut at SUMMARY_LOW] for outputs still in the conversation
        previous = None
        for j, c in enumerate(rows):
            spec = bench.catalog.get(c.model) or {}
            total_cost += portfolio.price(c, spec, True) or 0.
            if spec.get("output") is not None:
                cached, write = c.cached_tokens or 0, c.cache_write_tokens or 0
                parts["answers"] += c.output_tokens * spec["output"] / 1e6
                parts["reread"] += cached * (spec.get("cached") or 0) / 1e6
                parts["writes"] += write * _write_price(spec) / 1e6
                parts["new"] += max(0, c.input_tokens - cached - write) * (spec.get("input") or 0) / 1e6
            if previous is not None:
                if c.timestamp is not None and previous.timestamp is not None and c.timestamp - previous.timestamp > TASK_GAP:
                    live = []
                elif c.input_tokens < previous.input_tokens:
                    keep = c.input_tokens / previous.input_tokens
                    live = [[t, a * keep, b * keep, f * keep] for t, a, b, f in live]
            if spec.get("cached") is not None and live:
                pool = sum(e[3] for e in live)
                parts["long_outputs"] += min(pool, c.cached_tokens or 0) * spec["cached"] / 1e6
                for k in (1, 2):
                    pool = sum(e[k] for e in live)
                    read = min(pool, c.cached_tokens or 0)
                    if pool:
                        for e in live:
                            per_tool[e[0]]["saved"][k - 1] += read * e[k] / pool * spec["cached"] / 1e6
                        parts[f"saved_read{k}"] += read * spec["cached"] / 1e6
            name = _tool(c.output)
            if name and j + 1 < len(rows):
                added = rows[j + 1].input_tokens - c.input_tokens
                if 0 < added < MAX_STEP:
                    t = per_tool[name]
                    t["steps"] += 1
                    t["sizes"].append(added)
                    if added >= MIN_OUTPUT:
                        t["handed"] += 1
                        sizes.append(added + SUBAGENT_BASE)
                        cuts = [added * (1 - high), added * (1 - low)]
                        live.append([name, *cuts, added])
                        # It enters the cache when the next request writes it: never more than that request wrote.
                        nxt = bench.catalog.get(rows[j + 1].model) or {}
                        written = min(added, rows[j + 1].cache_write_tokens or 0)
                        if _write_price(nxt):
                            t["write_full"] += written * _write_price(nxt) / 1e6
                            for k, keep in enumerate((high, low)):
                                t["saved"][k] += written * (1 - keep) * _write_price(nxt) / 1e6
                                parts[f"saved_write{k + 1}"] += written * (1 - keep) * _write_price(nxt) / 1e6
                        for k in (0, 1):
                            t["helper_tokens"][k] += added + SUBAGENT_BASE
                        # The boss's extra writing for this hand-off: the high end with the cautious saving, none with the hopeful one.
                        if spec.get("output") is not None:
                            t["overhead"][0] += BOSS_EXTRA * (added + SUBAGENT_BASE) * spec["output"] / 1e6
            previous = c
    # A tool is handed off only if it saves something even at the cautious end, after the helper's start-up and the boss's
    # extra writing; the rest stays with the boss, as quick lookups did in the experiments (35% to 81% more when handed off).
    kept_back = {}
    for name, t in list(per_tool.items()):
        if t["handed"]:
            t["saved"] = [t["saved"][k] - t["overhead"][k] for k in (0, 1)]
            if t["saved"][0] <= 0:
                kept_back[name] = t["handed"]
                t["handed"], t["saved"], t["helper_tokens"] = 0, [0., 0.], [0, 0]
    sizes = [x + SUBAGENT_BASE for t in per_tool.values() if t["handed"] for x in t["sizes"] if x >= MIN_OUTPUT]
    handed = sum(t["handed"] for t in per_tool.values())
    spent = sum(parts[k] for k in ("answers", "reread", "writes", "new"))
    if not handed or not spent:   # list prices per part, so long requests without a listed long-context price still count
        return None
    total_cost = spent   # every share below is of the same list-price split, so the parts and the savings add up
    saved = [sum(t["saved"][k] for t in per_tool.values()) for k in (0, 1)]
    share = [min(1., x / total_cost) for x in saved]
    scale = (money / total_cost) if money is not None else None   # list price -> what this work costs you per 30 days
    tools = []
    for name, t in sorted(per_tool.items(), key=lambda kv: -kv[1]["saved"][1]):
        if not t["steps"]:
            continue
        big = [x for x in t["sizes"] if x >= MIN_OUTPUT]
        tools.append(dict(tool=name, steps=t["steps"], handed=t["handed"], median_output=int(statistics.median(t["sizes"])),
                          median_handed=int(statistics.median(big)) if big else None,
                          saved_share=[round(t["saved"][k] / total_cost, 4) for k in (0, 1)]))
    step_context = _p90(sizes)
    out = dict(steps=handed, step_context_p90=step_context, saved_share=[round(x, 4) for x in share],
               measured=dict(helper=measured["helper"], samples=measured["samples"], report_share=measured["report_share"],
                             facts_kept=measured.get("facts_kept"), by_kind=measured.get("by_kind") or {},
                             **({"speed": measured["speed"]} if measured.get("speed") else {})) if measured else None,
               saved_per_30_days=[round(x * scale, 2) if scale is not None else None for x in saved], tools=tools[:8], helpers=[],
               reasons=[])
    out["cost_parts"] = {k: round(parts[k] / spent, 4) for k in ("answers", "reread", "long_outputs", "writes", "new")}
    out["cost_parts"]["long_output_writes"] = round(sum(t["write_full"] for t in per_tool.values()) / spent, 4)
    out["cost_parts"]["saved_reads"] = [round(parts["saved_read1"] / total_cost, 4), round(parts["saved_read2"] / total_cost, 4)]
    out["cost_parts"]["saved_writes"] = [round(parts["saved_write1"] / total_cost, 4), round(parts["saved_write2"] / total_cost, 4)]
    r = out["reasons"]
    cp = out["cost_parts"]
    r.append(f"Where this work's cost goes: the boss's own answers and decisions {cp['answers']:.0%}, re-reading the conversation "
             f"{cp['reread']:.0%} (of which long tool outputs {cp['long_outputs']:.0%}), saving it to the cache {cp['writes']:.0%}, "
             f"new input {cp['new']:.0%}. A helper can only take the long tool outputs; the rest is the boss's own work.")
    worth = [x for x in tools if x["handed"] and x["saved_share"][1] >= 0.01]
    small = [x for x in tools if x["median_output"] < MIN_OUTPUT and x not in worth]
    rare = [x for x in tools if x not in worth and x not in small and x["tool"] not in kept_back]
    span = _saving_span
    r.append(f"Hand-offs, from your logs: {handed:,} tool outputs of {MIN_OUTPUT:,} tokens or more entered the conversation and were "
             f"re-read by later requests of their task. A helper's summary of {high:.0%} to {low:.0%} of them"
             + (f" (measured: {measured['samples']} of your outputs through {measured['helper']})" if measured else " (assumed)")
             + ": that "
             f"{span(*share)} of this work's cost, after the helper's start-up ({SUBAGENT_BASE:,} tokens each) and the boss's "
             f"extra writing (up to {BOSS_EXTRA:.1%} of what the helper reads), as measured in published experiments.")
    for x in worth[:5]:
        r.append(f"  {x['tool']}: hand off the {x['handed']:,} of {x['steps']:,} calls whose output is {MIN_OUTPUT:,} tokens or more "
                 f"(median of those {x['median_handed']:,}); {span(*x['saved_share'])}.")
    if small:
        r.append("Keep with the planner, too small to hand off: " + ", ".join(f"{x['tool']} (median output {x['median_output']:,} tokens)"
                                                                            for x in small[:4]) + ".")
    if kept_back:
        r.append("Kept with the boss, as quick lookups were in the experiments: " + ", ".join(
            f"{name} ({n:,} long outputs)" for name, n in sorted(kept_back.items(), key=lambda kv: -kv[1])[:5])
                 + ". Their outputs are not re-read often enough to pay for a hand-off.")
    if rare:
        r.append("Large outputs, but too rare to matter (under 1% each): " + ", ".join(f"{x['tool']} ({x['handed']:,} calls)" for x in rare[:5]) + ".")
    reports = per_tool.get("SubagentHandback") or per_tool.get("Task") or per_tool.get("Agent")
    if reports and reports["sizes"] and statistics.median(reports["sizes"]) >= 10 * MIN_OUTPUT:
        r.append(f"Your existing subagents hand back a median {int(statistics.median(reports['sizes'])):,} tokens each. Asking them for "
                 "short reports saves part of this without any new model.")
    # Helpers: a paid model that public tests vouch for (one you use first), an owned model, or one trained on your own steps.
    public = _hosted_helper(bench, incumbent, flat, step_context)
    out["hosted_evidence"] = public
    chosen = [public["choice"]["model"]] if public and public["choice"] else []
    candidates = chosen if public else _helper_options(bench, flat, incumbent)
    for m in candidates:
        spec = bench.catalog.get(m) or {}
        if spec.get("input") is None or spec.get("output") is None:
            continue
        cost = [sum(t["helper_tokens"][k] for t in per_tool.values()) * spec["input"] / 1e6
                + sum(sum(x for x in t["sizes"] if x >= MIN_OUTPUT) for t in per_tool.values() if t["handed"])
                * keep * spec["output"] / 1e6 for k, keep in enumerate((high, low))]
        net = [(saved[k] - cost[k]) / total_cost for k in (0, 1)]
        used_here = sum(c.model == m for c in flat) >= 0.02 * len(flat)
        out["helpers"].append(dict(kind="hosted, already used" if used_here else "hosted, new", model=m, net_share=[round(x, 4) for x in net],
                                   evidence=public["choice"] if public else None,
                                   cost_share=round(cost[1] / total_cost, 4), cost_shares=[round(cost[1] / total_cost, 4), round(cost[0] / total_cost, 4)],
                                   share_of_requests=round(sum(c.model == m for c in flat) / len(flat), 4)))
        r.append(f"Paid helper: {m}. Running these steps on it costs about {cost[1] / total_cost:.0%} of this work's cost, "
                 f"so the net saving is {net[0]:.0%} to {net[1]:.0%}; no hardware, available today.")
    r.append(f"A hand-off needs about {step_context:,} tokens of context (90th percentile), not the whole conversation, so a much "
             "smaller model can take it.")
    pick = _owned_helper(bench, incumbent, step_context, hw)
    out["owned_choice"] = pick
    verdict = "frontier"
    if pick and pick.get("model"):
        m = pick["model"]
        r.append(f"Owned helper: {m}. {pick['why']}")
        r.extend("  " + x for x in pick["lines"])
        value = out["saved_per_30_days"][1]
        pick["value_per_30_days"] = value
        machine = None
        if not fixed and not pick["fits_here"] and owning is None and value is not None and value >= MIN_OWN:
            machine = advisor_machines.price(pick["memory_gib"], advisor_machines.work_hours(
                [c.timestamp for s in sessions for c in s], days))
            pick["machine"] = machine
        best = (machine or {}).get("cheapest")
        pick["worth_buying"] = bool(not fixed and owning is not None and value is not None and owning < value) or bool(
            best and best["monthly"] < value)
        if fixed:
            r.append("Hand-offs can free up plan capacity. A retained subscription pays for no new hardware.")
        elif not pick["fits_here"] and not pick["worth_buying"] and value is not None:
            if best:
                r.append(f"A machine for it does not pay: the hand-offs are worth about ${value:,.2f} per 30 days of what this work "
                         f"costs you, and the cheapest machine that holds it costs about {advisor_machines.usd(best['monthly'])} a month at public "
                         "prices. Use it only on a machine you already have.")
            else:
                r.append(f"Buying a machine for it does not pay: the hand-offs are worth about ${value:,.2f} per 30 days of what this "
                         f"work costs you, under the ${MIN_OWN:.0f} a month a machine needs to earn back. Use it only on a machine "
                         "you already have.")
        elif best:
            r.append(f"A machine for it pays: the hand-offs are worth about ${value:,.2f} per 30 days, and the cheapest machine that "
                     f"holds it costs about {advisor_machines.usd(best['monthly'])} a month at public prices:")
        if machine:
            r.extend("  " + x for x in advisor_machines.words(machine))
        out["helpers"].append(dict(kind="owned" if pick["passes"] else "owned, to measure", model=m, memory_gib=pick["memory_gib"],
                                   fits_here=pick["fits_here"], net_share=out["saved_share"]))
        out.update(model=m, fits_here=pick["fits_here"], memory_gib=pick["memory_gib"], tier=pick["tier"])
        if pick["fits_here"] or pick["worth_buying"]:
            verdict = ("hybrid" if pick["fits_here"] else "hybrid (rent a machine)" if best and best["kind"] == "rent" else
                       "hybrid (buy a machine)") if pick["passes"] else "measure first"
            if not pick["passes"]:
                out["deciding"] = [_helper_deciding(m, pick, incumbent, hybrid_saved=out["saved_share"], bench=bench)]
    elif pick and pick.get("no_tool_data"):
        small_model = bench.small_here(hw, step_context, largest=True)
        r.append("Owned helper: " + pick["why"] + (f" {small_model} is the largest that fits the computer Onism ran on: measure it on "
                                                    "your own sessions with onism check-quality." if small_model else ""))
        if small_model:
            out.update(model=small_model, fits_here=True)
            out["helpers"].append(dict(kind="owned, to measure", model=small_model, net_share=out["saved_share"]))
            verdict = "measure first"
            out["deciding"] = [_helper_deciding(small_model, dict(compaction_benchmarks=None, tool_benchmarks=None), incumbent,
                                                hybrid_saved=out["saved_share"], bench=bench)]
    elif pick:
        r.append("Owned helper: " + pick["why"])
    if measured and measured.get("local") and measured.get("facts_kept") is not None and verdict in ("measure first", "frontier"):
        # Your own measurement of a helper you run settles what public tests could not.
        kept, tag = measured["facts_kept"], measured.get("helper")
        speed = measured.get("speed")
        pace = (f" It wrote {speed['output_tokens_per_second']:,.1f} output tokens a second on this computer, end to end." if speed else "")
        if kept >= KEEP_MIN:
            verdict = "hybrid"
            r.append(f"Measured on your own outputs: {tag}, run yourself, kept {kept:.0%} of the key facts (Onism wants "
                     f"{KEEP_MIN:.0%}), so it takes the long steps." + pace)
            out["helpers"].insert(0, dict(kind="owned, measured", model=tag, fits_here=True, net_share=out["saved_share"]))
            out.update(model=tag, fits_here=True)
        else:
            verdict = "frontier"
            r.append(f"Measured on your own outputs: {tag}, run yourself, kept {kept:.0%} of the key facts, under the "
                     f"{KEEP_MIN:.0%} Onism wants, so the long steps stay with the boss." + pace)
        out["deciding"] = []
    vouched = any(h["kind"].startswith("hosted") and h["net_share"][0] > 0 and h.get("evidence") for h in out["helpers"])
    if any(h["kind"].startswith("hosted") and h["net_share"][0] > 0 for h in out["helpers"]) and (verdict == "frontier" or vouched):
        verdict = "hybrid"   # a paid helper public tests vouch for works now; an owned one stays the next step
    best_case = max([h["net_share"][1] for h in out["helpers"]] or [out["saved_share"][1]])
    if verdict != "frontier" and best_case < MIN_HANDOFF:
        # Any saving above zero used to make a hybrid; a change of setup needs a saving worth making.
        verdict = "frontier"
        out["too_small"] = round(best_case, 4)
        out["deciding"] = []
        r.append(f"Not worth the change: at best the hand-offs save {max(best_case, 0):.0%} of this work's cost, under the "
                 f"{MIN_HANDOFF:.0%} Onism wants before you change how your agent works. The plan above stays valid if that grows.")
    out["verdict"] = verdict
    top = worth[0]["tool"] if worth else None
    out["train_examples"] = dict(tool=top, count=per_tool[top]["handed"], needed=TRAIN_MIN) if top else None
    if top and per_tool[top]["handed"] >= TRAIN_MIN:
        r.append(f"Trained helper: your logs hold {per_tool[top]['handed']:,} {top} outputs a helper would have summarized; a small model "
                 f"trained on them is the specialist direction, measured with onism check-quality before use.")
    r.append("Quality risk: a summary can leave out a detail the planner needed, which costs a retry. Try it on a few of your own "
             "sessions first.")
    return out


def _training(name, idx, calls, rows, bench, hw, plain, hybrid, money, verdict, upkeep=None, task_value=None):
    """Would training an open model help this work, in which direction, and from which base. One entry per direction
    the logs can speak to, each with a verdict (worth trying, not yet, not needed, not worth it) and the reasons. HEURISTIC:
    public scores say where a base starts, never where training ends; only a test on your own held-out work decides."""
    out = []
    agent = JUDGED[name]["agent"]
    if agent and hybrid and hybrid.get("train_examples"):
        ex = hybrid["train_examples"]
        pick = hybrid.get("owned_choice") or {}
        tr = pick.get("trainable")
        value = (hybrid.get("saved_per_30_days") or [None, None])[1]
        item = dict(direction="helper", title=f"A helper that summarizes your long {ex['tool']} outputs", examples=ex["count"],
                    value_per_30_days=value, why=[])
        if ex["count"] < MIN_TRAIN:
            item.update(verdict="not yet", base=None)
            item["why"].append(f"Your logs hold {ex['count']:,} long {ex['tool']} outputs; Onism wants {MIN_TRAIN} before planning it "
                               f"({MIN_HOLDOUT} of them kept aside to test).")
        elif not tr:
            item.update(verdict="not needed", base=pick.get("model"))
            item["why"].append((f"{_short_id(pick['model'])} already qualifies as a helper on public tests and no smaller model comes "
                                "close, so train only if a test on your own sessions falls short.") if pick.get("model") else
                               "No smaller open model with public scores comes close to the helper bar.")
        elif tr["short_by"] > TRAIN_REACH:
            item.update(verdict="not worth it", base=tr["model"])
            item["why"].append(f"The smallest base with faithful summaries, {_short_id(tr['model'])}, is {tr['short_by'] * 100:.0f} points "
                               f"under the tool-use bar, more than the {TRAIN_REACH * 100:.0f} points training on your own examples can be "
                               "expected to make up.")
        else:
            item.update(verdict="worth trying", base=tr["model"], memory_gib=tr["memory_gib"], tier=tr["tier"])
            item["why"] += [
                f"{_short_id(tr['model'])} fits {tr['tier']} and writes faithful summaries ({tr['summary']:.2f}), but is "
                f"{tr['short_by'] * 100:.0f} points short on tool use, which training on your own tool steps teaches (the helper "
                f"that passes as is, {_short_id(pick['model'])}, needs {pick['tier']}).",
                f"Your logs hold {ex['count']:,} long {ex['tool']} outputs to learn from ({MIN_TRAIN} needed, {MIN_HOLDOUT} kept "
                "aside to test)."]
        if value is not None and item["verdict"] in ("worth trying", "not worth it"):
            item["why"].append(f"What it can earn: the same hand-off saving, about ${value:,.2f} per 30 days of what this work costs "
                               "you. On a flat plan that is plan usage, not money: it pays when you hit the plan's limits or already "
                               "have the machine.")
        out.append(item)
    if agent and not verdict.startswith("own"):
        tools = Counter(t for t in (_tool(calls[i].output) for i in idx) if t)
        total = sum(tools.values())
        top = tools.most_common(3)
        desk = plain.get("workstation")
        bar = plain.get("bar") or STRICT
        item = dict(direction="planner", title="An open model trained to be the boss of your agent jobs", examples=total,
                    base=desk["model"] if desk else None, why=[])
        if not desk:
            item["verdict"] = "not worth it"
            ws = plain.get("workstation_short")
            item["why"].append(f"The best open model that fits one workstation" + (
                f", {_short_id(ws['model'])}, holds {ws['window']:,} tokens, under the {plain.get('needed', 0):,} half of your steps "
                f"need, and is {-ws['gap'] * 100:.0f} points below yours." if ws else
                f" (up to {WORKSTATION} GB) cannot hold the {plain.get('needed', 0):,} tokens half of your steps need."))
        else:
            short = -desk["gap"] - bar
            item["verdict"] = "worth trying" if short <= TRAIN_REACH and total >= TOOL_MIN else "not worth it"
            item["why"].append(f"The best one that fits one workstation, {_short_id(desk['model'])} ({desk['tier']}, a "
                               f"{desk['window']:,}-token window that holds {desk['holds']:.0%} of your steps), is "
                               f"{-desk['gap'] * 100:.0f} points below yours on whole-job agent tests, {short * 100:.0f} more than the "
                               f"{bar * 100:.0f} points your long jobs allow.")
            if item["verdict"] != "worth trying" and total:
                item["why"].append(f"Your {total:,} tool steps ({sum(n for _, n in top) / total:.0%} to {', '.join(t for t, _ in top)}) "
                                   "would teach it your tools, but a gap that size is in planning long jobs, which a fine-tune on "
                                   "one person's steps is not expected to close.")
        contenders = [c for c in plain.get("contenders") or () if not desk or c["model"] != desk["model"]]
        if contenders and item["verdict"] != "worth trying":
            c = contenders[0]
            item["why"].append(f"Closer ones, like {_short_id(c['model'])} ({-c['gap'] * 100:.0f} points lower), need {c['tier']}.")
        out.append(item)
    if not agent:
        repeated = Counter(rows[i]["task"] for i in idx if rows[i]["repeated"] and rows[i]["routine"])
        task, count = repeated.most_common(1)[0] if repeated else (None, 0)
        if task:
            item = dict(direction=task, title=f"A small model for your repeated '{task}' requests", examples=count, why=[],
                        base=None)
            repeated_ids = [i for i in idx if rows[i]["task"] == task and rows[i]["repeated"] and rows[i]["routine"]]
            task_cost = task_value(repeated_ids) if task_value else money
            item["value_per_30_days"] = task_cost
            if count >= TRAIN_MIN and task_cost == 0:
                item["verdict"] = "not worth it"
                item["why"].append("Moving these repeated requests would save no charges on your current plan.")
            elif count >= TRAIN_MIN and task_cost is not None and upkeep is not None and task_cost <= upkeep:
                item["verdict"] = "not worth it"
                item["why"].append(f"{count:,} requests repeat the same routine template, but this work costs you about ${task_cost:,.2f} "
                                   f"per 30 days, no more than the ${upkeep:,.2f} a month a model of your own costs to run.")
            elif count >= TRAIN_MIN:
                base = bench.small_here(hw, 8192)
                item.update(verdict="worth trying", base=base)
                item["why"].append(f"{count:,} requests repeat the same routine template, so a small model can learn the pattern"
                                   + (f", starting from {_short_id(base)}, which fits the computer Onism ran on." if base else "."))
                if task_cost is not None:
                    item["why"].append(f"What it can earn: up to ${task_cost:,.2f} per 30 days, what this work costs you now"
                                       + (f", less ${upkeep:,.2f} a month to run it." if upkeep is not None else "."))
            else:
                item["verdict"] = "not yet"
                item["why"].append(f"{count:,} repeats of a routine template; Onism wants {TRAIN_MIN} before planning it.")
            out.append(item)
        if name == "conversation and writing":
            corrected = sum(bool(rows[i].get("correction")) for i in idx)
            item = dict(direction="writing style", title="A writer tuned on your corrections", examples=corrected, why=[],
                        base=None, value_per_30_days=money)
            if corrected < CORRECTIONS_MIN:
                item["verdict"] = "not yet"
                item["why"].append(f"{corrected:,} of your {len(idx):,} writing prompts correct an earlier answer; Onism wants "
                                   f"{CORRECTIONS_MIN} before tuning on them.")
            elif money is not None and money < MIN_OWN:
                item["verdict"] = "not worth it"
                item["why"].append(f"{corrected:,} corrected answers, but this work costs about ${money:,.2f} per 30 days of what you "
                                   f"pay, under the ${MIN_OWN:.0f} a month a model of your own needs to earn back.")
            else:
                item["verdict"] = "worth trying"
                item["why"].append(f"{corrected:,} answers you corrected show what you want instead.")
            out.append(item)
    return out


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
