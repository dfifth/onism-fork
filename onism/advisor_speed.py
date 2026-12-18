"""How fast an owned model would run on a machine, from public llama.cpp results (onism/data/speed-reference-*.json).

Each listed device ran one reference model, Llama 2 7B at Q4_0 (3.56 GiB, 6.74 billion parameters), all layers on one GPU.
Writing a token reads every active weight once, so writing speed scales with the bytes read per token. Two rules bracket it:

- size: the reference speed times reference size over model size. The slow end; in the bundled check
  (bench/speed_check) no measured speed fell below it.
- size plus overhead: a fixed share of the reference time (OVERHEAD) does not grow with size. The fast end; measured
  speeds came out up to about a quarter above it, never more.

Reading a prompt is compute bound: its speed scales with the operations per token, two per active parameter plus
attention over the context already read. The slow end counts the attention and takes PREFILL_RANGE[0] of that, the fast
end leaves the attention out and takes PREFILL_RANGE[1]; measured speeds at short context fell inside that band.

Mixture-of-experts models read only the experts a token uses. The catalog does not say how many parameters that is,
so only the slow end is given, as if every weight were read; the real speed is higher. Nothing here runs a model or
asks the network. A device that is not listed, a model that does not fit wholly in GPU memory, or a CPU gets no estimate.
"""
import json
import math
import re
import statistics
from functools import lru_cache
from pathlib import Path

from . import datafiles

DATA = Path(__file__).with_name("data")
GIB = 1024 ** 3
OVERHEAD = 0.34       # share of the reference writing time that does not scale with size (median fit on Apple chips)
PREFILL_RANGE = (0.95, 1.15)   # measured prompt reading fell within these shares of parameter scaling (bench/speed_check)
BREAK_S = 1800        # a gap over 30 minutes between requests of one session is a break, not the pace of work
MIN_GAPS = 10         # fewer gaps than this say nothing about your pace
_DROP = {"nvidia", "geforce", "amd", "radeon", "intel", "apple", "graphics", "gpu", "(r)", "(tm)", "blackwell"}


@lru_cache(maxsize=1)
def load():
    path = datafiles.latest("speed-reference", DATA)
    return json.loads(path.read_text(encoding="utf-8")) if path else None


def _key(name):
    """A device name reduced to the words that tell chips apart: vendor and board words, memory sizes and form factors go."""
    words = re.split(r"[\s_-]+", re.sub(r"\((r|tm)\)", " ", str(name).lower()))
    out = []
    for i, w in enumerate(words):
        if (not w or w in _DROP or re.fullmatch(r"\d+gb|gb|sxm\d*|hbm\d*e?", w)
                or re.fullmatch(r"\d+", w) and words[i + 1:i + 2] == ["gb"]):
            continue
        out.append("laptop" if w == "mobile" else w)
    return " ".join(out)


def _rows(backend, data):
    return [r for r in data["devices"] if r["backend"] == backend]


def lookup(name, backend=None, cores=None, data=None):
    """The listed result for one GPU, or None. NVIDIA cards use the CUDA board unless another runtime is stated, then
    Vulkan; other cards use Vulkan; Apple chips the Metal board, at the listed core count nearest below theirs."""
    data = data or load()
    if not data or not name:
        return None
    key = _key(name)
    if key.startswith("m") and re.fullmatch(r"m\d+( pro| max| ultra)?", key):
        rows = [r for r in _rows("Metal", data) if _key(r["device"]) == key]
        if not rows:
            return None
        below = [r for r in rows if cores and r.get("gpu_cores", 0) <= cores]
        row = max(below, key=lambda r: r["gpu_cores"]) if below else min(rows, key=lambda r: r["gpu_cores"])
        return dict(row, cores_known=bool(cores and row["gpu_cores"] == cores))
    order = [backend] if backend in ("CUDA", "Vulkan") else ["CUDA", "Vulkan"] if "nvidia" in str(name).lower() or \
        re.search(r"\b(rtx|gtx|tesla|quadro|titan|[ahlb]\d{2,3}s?)\b", key) else ["Vulkan"]
    for b in order:
        for r in _rows(b, data):
            if _key(r["device"]) == key:
                return dict(r)
    return None


def device(hw, placement):
    """The listed result for the GPU a model placed by advisor_hardware.place would run on, or (None, why)."""
    if placement not in ("gpu", "multi_gpu", "unified_gpu"):
        return None, ("it would not run wholly on a GPU here" if placement else "it does not fit here")
    cards = [g for g in hw.get("gpus") or [] if isinstance(g, dict) and (placement == "unified_gpu" or not g.get("integrated"))]
    if placement == "gpu":
        cards = sorted(cards, key=lambda g: g.get("vram_gib") or 0, reverse=True)[:1]
    found = [lookup(g.get("model"), hw.get("runtime"), g.get("gpu_cores") or hw.get("gpu_cores")) for g in cards]
    if not cards or not all(g.get("model") for g in cards):
        return None, "the GPU model is not known (name it in the profile's machine.gpus)"
    if None in found:
        names = ", ".join(sorted({str(g.get("model") or "an unnamed GPU") for g in cards})) or "this GPU"
        return None, f"{names} is not on the public llama.cpp boards Onism carries"
    # Split across cards, each token passes through every card in turn: the slowest card sets the pace.
    return min(found, key=lambda r: r["tg128"]), None


def model_speed(ref, weights_gib, params_b, context=0, kv_gib_per_token=0.0, attention_layers=None, moe=False, depth=None):
    """Writing and reading speeds in tokens per second, each (slow, fast); fast is None for a mixture of experts. Writing
    happens at `context`; prompt tokens are read at an average `depth` into the context (default `context`)."""
    data = load()
    base = data["reference"]
    read = weights_gib + kv_gib_per_token * context   # bytes read per written token, at this context
    slow = ref["tg128"] * base["size_gib"] / read
    t_ref = 1 / ref["tg128"]
    fast = None if moe else 1 / (read * (1 - OVERHEAD) * t_ref / base["size_gib"] + OVERHEAD * t_ref)
    ops = 2 * params_b * 1e9
    attention = 0.0
    depth = context if depth is None else depth
    if attention_layers and depth:
        width = math.sqrt(params_b * 1e9 / (12 * attention_layers))   # model width from size and depth, for a dense layout
        attention = 4 * attention_layers * width * depth
    ref_ops = 2 * base["parameters_billion"] * 1e9
    p_slow = ref["pp512"] * ref_ops / (ops + attention) * PREFILL_RANGE[0]
    p_fast = None if moe else ref["pp512"] * ref_ops / ops * PREFILL_RANGE[1]
    return dict(decode=(round(slow, 1), round(fast, 1) if fast else None),
                prefill=(round(p_slow), round(p_fast) if p_fast else None))


def request_seconds(speed, new_tokens, output_tokens):
    """Seconds for one request: read its new prompt tokens, write its output. (slow, fast); fast None when unknown."""
    (d_slow, d_fast), (p_slow, p_fast) = speed["decode"], speed["prefill"]
    slow = new_tokens / p_slow + output_tokens / d_slow
    fast = new_tokens / p_fast + output_tokens / d_fast if d_fast and p_fast else None
    return round(slow, 1), round(fast, 1) if fast is not None else None


def pace(sessions):
    """Median seconds between one request and the next in the same session, breaks left out, or None."""
    gaps = []
    for calls in sessions:
        stamps = sorted(c.timestamp for c in calls if c.timestamp is not None)
        gaps += [b - a for a, b in zip(stamps, stamps[1:]) if 0 < b - a <= BREAK_S]
    return round(statistics.median(gaps), 1) if len(gaps) >= MIN_GAPS else None


def estimate(ref, weights_gib, params_b, calls, sessions, kv_bytes=None, kv_factor=1.0, attention_layers=None, moe=False,
             where="here"):
    """Speeds and a typical request's time for the covered calls on a listed device, against the pace in your logs."""
    new = statistics.median(max(0, c.input_tokens - (c.cached_tokens or 0)) for c in calls)
    out = statistics.median(c.output_tokens for c in calls)
    context = statistics.median(c.input_tokens for c in calls)
    # New tokens follow the part of the prompt already read, so on average they sit half their own length before the end.
    speed = model_speed(ref, weights_gib, params_b, context, (kv_bytes or 0) * kv_factor / GIB, attention_layers, moe,
                        depth=max(0, context - new / 2))
    seconds = request_seconds(speed, new, out)
    return dict(device=ref["device"], backend=ref["backend"], where=where, source=load()["sources"][ref["backend"]],
                cores=ref.get("gpu_cores"), cores_known=ref.get("cores_known"), moe=moe, **speed,
                new_tokens=int(new), output_tokens=int(out), context=int(context), seconds=seconds,
                cached=any(c.cached_tokens for c in calls), pace=pace(sessions))


def against_pace(est):
    """How a typical request here compares with the time between your requests now: "slower" when even the fast end takes
    longer, "maybe slower" when only the slow end does, "keeps up" otherwise, None when the logs show no pace."""
    if not est or est.get("pace") is None:
        return None
    slow, fast = est["seconds"]
    return "slower" if fast is not None and fast > est["pace"] else "maybe slower" if slow > est["pace"] else "keeps up"


def _round(x):
    """Two significant figures: the estimate is not finer than that."""
    return f"{float(f'{x:.2g}'):,.0f}" if x >= 10 else f"{x:.1f}"


def _rate(pair):
    slow, fast = pair
    if fast is None:
        return f"at least {_round(slow)}"
    return _round(slow) if _round(slow) == _round(fast) else f"{_round(slow)}–{_round(fast)}"


def _secs(pair):
    slow, fast = pair
    fmt = (lambda s: f"{s:,.0f}") if slow >= 10 else (lambda s: f"{s:,.1f}")
    if fast is None:
        return f"up to {fmt(slow)}"
    return fmt(slow) if fmt(slow) == fmt(fast) else f"{fmt(fast)}–{fmt(slow)}"


def words(est):
    """Plain lines for the report."""
    if not est:
        return []
    chip = est["device"] + (f" ({est['cores']} GPU cores)" if est["backend"] == "Metal" and est.get("cores") else "")
    head = (f"Speed {est['where']}, from public llama.cpp results for {chip}: it would write {_rate(est['decode'])} "
            f"tokens a second and read {_rate(est['prefill'])} prompt tokens a second at your typical context of "
            f"{est['context']:,} tokens")
    lines = [head + (" (a mixture of experts: the slow end only, as if every weight were read)." if est["moe"] else ".")]
    typical = (f"A typical request ({est['new_tokens']:,} new prompt tokens"
               + ("" if est["cached"] else ", counting the whole prompt since your logs show no cache")
               + f", {est['output_tokens']:,} written) would take about {_secs(est['seconds'])} seconds")
    against = against_pace(est)
    if against is None:
        typical += "."
    elif against == "keeps up":
        typical += f", inside the {est['pace']:,.0f} seconds between your requests now."
    else:
        typical += (f"; your requests now come about {est['pace']:,.0f} seconds apart, so you "
                    + ("would" if against == "slower" else "may") + " wait longer than you do now.")
    lines.append(typical)
    if est["backend"] == "Metal" and not est.get("cores_known"):
        lines.append("Your GPU core count was not known, so the listed chip with the fewest cores was used.")
    return lines


def short_words(est):
    """One plain line for the first answer: how long a typical request would take. `words` gives the full estimate."""
    if not est:
        return []
    line = f"On {est['device']}, a typical request of yours would take about {_secs(est['seconds'])} seconds"
    against = against_pace(est)
    if against == "keeps up":
        return [line + f", inside the {est['pace']:,.0f} seconds between your requests now."]
    if against is None:
        return [line + "."]
    return [line + f"; your requests now come about {est['pace']:,.0f} seconds apart, so you "
            + ("would" if against == "slower" else "may") + " wait longer than you do now."]

