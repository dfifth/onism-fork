"""Small offline catalog and a one-stream memory screen. No model execution."""
import ctypes
import json
import math
import os
import platform
import re
import shutil
import subprocess
from datetime import date, datetime, timezone
from pathlib import Path
from urllib import request

from .advisor_catalog import KV_BYTES
from .errors import ConfigError
from .webclient import with_user_agent

LOCAL = "qwen3:4b"
HOSTED = "gpt-4o-mini"
RETRIEVED = "2026-12-14"
PUBLIC = "https://openrouter.ai/api/v1/models"
GIB = 1024 ** 3


def _hosted(version, context, limit, prompt, cached, output):
    return dict(provider="OpenAI", version=version, context=context, max_output=limit,
                input=prompt, cached=cached, output=output, license="Provider terms",
                modalities=["text", "image", "file"], tools=True, structured_outputs=True,
                url=PUBLIC, retrieved=RETRIEVED, evidence="OpenRouter list, USD per million tokens")


def _qwen(tag, version, download_gb, layers, kv_heads, parameters, reported, active=None):
    """Use card parameters and retain Ollama's separate build count for provenance."""
    model = tag.split(":")[1].upper() + ("-A3B" if active else "")
    base = f"https://huggingface.co/Qwen/Qwen3-{model}"
    return dict(provider="Qwen", version=version, input=None, cached=None, output=None,
                license="Apache-2.0", context=32768, parameters_billion=parameters,
                ollama_parameters_billion=reported, active_parameters_billion=active or parameters,
                architecture="mixture of experts" if active else "dense", download_gb=download_gb,
                layers=layers, kv_heads=kv_heads, head_dim=128, quantization="Q4_K_M",
                modalities=["text"], url=f"https://ollama.com/library/{tag}", card=base,
                config=base + "/blob/main/config.json", retrieved=RETRIEVED,
                evidence="Ollama build and upstream architecture")


_BUILDS = {
    "qwen3:0.6b": _qwen("qwen3:0.6b", "7df6b6e09427", .523, 28, 8, .6, .752),
    "qwen3:1.7b": _qwen("qwen3:1.7b", "8f68893c685c", 1.4, 28, 8, 1.7, 2.03),
    LOCAL: _qwen(LOCAL, "359d7dd4bcda", 2.5, 36, 8, 4, 4.02),
    "qwen3:8b": _qwen("qwen3:8b", "500a1f067a9f", 5.2, 36, 8, 8.2, 8.19),
    "qwen3:14b": _qwen("qwen3:14b", "bdbd181c33f2", 9.3, 40, 8, 14.8, 14.8),
    "qwen3:30b": _qwen("qwen3:30b", "ad815644918f", 19, 48, 4, 30.5, 30.5, 3.3),
}
LOCALS = tuple(_BUILDS)


MODELS = {
    HOSTED: _hosted(HOSTED, 128000, 16384, 0.15, 0.075, 0.60),
    "gpt-4o": _hosted("gpt-4o", 128000, 16384, 2.50, 1.25, 10),
    "gpt-4.1": _hosted("gpt-4.1-2025-04-14", 1047576, 32768, 2, 0.50, 8),
    "gpt-4.1-mini": _hosted("gpt-4.1-mini-2025-04-14", 1047576, 32768, 0.40, 0.10, 1.60),
    "gpt-5": _hosted("gpt-5-2025-08-07", 400000, 128000, 1.25, 0.125, 10),
    "gpt-5-mini": _hosted("gpt-5-mini-2025-08-07", 400000, 360000, .25, .03, 2),
    "gpt-5-codex": dict(_hosted("gpt-5-codex", 400000, 128000, 1.25, .125, 10), modalities=["text", "image"],
                        url="https://developers.openai.com/api/docs/models/gpt-5-codex", retrieved="2026-12-17",
                        evidence="Official model page (status: shut down): $1.25 input, $0.125 cached input, $10 output per "
                                 "million tokens; at most 272,000 input tokens, so no long-context tier applies"),
    "gpt-5.1": _hosted("gpt-5.1-20251113", 400000, 128000, 1.25, .125, 10),
    "gpt-5.1-codex": dict(_hosted("gpt-5.1-codex-20251113", 400000, 128000, 1.25, .13, 10),
                          modalities=["text", "image"]),
    "gpt-5.2": _hosted("gpt-5.2-20251211", 400000, 128000, 1.75, .175, 14),
    "gpt-5.2-codex": dict(_hosted("gpt-5.2-codex-20260114", 400000, 128000, 1.75, .175, 14),
                          modalities=["text", "image"]),
    "gpt-5.3-codex": _hosted("gpt-5.3-codex-20260224", 400000, 128000, 1.75, .175, 14),
    "gpt-5.4-mini": _hosted("gpt-5.4-mini-20260317", 400000, 128000, .75, .075, 4.5),
    "gpt-5.4": dict(_hosted("gpt-5.4-20260305", 1050000, 128000, 2.5, .25, 15), tier_start=272000),
    "gpt-5.5": dict(_hosted("gpt-5.5-20260423", 1050000, 128000, 5, .5, 30), tier_start=272000),
    "gemini-3.1-pro-preview": dict(_hosted("gemini-3.1-pro-preview-20260219", 1048576, 65536, 2, .2, 12),
                                   provider="Google", tier_start=200000,
                                   modalities=["audio", "file", "image", "text", "video"]),
    "qwen3-coder": dict(_hosted("qwen3-coder-480b-a35b-07-25", 262144, 65536, .3, .1, 1),
                        provider="Qwen", modalities=["text"]),
    **_BUILDS,
}
_PRICE_KEYS = {"input": "prompt", "cached": "input_cache_read", "output": "completion"}


def canonical(name):
    """Collapse only provider prefixes and documented versions of listed models."""
    if not isinstance(name, str):
        return name
    if name.removeprefix("ollama/") in LOCALS:
        return name.removeprefix("ollama/")
    for key, model in MODELS.items():
        bare = name.removeprefix(model["provider"].lower() + "/")
        if key not in LOCALS and bare in (key, model["version"]):
            return key
    return name


def long_context_terms():
    """{catalog id: prompt-length terms} from the providers' own pricing pages (onism/data/long-context-terms-*.json)."""
    files = sorted((Path(__file__).with_name("data")).glob("long-context-terms-*.json"))
    return json.loads(files[-1].read_text())["models"] if files else {}


def extended(snapshot):
    """Catalog snapshot hosted models in the same shape as MODELS. Curated MODELS entries win on conflict.

    Variants (:free, :batch, ...) are kept out of automatic matching because their price and terms differ.
    A record without an input or output price is unpriced, never free.
    """
    out = {}
    terms = long_context_terms()
    for rec in snapshot.get("hosted", []):
        price, ident = rec.get("price") or {}, rec["id"]
        if ident in terms and not rec.get("tier_start") and not rec.get("long_context"):
            # the provider's own prompt-length terms, for a record whose public list does not state them
            rec = dict(rec, **{k: terms[ident][k] for k in ("tier_start", "over_tier_price", "long_context") if k in terms[ident]})
        if ":" in ident or price.get("input") is None or price.get("output") is None:
            continue
        provider = ident.split("/")[0]
        out[ident] = dict(provider=provider, version=ident.split("/", 1)[-1], context=rec.get("context"),
                          max_output=rec.get("max_output"), input=price["input"], cached=price.get("cached"),
                          write=price.get("cache_write"), write_1h=price.get("cache_write_1h"), output=price["output"],
                          license="Open weights; hosted terms apply" if rec.get("open_weight") else "Provider terms",
                          modalities=rec.get("input_modalities") or ["text"], tools=rec.get("tools"),
                          structured_outputs=rec.get("structured_outputs"), released=rec.get("released"),
                          url=rec.get("source"), retrieved=rec.get("retrieved"),
                          evidence=("Official list price from the provider's own page. " + rec["evidence_note"]
                                    if rec.get("evidence") == "OFFICIAL" and rec.get("evidence_note") else
                                    "Public model list. Long-context tiers and regional prices unverified"),
                          from_catalog=True, open_weight=bool(rec.get("open_weight")),
                          price_evidence=rec.get("evidence") or "SECONDARY")
        if rec.get("tier_start"):
            out[ident]["tier_start"] = rec["tier_start"]  # above this prompt length the price is not the listed one
            over = rec.get("over_tier_price")
            if isinstance(over, dict) and over.get("input") is not None and over.get("output") is not None:
                # the provider's own higher prices for such prompts (cache reads and writes count towards the length)
                out[ident]["over_tier"] = dict(input=over["input"], cached=over.get("cached"), write=over.get("cache_write_5m"),
                                               write_1h=over.get("cache_write_1h"), output=over["output"])
        if str(rec.get("long_context") or "").startswith("flat"):
            out[ident]["long_context_flat"] = True
    return out


def resolve(name, index):
    """Match a logged model name to a unique catalog id: full id, or the part after the provider prefix."""
    if not isinstance(name, str):
        return None
    low = name.strip().lower()
    if low in index["ids"]:
        return index["ids"][low]
    tail = low.split("/", 1)[-1]
    found = index["tails"].get(tail)
    if found is None:
        # A dated snapshot of a listed model ("...-4-5-20251001" or "...-2026-05-14") is priced as the model it snapshots.
        bare = re.sub(r"-(?:\d{8}|\d{4}-\d{2}-\d{2})$", "", tail)
        if bare != tail:
            found = index["ids"].get(bare) or index["tails"].get(bare)
    return found


def index_of(models):
    ids = {k.lower(): k for k in models}
    tails = {}
    for k in models:
        tails.setdefault(k.split("/", 1)[-1].lower(), set()).add(k)
    return dict(ids=ids, tails={t: next(iter(v)) for t, v in tails.items() if len(v) == 1})


def _validate(prices):
    if not isinstance(prices, dict) or set(prices) != set(MODELS) - set(LOCALS):
        raise ConfigError("Expected the complete hosted price table")
    for item in prices.values():
        if not isinstance(item, dict) or item.keys() != _PRICE_KEYS.keys() or any(
            type(n) not in (int, float) or not 0 < n <= 10000 for n in item.values()
        ) or item["cached"] > item["input"]:
            raise ConfigError("Invalid USD per million tokens in price table")


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ConfigError("Repeated field in model data")
        result[key] = value
    return result


def _parse(payload):
    rows = json.loads(payload, object_pairs_hook=_unique)["data"]
    if not isinstance(rows, list):
        raise ConfigError("Expected a list of public models")
    prices = {}
    for row in rows:
        key = row["id"].split("/", 1)[-1]
        if key not in MODELS or key in LOCALS or row["id"] != MODELS[key]["provider"].lower() + "/" + key:
            continue
        if key in prices:
            raise ConfigError("Conflicting rows for a hosted model")
        rates = row["pricing"]
        if rates.get("overrides") and any(
                tier.get("min_prompt_tokens") != MODELS[key].get("tier_start") for tier in rates["overrides"]):
            raise ConfigError("Changed price tiers require a catalog review")
        if any(not isinstance(rates[k], str) for k in _PRICE_KEYS.values()):
            raise ConfigError("Unexpected token price format")
        prices[key] = {k: round(float(rates[v]) * 1e6, 10) for k, v in _PRICE_KEYS.items()}
    _validate(prices)
    changed = sorted(k for k, item in prices.items() if any(
        not math.isclose(MODELS[k][field], rate) for field, rate in item.items()))
    return dict(prices=prices, conflicts=changed, url=PUBLIC,
                retrieved=datetime.now(timezone.utc).date().isoformat())


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def refresh():
    """Only this explicit operation queries the network. The request has no user data."""
    try:
        req = request.Request(PUBLIC, headers=with_user_agent({}))
        with request.build_opener(_NoRedirect()).open(req, timeout=15) as response:
            payload = response.read(4000001)
        if len(payload) > 4000000:
            raise ConfigError("Public catalog exceeds size limit")
        return _parse(payload)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError, OverflowError) as exc:
        raise ConfigError("Could not retrieve or validate public model prices") from exc


def load_prices(path):
    """Treat the local file as untrusted. Never import free text into reports."""
    try:
        source = Path(path)
        if source.is_symlink() or not source.is_file() or source.stat().st_size > 65536:
            raise ConfigError("Expected a small regular price file")
        data = json.loads(source.read_bytes(), object_pairs_hook=_unique)
        retrieved = date.fromisoformat(data["retrieved"]).isoformat()
        prices = data["prices"]
        _validate(prices)
    except (OSError, KeyError, TypeError, ValueError, RecursionError) as exc:
        raise ConfigError("Invalid local price file") from exc
    return {**MODELS, **{k: dict(MODELS[k], **rates, price_date=retrieved,
                               evidence="User-supplied snapshot, USD per million tokens")
                        for k, rates in prices.items()}}


def _read(path):
    try:
        return Path(path).read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return ""


_SLOW_TOOLS = {"amd-smi": 10}   # a Python tool: its start-up alone can take a few seconds


def _probe(path, *args):
    # Fixed system binaries only. In particular never run executables in a session folder.
    try:
        return subprocess.check_output([path, *args], timeout=_SLOW_TOOLS.get(Path(path).name, 3), stderr=subprocess.DEVNULL,
                                       text=True, encoding="ascii", errors="ignore")
    except (OSError, subprocess.SubprocessError):
        return ""


_NAME = re.compile(r"[A-Za-z0-9 .()/+_-]{1,80}")


def _json(text):
    """The JSON value in a tool's output. Real outputs pasted from a terminal can start with warning or error lines
    (`[Error] ...`, a Python SyntaxWarning), so the value is read from the first line that parses to the end."""
    text = str(text or "")
    try:
        return json.loads(text)
    except ValueError:
        pass
    lines = text.splitlines()
    for i, line in enumerate(lines[:40]):
        if line.lstrip()[:1] in "{[" and line.strip():
            try:
                return json.loads("\n".join(lines[i:]))
            except ValueError:
                continue
    return None

# ---------------------------------------------------------------------------------------------------------------
# Device readers. Each parser takes text and is tested on fixtures. Probes run fixed system binaries read-only.


def _nvidia(path):
    return parse_nvidia_smi(_probe(path, "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"))


def parse_nvidia_smi(text):
    """`nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits`: one `name, MiB, MiB` line a card."""
    gpus = []
    for line in str(text or "").splitlines():
        match = re.fullmatch(r"([A-Za-z0-9 .()/-]{1,80}), *(\d+), *(\d+)", line.strip())
        if match:
            name, size, available = match.groups()
            gpus.append(dict(model=name, vendor="NVIDIA", backend="cuda", vram_gib=int(size)/1024, free_gib=int(available)/1024,
                             integrated=False, source="nvidia-smi"))
    return gpus


def parse_rocm_smi(text):
    """`rocm-smi --showproductname --showmeminfo vram --json`: {"card0": {"Card Series": ..., "VRAM Total Memory (B)": ...}}."""
    data = _json(text)
    gpus = []
    for key, card in sorted(data.items() if isinstance(data, dict) else []):
        if not (isinstance(card, dict) and re.fullmatch(r"card\d+", str(key))):
            continue
        total, used = (str(card.get("VRAM Total" + s, "")) for s in (" Memory (B)", " Used Memory (B)"))
        if not total.isdigit():
            continue
        name = _amd_name(*(card.get(k) for k in ("Card Series", "Card series", "Card Model", "Card model")),
                         gfx=card.get("GFX Version"))
        gpus.append(dict(model=name if name.lower().startswith("amd") else "AMD " + name, vendor="AMD", backend="rocm",
                         vram_gib=int(total)/GIB, free_gib=(int(total)-int(used))/GIB if used.isdigit() else None,
                         integrated=False, source="rocm-smi", card=str(key)))
    return gpus


def _amd_name(*names, gfx=None):
    """A card's name from rocm-smi or amd-smi. Some chips report "N/A" or a bare PCI id such as 0x1586 (Strix Halo);
    those fall back to the graphics target, so the card still has a readable name."""
    for name in names:
        name = name.strip() if isinstance(name, str) else ""
        if _NAME.fullmatch(name) and name.upper() not in ("N/A", "NA", "UNKNOWN") and not re.fullmatch(r"(?i)0x[0-9a-f]+", name):
            return name
    return "AMD GPU" + (f" ({gfx})" if isinstance(gfx, str) and re.fullmatch(r"gfx[0-9a-f]{3,5}", gfx) else "")


def parse_amd_smi(text):
    """`amd-smi static --asic --vram --json`: a list of cards (ROCm 6) or {"gpu_data": [...]} (ROCm 7), each with
    asic.market_name and vram.size as {"value": 16368, "unit": "MB"}; amd-smi's MB are MiB."""
    data = _json(text)
    cards = data.get("gpu_data") if isinstance(data, dict) else data
    gpus = []
    for i, card in enumerate(cards if isinstance(cards, list) else []):
        if not isinstance(card, dict):
            continue
        asic, vram = card.get("asic") or {}, card.get("vram") or {}
        size = vram.get("size") if isinstance(vram, dict) else None
        if isinstance(size, dict):
            value, unit = size.get("value"), str(size.get("unit", "MB"))
        else:
            match = re.fullmatch(r"\s*(\d+)\s*([KMG]i?B)\s*", str(size or ""))
            value, unit = (int(match[1]), match[2]) if match else (None, "")
        scale = {"KB": 1/1024**2, "KIB": 1/1024**2, "MB": 1/1024, "MIB": 1/1024, "GB": 1, "GIB": 1}.get(unit.upper())
        if not (isinstance(value, int) and value > 0 and scale and isinstance(asic, dict)):
            continue
        name = _amd_name(asic.get("market_name"), gfx=asic.get("target_graphics_version"))
        gpus.append(dict(model=name if name.lower().startswith("amd") else "AMD " + name, vendor="AMD", backend="rocm",
                         vram_gib=value * scale, free_gib=None, integrated=False, source="amd-smi",
                         card_index=card.get("gpu", i)))
    return gpus


def parse_xpu_smi(text):
    """`xpu-smi discovery -j` ({"device_list": [...]}) or one device's `xpu-smi discovery -d N -j` (a single object).
    Newer versions list devices without memory; the per-device query has memory_physical_size_byte, a JSON string."""
    data = _json(text)
    items = data.get("device_list", [data] if "device_name" in data else []) if isinstance(data, dict) else []
    gpus = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name, size = item.get("device_name"), str(item.get("memory_physical_size_byte", ""))
        if isinstance(name, str):
            # A device the driver cannot name yet is listed by PCI id: "Intel(R) Graphics [0xe211]" (Arc Pro B60).
            name = re.sub(r"\s*\[(0x[0-9a-fA-F]{4})\]$", r" (\1)", name.strip())
        drm = re.fullmatch(r"/dev/dri/(card\d+)", str(item.get("drm_device", "")))
        if isinstance(name, str) and _NAME.fullmatch(name):
            gpus.append(dict(model=name, vendor="Intel", backend="level_zero",
                             vram_gib=int(size)/GIB if size.isdigit() and int(size) else None, free_gib=None,
                             # Intel's integrated graphics always sits at PCI 00:02.0; discrete cards are on their own bus.
                             integrated=str(item.get("pci_bdf_address", "")).endswith("00:02.0"),
                             source="xpu-smi", device_id=item.get("device_id"),
                             **({"card": drm[1]} if drm else {})))
    return gpus


def parse_clinfo(text):
    """`clinfo --raw`: lines such as `[Platform/0] CL_DEVICE_NAME   name` and `CL_DEVICE_GLOBAL_MEM_SIZE   bytes`."""
    devices, current = [], None
    for line in str(text).splitlines():
        match = re.search(r"\bCL_DEVICE_(NAME|VENDOR|TYPE|GLOBAL_MEM_SIZE|HOST_UNIFIED_MEMORY)\s+(.+?)\s*$", line)
        if not match:
            continue
        field, value = match.groups()
        if field == "NAME":
            current = {"NAME": value}
            devices.append(current)
        elif current is not None:
            current.setdefault(field, value)
    gpus = []
    for d in devices:
        name, size, vendor = d["NAME"], d.get("GLOBAL_MEM_SIZE", ""), d.get("VENDOR")
        if size.isdigit() and "GPU" in d.get("TYPE", "").upper() and _NAME.fullmatch(name):
            # CL_TRUE: the device uses the computer's own memory (an integrated chip). Its global memory size is a share
            # of system RAM, not memory of its own, so it must not be read as VRAM.
            gpus.append(dict(model=name, vendor=vendor.split()[0] if vendor else None, backend="opencl",
                             vram_gib=int(size)/GIB, free_gib=None,
                             integrated=d.get("HOST_UNIFIED_MEMORY", "").upper() == "CL_TRUE", source="clinfo"))
    return gpus


def _drm_gpus(root="/sys/class/drm", reader=None, glob=None):
    """AMD and Intel cards from the kernel's DRM sysfs files. Reads only; integrated chips are marked as such."""
    reader = reader or _read
    cards = glob if glob is not None else Path(root).glob("card[0-9]*/device")
    gpus = []
    for card in cards:
        if not card.parent.name[4:].isdigit():
            continue
        vendor = {"0x1002": "AMD", "0x8086": "Intel"}.get(reader(card / "vendor"))
        if not vendor:
            continue
        size, used = (reader(card / ("mem_info_vram_" + key)) for key in ("total", "used"))
        lmem = reader(card.parent / "lmem_total_bytes")  # discrete Intel with the i915 driver
        gtt = reader(card / "mem_info_gtt_total")
        if vendor == "Intel" and lmem.isdigit():
            size, used = lmem, ""
        product = reader(card / "product_name")
        name = vendor + " " + product if re.fullmatch(r"[A-Za-z0-9 .()/-]{1,80}", product) else vendor
        discrete = size.isdigit() and int(size) > 0
        gpus.append(dict(model=name, vendor=vendor, backend="rocm" if vendor == "AMD" else "level_zero",
                         vram_gib=int(size)/GIB if discrete else None,
                         free_gib=(int(size)-int(used))/GIB if discrete and used.isdigit() else None,
                         # No dedicated memory file: the chip shares system memory, so it is not pooled with discrete cards.
                         integrated=not discrete or (vendor == "Intel" and not lmem.isdigit()),
                         shared_gtt_gib=int(gtt)/GIB if gtt.isdigit() else None, source="sysfs", card=card.parent.name))
    return gpus


def _merge_gpus(*groups):
    """One entry per physical device: later readers only fill fields that earlier ones left unknown."""
    out = []
    for group in groups:
        for gpu in group:
            same = next((g for g in out if g.get("vendor") == gpu.get("vendor") and g.get("card") and g.get("card") == gpu.get("card")), None)
            if same is None:
                same = next((g for g in out if g.get("vendor") == gpu.get("vendor")
                             and (g.get("model") == gpu.get("model") or g.get("model") == g.get("vendor"))
                             and g.get("source") != gpu.get("source") and abs((g.get("vram_gib") or 0) - (gpu.get("vram_gib") or 0)) < .05
                             and gpu.get("source") in ("clinfo", "xpu-smi", "rocm-smi", "amd-smi") and g.get("vram_gib")), None)
            if same:
                if same.get("model") == same.get("vendor") and gpu.get("model"):
                    same["model"] = gpu["model"]
                for k, v in gpu.items():
                    if same.get(k) is None and v is not None:
                        same[k] = v
            else:
                out.append(dict(gpu))
    return out


def _mac_memory():
    raw = _probe("/usr/sbin/sysctl", "-n", "hw.memsize").strip()
    total = int(raw) if raw.isdigit() else None
    stats = _probe("/usr/bin/vm_stat")
    size = re.search(r"page size of (\d+) bytes", stats)
    pages = re.findall(r"^Pages (?:free|inactive):\s+(\d+)", stats, re.M)
    if not size or len(pages) != 2 or not total:
        return total, None
    return total, min(total, int(size[1]) * sum(map(int, pages)))


# Default share of unified memory that macOS lets the GPU wire. Not an Apple guarantee: it is the rule published in the
# localLLMrig open data METHOD.md (CC BY 4.0, 2026-10) and agrees with one public measurement of 21.8 GB on a 32 GB
# M2 Max (RaynarDM apple-silicon-llm-benchmarks, Apache-2.0). `iogpu.wired_limit_mb`, read below, overrides it.
APPLE_GPU_SHARE = ((32, 0.67), (math.inf, 0.75))


def apple_working_set_gib(ram_gib, wired_limit_mb=None):
    """GPU working set on Apple Silicon: the configured wired limit when set, else the default share of unified memory."""
    if wired_limit_mb:
        return min(ram_gib, wired_limit_mb / 1024)
    return ram_gib * next(share for limit, share in APPLE_GPU_SHARE if ram_gib <= limit + 0.5)


def parse_gpu_cores(text):
    """GPU core count from `system_profiler SPDisplaysDataType` text, or None."""
    found = re.search(r"Total Number of Cores:\s*(\d+)", str(text))
    return int(found[1]) if found else None


def _windows_registry_gpus(winreg=None):
    """Video adapters from the display class registry key (read only). `HardwareInformation.qwMemorySize` is a 64-bit byte count."""
    try:
        winreg = winreg or __import__("winreg")
    except ImportError:
        return []
    gpus = []
    base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    for index in range(16):
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, f"{base}\\{index:04d}") as key:
                name = winreg.QueryValueEx(key, "DriverDesc")[0]
                try:
                    raw = winreg.QueryValueEx(key, "HardwareInformation.qwMemorySize")[0]
                except OSError:
                    raw = None
        except OSError:
            continue
        size = int.from_bytes(raw, "little") if isinstance(raw, (bytes, bytearray)) else raw
        vendor = ("NVIDIA" if "nvidia" in str(name).lower() else "AMD" if re.search("amd|radeon", str(name), re.I)
                  else "Intel" if "intel" in str(name).lower() else None)
        if vendor and isinstance(name, str) and _NAME.fullmatch(name.strip()):
            gpus.append(dict(model=name.strip(), vendor=vendor, backend="rocm" if vendor == "AMD" else "level_zero",
                             vram_gib=size/GIB if isinstance(size, int) and size > 0 else None, free_gib=None,
                             integrated=not (isinstance(size, int) and size > GIB), source="registry"))
    return gpus


def _windows_gpus():
    # Resolve System32 with the OS API, independent of user environment and PATH.
    directory = ctypes.create_unicode_buffer(32768)
    count = ctypes.windll.kernel32.GetSystemDirectoryW(directory, len(directory))
    found = []
    if 0 < count < len(directory):
        found = _nvidia(str(Path(directory.value) / "nvidia-smi.exe"))
    registry = [g for g in _windows_registry_gpus() if g["vendor"] != "NVIDIA" or not found]
    return found + registry


def _linux():
    mem = {k: int(v) * 1024 for k, v in re.findall(
        r"^(MemTotal|MemAvailable):\s+(\d+)", _read("/proc/meminfo"), re.M)}
    total, free = mem.get("MemTotal"), mem.get("MemAvailable")
    limit, used = (_read("/sys/fs/cgroup/memory." + k) for k in ("max", "current"))
    if limit.isdecimal() and total:
        total = min(total, int(limit))
        if used.isdecimal() and free is not None:
            free = min(free, max(0, total - int(used)))
    gpus = _nvidia("/usr/bin/nvidia-smi")
    sysfs = _drm_gpus()
    # Optional read-only vendor tools at fixed locations. A missing tool simply adds nothing.
    rocm = next((g for g in (parse_rocm_smi(_probe(p, "--showproductname", "--showmeminfo", "vram", "--json"))
                             for p in ("/opt/rocm/bin/rocm-smi", "/usr/bin/rocm-smi")) if g), [])
    if not rocm:
        # amd-smi replaces rocm-smi, which newer ROCm releases no longer ship.
        rocm = next((g for g in (parse_amd_smi(_probe(p, "static", "--asic", "--vram", "--json"))
                                 for p in ("/opt/rocm/bin/amd-smi", "/usr/bin/amd-smi")) if g), [])
    xpu = parse_xpu_smi(_probe("/usr/bin/xpu-smi", "discovery", "-j"))
    for g in xpu[:8]:
        if g["vram_gib"] is None and not g["integrated"] and isinstance(g.get("device_id"), int):
            # Newer xpu-smi lists devices without memory; the per-device query reports it.
            one = parse_xpu_smi(_probe("/usr/bin/xpu-smi", "discovery", "-d", str(g["device_id"]), "-j"))
            if one and one[0]["vram_gib"]:
                g["vram_gib"] = one[0]["vram_gib"]
    gpus += _merge_gpus(sysfs, rocm, xpu)
    if not any(g.get("vendor") in ("AMD", "Intel") and not g.get("integrated") for g in gpus):
        # OpenCL is the last resort for AMD and Intel memory. It reports a global memory size that can be capped by the driver.
        for g in parse_clinfo(_probe("/usr/bin/clinfo", "--raw")):
            if g["integrated"]:
                continue   # a share of system RAM, already counted as RAM
            vendor = "AMD" if re.match(r"(?i)advanced|amd", g.get("vendor") or "") else "Intel" if re.match(r"(?i)intel", g.get("vendor") or "") else None
            if vendor and not any(x.get("vendor") == vendor and not x.get("integrated") for x in gpus):
                gpus.append(dict(g, vendor=vendor))
    return total, free, gpus


def _installed():
    """Only stat allowlisted Ollama manifest names, without listing private tags."""
    found = []
    try:
        path = Path.home()
        for part in (".ollama", "models", "manifests", "registry.ollama.ai", "library"):
            path = path / part
            if path.is_symlink():
                return []
        for tag in LOCALS:
            family, variant = tag.split(":")
            folder = path / family
            manifest = folder / variant
            if not folder.is_symlink() and not manifest.is_symlink() and manifest.is_file():
                found.append(tag)
    except (OSError, RuntimeError):
        pass
    return found


# ---------------------------------------------------------------------------------------------------------------
# Existing downloads. Documented locations only. Files are listed and sized, never opened except small Ollama manifests,
# which are JSON read with a size cap. Nothing found here is ever executed.
_MAX_ENTRIES = 400


def _regular(path):
    try:
        return path.is_file() and not path.is_symlink()
    except OSError:
        return False


def _ollama(root):
    found = []
    base = Path(root) / "manifests" / "registry.ollama.ai"
    try:
        if base.is_symlink() or not base.is_dir():
            return found
        for manifest in sorted(base.glob("*/*/*"))[:_MAX_ENTRIES]:
            if not _regular(manifest) or manifest.stat().st_size > 1 << 20:
                continue
            parts = manifest.relative_to(base).parts
            name = (parts[1] if parts[0] == "library" else f"{parts[0]}/{parts[1]}") + ":" + parts[2]
            try:
                layers = json.loads(manifest.read_text(encoding="utf-8")).get("layers", [])
            except (OSError, ValueError, AttributeError):
                layers = []
            size = sum(layer.get("size", 0) for layer in layers
                       if isinstance(layer, dict) and str(layer.get("mediaType", "")).endswith("image.model")
                       and isinstance(layer.get("size"), int))
            found.append(dict(name=name, size_gib=round(size / GIB, 3) if size else None, format="ollama"))
    except (OSError, ValueError):
        pass
    return found


def _gguf_files(root, depth=3):
    found = []
    try:
        base = Path(root)
        if base.is_symlink() or not base.is_dir():
            return found
        for pattern in ("*.gguf", "*/*.gguf", "*/*/*.gguf")[:depth]:
            for item in sorted(base.glob(pattern)):
                if _regular(item) and len(found) < _MAX_ENTRIES:
                    found.append(dict(name=str(item.relative_to(base)).replace("\\", "/"), size_gib=round(item.stat().st_size / GIB, 3),
                                      format="gguf"))
    except OSError:
        pass
    return found


def _hf_cache(root):
    found = []
    try:
        base = Path(root)
        if base.is_symlink() or not base.is_dir():
            return found
        for repo in sorted(base.glob("models--*"))[:_MAX_ENTRIES]:
            if repo.is_symlink() or not repo.is_dir():
                continue
            blobs = repo / "blobs"
            size = 0
            if blobs.is_dir() and not blobs.is_symlink():
                size = sum(f.stat().st_size for f in list(blobs.iterdir())[:2000] if _regular(f))
            found.append(dict(name=repo.name[len("models--"):].replace("--", "/"), size_gib=round(size / GIB, 3), format="huggingface-cache"))
    except OSError:
        pass
    return found


def inventory(home=None, environ=None, system=None, names=True):
    """Models already on disk, by documented location. Read only. Returns counts and sizes; names when `names`."""
    home = Path(home) if home else Path.home()
    environ = os.environ if environ is None else environ
    system = system or platform.system()
    ollama = Path(environ.get("OLLAMA_MODELS") or home / ".ollama" / "models")
    if system == "Windows":
        llama = Path(environ.get("LLAMA_CACHE") or Path(environ.get("LOCALAPPDATA", home / "AppData" / "Local")) / "llama.cpp")
    elif system == "Darwin":
        llama = Path(environ.get("LLAMA_CACHE") or home / "Library" / "Caches" / "llama.cpp")
    else:
        llama = Path(environ.get("LLAMA_CACHE") or Path(environ.get("XDG_CACHE_HOME") or home / ".cache") / "llama.cpp")
    hub = Path(environ.get("HF_HUB_CACHE") or Path(environ.get("HF_HOME") or home / ".cache" / "huggingface") / "hub")
    sources = {"ollama": _ollama(ollama), "lm_studio": _gguf_files(home / ".lmstudio" / "models")
               or _gguf_files(home / ".cache" / "lm-studio" / "models"),
               "llama_cpp_cache": _gguf_files(llama, 1), "huggingface_cache": _hf_cache(hub)}
    out = {}
    for key, rows in sources.items():
        if rows:
            out[key] = dict(count=len(rows), total_gib=round(sum(r["size_gib"] or 0 for r in rows), 2))
            if names:
                out[key]["models"] = rows[:50]
    return out


def detect():
    system, arch = platform.system(), platform.machine()
    total = available = disk = None
    gpus = []
    working_set = cores = None
    if system == "Linux":
        total, available, gpus = _linux()
    elif system == "Darwin":
        total, available = _mac_memory()
        chip = _probe("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string").strip()
        if re.fullmatch(r"Apple M[0-9]+( Pro| Max| Ultra)?", chip):
            cores = parse_gpu_cores(_probe("/usr/sbin/system_profiler", "SPDisplaysDataType"))
            wired = _probe("/usr/sbin/sysctl", "-n", "iogpu.wired_limit_mb").strip()
            if total:
                working_set = apple_working_set_gib(total / GIB, int(wired) if wired.isdigit() else None)
            gpus.append(dict(model=chip, vendor="Apple", backend="metal", vram_gib=None, free_gib=None, integrated=True,
                             gpu_cores=cores, source="sysctl"))
    elif system == "Windows":
        gpus = _windows_gpus()
        # MEMORYSTATUSEX starts with two DWORDs followed by seven DWORDLONGs.
        state = (ctypes.c_ulonglong * 8)()
        state[0] = ctypes.sizeof(state)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
            total, available = state[1], state[2]
    try:
        disk = shutil.disk_usage(Path.home()).free / GIB
    except (OSError, RuntimeError):
        pass
    largest = max(gpus, key=lambda g: g["vram_gib"] or 0, default={})
    numbers = [g["vram_gib"] for g in gpus if g.get("vram_gib") and not g.get("integrated")]
    try:
        stored = inventory()
    except (OSError, RuntimeError, ValueError):
        stored = {}
    info = dict(os=system, architecture=arch, logical_cores=os.cpu_count(),
                ram_gib=total/GIB if total else None, disk_gib=disk,
                available_gib=available/GIB if available is not None else None,
                unified=system == "Darwin" and (arch == "arm64" or bool(gpus)), gpus=gpus,
                vram_gib=largest.get("vram_gib"), free_vram_gib=largest.get("free_gib"),
                gpu_count=len(gpus), total_vram_gib=sum(numbers) if numbers else None,
                manifest_tags=_installed(),
                runtimes=[name for name in ("ollama", "lms", "llama-cli", "llama-server", "mlx_lm.generate") if shutil.which(name)])
    if working_set is not None:
        info["gpu_working_set_gib"] = working_set
    if cores:
        info["gpu_cores"] = cores
    if stored:
        info["inventory"] = stored
    return info


# ---------------------------------------------------------------------------------------------------------------
# Memory model. One place decides where a model of a given size can live, for bundled builds and catalog models alike.

GPU_EXTRA_GIB = 0.5      # assumption: one more compute buffer per additional GPU used
POOL_FLOOR = 0.25        # assumption: a card under a quarter of the largest card's memory is display-only, not pooled


def _gpu_room(hw):
    """(usable GPU memory in GiB, count of GPUs used, split detail). Pools cards only when every card reports its memory,
    all are from one vendor and none is integrated. Layer or row splitting divides weights and cache in proportion
    to free memory, so the sum of usable memory is the capacity. Otherwise only the largest single card counts."""
    single = min(hw.get("vram_gib") or 0, hw.get("free_vram_gib") if hw.get("free_vram_gib") is not None
                 else (hw.get("vram_gib") or 0)) * 0.85
    cards = [g for g in hw.get("gpus") or [] if isinstance(g, dict)]
    discrete = [g for g in cards if not g.get("integrated")]
    if len(discrete) < 2 or any(not isinstance(g.get("vram_gib"), (int, float)) or g["vram_gib"] <= 0 for g in discrete) \
            or len({g.get("vendor") or str(g.get("model", "")).split(" ")[0] for g in discrete}) != 1:
        return single, 1, None
    top = max(g["vram_gib"] for g in discrete)
    usable = []
    for g in discrete:
        free = g.get("free_gib") if g.get("free_gib") is not None else g["vram_gib"]
        if g["vram_gib"] >= POOL_FLOOR * top and min(g["vram_gib"], free) * 0.85 > GPU_EXTRA_GIB:
            usable.append((g, min(g["vram_gib"], free) * 0.85))
    if len(usable) < 2:
        return single, 1, None
    room = sum(u for _, u in usable) - GPU_EXTRA_GIB * (len(usable) - 1)
    split = [dict(model=g.get("model"), usable_gib=round(u, 2)) for g, u in usable]
    return max(room, single), len(usable), split


def _host_room(hw):
    ram = hw.get("ram_gib") or 0
    free = hw.get("available_gib")
    reserved = hw.get("apps_reserved_gib") or 0
    return min(ram - 2, free if free is not None else ram * 0.65) - reserved


def place(hw, required, weights_gib=None, kv_gib=0.0, layers=None):
    """Where does a model needing `required` GiB (weights, cache and runtime) fit on this machine?

    Returns dict(status, reason, placement, extra). Status is LIKELY_USABLE (fits with headroom), THEORETICAL (fits total
    memory only, or needs partial offload or settings changes) or INCOMPATIBLE. Speed is never estimated here.
    `extra` holds optional details that are added to reports only when they differ from the plain single-pool case.
    """
    ram, gpu = hw.get("ram_gib") or 0, hw.get("vram_gib") or 0
    room = _host_room(hw)
    vroom, used, split = _gpu_room(hw)
    extra = {}
    if split:
        extra["gpu_split"] = split
    if hw.get("apps_reserved_gib"):
        extra["apps_reserved_gib"] = hw["apps_reserved_gib"]
    pooled_total = sum(g["vram_gib"] for g in hw.get("gpus") or [] if isinstance(g, dict) and g.get("vram_gib")
                       and not g.get("integrated")) if split else gpu
    theory = max(ram, pooled_total) >= required
    if vroom >= required and room >= 1:
        if used > 1:
            return dict(status="LIKELY_USABLE", placement="multi_gpu", extra=extra,
                        reason=f"Estimated fit split across {used} GPUs (layer split, proportional to free memory)")
        return dict(status="LIKELY_USABLE", placement="gpu", extra=extra, reason="Estimated fit on one GPU")
    working = hw.get("gpu_working_set_gib") if hw.get("unified") else None
    if working is not None:
        unified_room = max(0.0, min(room, working - 0.0))
        extra["gpu_working_set_gib"] = round(working, 2)
        if unified_room >= required:
            return dict(status="LIKELY_USABLE", placement="unified_gpu", extra=extra,
                        reason="Estimated unified memory fit within the default GPU working set")
        if room >= required:
            return dict(status="THEORETICAL", placement="unified_over_working_set", extra=extra,
                        reason=f"Fits unified memory but not the default GPU working set (about {working:.1f} GiB). "
                               "CPU-only inference works and is slower. Raising the macOS wired limit is a system setting Onism never changes")
    elif room >= required:
        return dict(status="LIKELY_USABLE", placement="unified" if hw.get("unified") else "cpu", extra=extra,
                    reason="Estimated unified memory fit" if hw.get("unified") else "Estimated CPU memory fit")
    # Partial offload: some layers on the GPU, the rest in system memory.
    if vroom > 1 and room > 0 and vroom + room >= required and weights_gib:
        fraction = min(1.0, max(0.0, (vroom - 1.0) / max(required - 1.0, 1e-9)))
        speed = ("mostly on the GPU, so speed is closer to GPU class" if fraction >= 0.9 else
                 "split between GPU and system memory, so the system-memory share limits speed" if fraction >= 0.5 else
                 "mostly in system memory, so expect speed close to CPU class")
        offload = dict(gpu_fraction=round(fraction, 2), speed_class=speed)
        if layers:
            offload["gpu_layers"] = int(layers * fraction)
            offload["layers"] = layers
        extra["offload"] = offload
        return dict(status="THEORETICAL", placement="partial_offload", extra=extra,
                    reason=f"Needs partial GPU offload (about {fraction:.0%} of the model on the GPU), {speed}")
    if theory:
        return dict(status="THEORETICAL", placement=None, extra=extra, reason="Insufficient memory headroom or missing RAM information")
    return dict(status="INCOMPATIBLE", placement=None, extra=extra, reason="Insufficient memory headroom or missing RAM information")


_MACHINE_KEYS = {"apps_reserved_gib", "kv_cache", "runtime", "gpus", "remote", "gpu_cores", "ram_gib"}


def apply_machine(hw, machine):
    """Merge user-stated machine details into detected or manual hardware. No network and no execution.

    Fields: apps_reserved_gib (memory other programs keep), kv_cache (f16, q8_0 or q4_0), runtime (CUDA, Metal, Vulkan,
    ROCm, SYCL, MLX) and gpus ([{model, vram_gib, count}]). A `remote` object describes a rented or other machine:
    {name, ram_gib, gpus: [{model, vram_gib, count}], hourly_usd}. It replaces local hardware for the analysis.
    """
    if machine in (None, {}):
        return hw
    if not isinstance(machine, dict) or set(machine) - _MACHINE_KEYS:
        raise ConfigError("machine accepts " + ", ".join(sorted(_MACHINE_KEYS)))
    hw = dict(hw)

    def number(name, source, high=1e6):
        value = source[name]
        if type(value) not in (int, float) or not 0 <= value <= high:
            raise ConfigError(f"{name} needs a number between 0 and {high:g}")
        return value

    def cards(items):
        if not isinstance(items, list) or not 1 <= len(items) <= 64:
            raise ConfigError("gpus needs a list of 1 to 64 entries")
        out = []
        for item in items:
            if not isinstance(item, dict) or set(item) - {"model", "vram_gib", "count", "free_gib"} or "vram_gib" not in item:
                raise ConfigError("Each GPU needs vram_gib and optional model, count, free_gib")
            model = item.get("model", "GPU")
            if not isinstance(model, str) or not _NAME.fullmatch(model):
                raise ConfigError("GPU model names use letters, digits, spaces and . ( ) / + _ -")
            count = item.get("count", 1)
            if type(count) is not int or not 1 <= count <= 64:
                raise ConfigError("GPU count must be 1 to 64")
            vram = number("vram_gib", item, 4096)
            free = number("free_gib", item, 4096) if "free_gib" in item else None
            vendor = ("NVIDIA" if re.search("nvidia|rtx|gtx|tesla|quadro|titan|geforce|^[ahlpv]\\d{2,3}", model, re.I)
                      else "AMD" if re.search("amd|radeon|instinct|^mi\\d", model, re.I)
                      else "Intel" if re.search("intel|arc", model, re.I) else None)
            out += [dict(model=model, vendor=vendor, vram_gib=vram, free_gib=free, integrated=False, source="user profile")] * count
        return out

    remote = machine.get("remote")
    if remote is not None:
        if not isinstance(remote, dict) or set(remote) - {"name", "ram_gib", "gpus", "hourly_usd"} or "gpus" not in remote:
            raise ConfigError("remote needs gpus and optional name, ram_gib, hourly_usd")
        gpus = cards(remote["gpus"])
        hw.update(remote=True, gpus=gpus, vram_gib=max(g["vram_gib"] for g in gpus), free_vram_gib=None, unified=False,
                  total_vram_gib=sum(g["vram_gib"] for g in gpus), gpu_count=len(gpus),
                  ram_gib=number("ram_gib", remote) if "ram_gib" in remote else hw.get("ram_gib"), available_gib=None)
        hw.pop("gpu_working_set_gib", None)
        hw.pop("inventory", None)
        if "name" in remote:
            hw["remote_name"] = str(remote["name"])[:60]
        if "hourly_usd" in remote:
            hw["remote_hourly_usd"] = number("hourly_usd", remote, 1e5)
    elif "gpus" in machine:
        gpus = cards(machine["gpus"])
        hw.update(gpus=gpus, vram_gib=max(g["vram_gib"] for g in gpus), free_vram_gib=None, gpu_count=len(gpus),
                  total_vram_gib=sum(g["vram_gib"] for g in gpus))
    if "apps_reserved_gib" in machine:
        hw["apps_reserved_gib"] = number("apps_reserved_gib", machine, 4096)
    if "kv_cache" in machine:
        if machine["kv_cache"] not in KV_BYTES:
            raise ConfigError("kv_cache must be one of " + ", ".join(KV_BYTES))
        hw["kv_cache"] = machine["kv_cache"]
    if "runtime" in machine:
        if machine["runtime"] not in RUNTIMES:
            raise ConfigError("runtime must be one of " + ", ".join(RUNTIMES))
        hw["runtime"] = machine["runtime"]
    if "gpu_cores" in machine:
        hw["gpu_cores"] = int(number("gpu_cores", machine, 1024))
    if "ram_gib" in machine and remote is None:
        hw["ram_gib"] = number("ram_gib", machine, 1e5)
    return hw


RUNTIMES = ("CUDA", "Metal", "Vulkan", "ROCm", "SYCL", "MLX")


def fit(hw, context, model=LOCAL, streams=1):
    """Screen the distributed build at the requested concurrent streams.

    Cards are pooled only under the rule in `_gpu_room`; a partial GPU offload is reported but never counts as feasible.
    """
    if type(streams) is not int or not 1 <= streams <= 128:
        raise ConfigError("Expected 1–128 streams")
    if model not in LOCALS:
        raise ConfigError("Expected a supported local model")
    build = MODELS[model]
    # Cache bytes per value: FP16 unless the profile says the runtime quantizes keys and values. All experts' weights must fit.
    kv = 2 * build["layers"] * build["kv_heads"] * build["head_dim"] * KV_BYTES[hw.get("kv_cache", "f16")] * context * streams / GIB
    weights = build["download_gb"] * 1e9 / GIB
    disk_needed = math.ceil(weights * 1.1)
    required = math.ceil((weights + kv + hw.get("runtime_overhead_gib", 1)) * 100) / 100
    disk = hw.get("disk_gib")
    ram = hw.get("ram_gib") or 0
    result = dict(feasible=False, required_gib=required, context=context)
    if not 0 < context <= build["context"]:
        reason, found = "Outside the supported context window", None
    elif disk is not None and disk < disk_needed:
        reason, found = f"Allow {disk_needed} GiB free disk for the download", None
    else:
        found = place(hw, required, weights, kv, build["layers"])
        reason = found["reason"]
        result["feasible"] = found["status"] == "LIKELY_USABLE"
    pooled = sum(g["vram_gib"] for g in hw.get("gpus") or [] if isinstance(g, dict) and g.get("vram_gib") and not g.get("integrated")) \
        if found and found["extra"].get("gpu_split") else hw.get("vram_gib") or 0
    result["theoretical_fit"] = max(ram, pooled) >= required or bool(found and found["status"] == "THEORETICAL"
                                                                      and found["placement"] == "partial_offload")
    result["reason"] = reason + ". Speed and runtime compatibility untested."
    if found and (found["extra"] or hw.get("kv_cache", "f16") != "f16"):
        result["memory_plan"] = dict(found["extra"], placement=found["placement"], kv_cache=hw.get("kv_cache", "f16"),
                                     weights_gib=round(weights, 2), cache_gib=round(kv, 2))
    return result


