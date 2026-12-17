"""Versioned public model catalog. Public data only: nothing here reads or sends user history.

A snapshot joins two public sources and keeps provenance for every record:
  OpenRouter model list   hosted prices (USD per million tokens), context, modalities, tool and
                          structured-output support, release time, open-weight flag, Hugging Face id
  Hugging Face model API  parameter count, license, and config.json architecture fields
Unknown fields stay None. A missing price is never treated as free. Sizes at a quantization are
estimates from parameter count and nominal bits per weight, and say so.
"""
import json
import math
import re
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from .errors import ConfigError

SCHEMA = 1
OPENROUTER = "https://openrouter.ai/api/v1/models"
HUGGINGFACE = "https://huggingface.co"
VLLM_MODELS = "https://raw.githubusercontent.com/vllm-project/vllm/main/docs/models/supported_models.md"
BUNDLED = Path(__file__).with_name("data") / "catalog-2026-12-14.json"
GIB = 1024 ** 3
KV_BYTES = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}  # ggml block layouts: scale plus 32 values
# Nominal bits per weight. Real files differ by tensor mix, so every derived size is an estimate.
QUANTS = {"Q4_K_M": 4.85, "Q5_K_M": 5.7, "Q8_0": 8.5, "BF16": 16.0}
MAX_BYTES = 8 << 20
# Name hints are guesses. They are kept only as `role_hints_unconfirmed` and never set `roles` alone.
ROLE_HINTS = (
    ("coding", r"cod(?:e|er|ex)\b|devstral|codestral|swe"),
    ("translation", r"\bmt\b|translat"),
    ("vision-language", r"\bvl\b|vision|omni|ocr"),
    ("math-reasoning", r"math|reason|think|r1\b|prover"),
    ("embedding", r"embed"),
)
# Structured Hugging Face metadata that documents what a model is for.
PIPELINE_ROLES = {
    "image-text-to-text": "vision-language", "visual-question-answering": "vision-language",
    "image-to-text": "vision-language", "video-text-to-text": "vision-language",
    "document-question-answering": "document-extraction", "translation": "translation",
    "feature-extraction": "embedding", "sentence-similarity": "embedding", "text-ranking": "reranking",
    "text-classification": "classification", "token-classification": "token-classification",
    "zero-shot-classification": "classification", "fill-mask": "encoder"}
TAG_ROLES = {"code": "coding", "coding": "coding", "code-generation": "coding", "math": "math-reasoning",
             "ocr": "document-extraction", "document-understanding": "document-extraction",
             "translation": "translation", "reranker": "reranking"}
# Benchmark names a model card cites. Citing is evidence the card claims the ability, not that it holds.
CARD_BENCHMARKS = {
    "coding": ("HumanEval", "MBPP", "LiveCodeBench", "SWE-bench", "BigCodeBench", "CRUXEval", "Aider"),
    "math-reasoning": ("GSM8K", "MATH-500", "AIME", "MATH", "OlympiadBench", "HMMT"),
    "translation": ("FLORES", "WMT"),
    "vision-language": ("MMMU", "MathVista", "ChartQA", "MMBench", "RealWorldQA"),
    "document-extraction": ("DocVQA", "OCRBench", "OmniDocBench", "InfoVQA", "TextVQA")}
PERMISSIVE = {"apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause", "isc", "cc0-1.0", "cc-by-4.0", "unlicense", "zlib"}
COPYLEFT = {"gpl-3.0", "gpl-2.0", "agpl-3.0", "lgpl-3.0", "cc-by-sa-4.0", "cc-by-nc-4.0", "cc-by-nc-sa-4.0", "mpl-2.0"}
ENCODER_PIPELINES = ("feature-extraction", "sentence-similarity", "text-ranking", "text-classification",
                     "token-classification", "zero-shot-classification", "fill-mask")
# Bytes per parameter for the dtypes the Hugging Face safetensors summary reports.
DTYPE_BYTES = {"F64": 8, "F32": 4, "BF16": 2, "F16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1,
               "F8_E4M3": 1, "F8_E5M2": 1, "BOOL": 1}


_ALLOWED = ("https://openrouter.ai/", "https://huggingface.co/", "https://raw.githubusercontent.com/vllm-project/vllm/")


def _read(url, limit, timeout):
    if not url.startswith(_ALLOWED):
        raise ConfigError("Public model data may only come from the documented hosts")
    request = urllib.request.Request(url, headers={"User-Agent": "onism-catalog"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read(limit + 1)
    if len(raw) > limit:
        raise ConfigError("Public response exceeded the size limit")
    return raw


def _get(url, limit=MAX_BYTES, timeout=40):
    return json.loads(_read(url, limit, timeout))


def _get_text(url, limit=1 << 19, timeout=40):
    return _read(url, limit, timeout).decode("utf-8", "replace")


_REAL_GET = _get


def _price(value):
    """USD per token string to USD per million tokens, or None. Unknown is never zero."""
    try:
        number = float(value) * 1e6
    except (TypeError, ValueError):
        return None
    return round(number, 6) if math.isfinite(number) and number >= 0 else None


def _date(seconds):
    try:
        return datetime.fromtimestamp(seconds, timezone.utc).date().isoformat()
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def hosted_record(entry, retrieved):
    pricing = entry.get("pricing") or {}
    arch = entry.get("architecture") or {}
    params = set(entry.get("supported_parameters") or ())
    ident = entry["id"]
    return dict(
        id=ident, provider=ident.split("/")[0], name=entry.get("name"), released=_date(entry.get("created")),
        context=entry.get("context_length"), max_output=(entry.get("top_provider") or {}).get("max_completion_tokens"),
        input_modalities=arch.get("input_modalities"), output_modalities=arch.get("output_modalities"),
        tools="tools" in params, structured_outputs="structured_outputs" in params or "response_format" in params,
        price=dict(input=_price(pricing.get("prompt")), cached=_price(pricing.get("input_cache_read")),
                   cache_write=_price(pricing.get("input_cache_write")), output=_price(pricing.get("completion")),
                   unit="USD per million tokens"),
        open_weight=bool(entry.get("is_open_weight")), huggingface=entry.get("hugging_face_id") or None,
        expires=entry.get("expiration_date"), source=f"{OPENROUTER}", retrieved=retrieved)


def name_hints(*texts):
    """Roles guessed from a model name. Unconfirmed: never used alone to set a role."""
    blob = " ".join(t for t in texts if t).lower()
    return [role for role, pattern in ROLE_HINTS if re.search(pattern, blob)]


roles = name_hints  # earlier name, kept for callers


_RECURRENT = re.compile(r"linear|mamba|ssm|recurrent|conv|state|rwkv|gated_delta", re.I)


def parse_config(config):
    """Architecture fields that decide memory. Only values present in config.json are returned."""
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    layers = text.get("num_hidden_layers") or text.get("n_layer") or text.get("num_layers")
    kinds, pattern = text.get("layer_types"), text.get("hybrid_override_pattern")
    attention = layers
    if isinstance(kinds, list) and kinds:
        attention = sum(1 for k in kinds if not _RECURRENT.search(str(k)))
    elif isinstance(pattern, str) and pattern:  # Mamba-style hybrids mark attention layers with '*'
        attention = pattern.count("*")
    heads = text.get("num_attention_heads")
    kv_heads = text.get("num_key_value_heads", heads)
    head_dim = text.get("head_dim") or (text.get("hidden_size") // heads if text.get("hidden_size") and heads else None)
    return dict(model_type=config.get("model_type"), layers=layers, attention_layers=attention,
                kv_heads=kv_heads, head_dim=head_dim,
                experts=text.get("num_experts") or text.get("n_routed_experts") or text.get("num_local_experts"),
                experts_active=text.get("num_experts_per_tok") or text.get("num_experts_per_token"),
                kv_latent_rank=text.get("kv_lora_rank"), rope_head_dim=text.get("qk_rope_head_dim"),
                hybrid_attention=bool(layers and attention is not None and attention < layers),
                max_position=text.get("max_position_embeddings"))


def kv_bytes_per_token(arch):
    """FP16 bytes of cache per token, or None. Latent (MLA) caches store rank + rope dims per layer."""
    layers = arch.get("attention_layers")
    if layers is None:
        return None
    if arch.get("kv_latent_rank"):
        return layers * (arch["kv_latent_rank"] + (arch.get("rope_head_dim") or 0)) * 2 if arch.get("rope_head_dim") else None
    if not (arch.get("kv_heads") and arch.get("head_dim")):
        return None
    return 2 * layers * arch["kv_heads"] * arch["head_dim"] * 2


def name_size(*texts):
    """A parameter count written in the model name, in billions, to cross-check the card."""
    for text in texts:
        m = re.search(r"(?<![\w.])(\d+(?:\.\d+)?)([bBtT])(?![a-zA-Z])", text or "")
        if m:
            return float(m.group(1)) * (1000 if m.group(2) in "tT" else 1)
    return None


def _list(value):
    return value if isinstance(value, list) else []


def _dict(value):
    return value if isinstance(value, dict) else {}


def quant_of(path):
    """Quantization label of a GGUF file path (file name first, then folder names), or None."""
    parts = [p for p in path.split("/") if p]
    for part in reversed(parts):
        stem = re.sub(r"(?i)\.gguf$", "", part)
        stem = re.sub(r"-\d{5}-of-\d{5}$", "", stem)
        found = _QUANT.findall(stem)
        if found:
            return found[-1].upper().replace("UD-", "UD-")
    return None


_QUANT = re.compile(r"(?<![A-Za-z0-9])((?:UD-)?(?:IQ\d(?:_[A-Z0-9]+)*|Q\d(?:_[A-Z0-9]+)*|MXFP4(?:_MOE)?|NVFP4|BF16|F16|F32))(?![A-Za-z0-9])", re.I)
_SHARD = re.compile(r"-\d{5}-of-\d{5}(?=\.gguf$)", re.I)


def gguf_files(tree):
    """{quant: bytes} from a Hugging Face file listing. Shards are summed. Projector files are reported apart."""
    groups, projector = {}, []
    for item in _list(tree):
        item = _dict(item)
        path, size = item.get("path"), item.get("size")
        if item.get("type") == "directory" or not isinstance(path, str) or not isinstance(size, int):
            continue
        if not path.lower().endswith(".gguf"):
            continue
        if "mmproj" in path.lower():
            projector.append(size)
            continue
        quant = quant_of(path)
        if quant is None:
            continue
        key = _SHARD.sub("", path)
        groups.setdefault((quant, key), 0)
        groups[(quant, key)] += size
    files = {}
    for (quant, _), size in sorted(groups.items()):
        files.setdefault(quant, size)  # the first listed file group for a label, never a sum across variants
    out = dict(files=files)
    if projector:
        out["projector_bytes"] = min(projector)
    return out


def plausible_files(files, billions):
    """Keep GGUF sizes whose bits per weight make sense for the model and quantization.

    Repositories also hold draft models, partial uploads and unrelated files under the same label. The four labels the
    screen uses must be within 0.6 to 1.5 times their nominal bits per weight; any other label within 1 to 33 bits.
    """
    kept, dropped = {}, []
    for quant, size in files.items():
        bits = size * 8 / (billions * 1e9)
        nominal = QUANTS.get(quant)
        low, high = (nominal * 0.6, nominal * 1.5) if nominal else (1.0, 33.0)
        if low <= bits <= high:
            kept[quant] = size
        else:
            dropped.append(f"{quant} dropped: {size} bytes is {bits:.2f} bits per weight for {billions}B parameters")
    return kept, dropped


def derivatives(listing):
    """Quantized derivative repos of one model, grouped by runtime format, from a Hugging Face listing."""
    kinds = {"gguf": [], "mlx": [], "onnx": [], "awq": [], "gptq": [], "fp8": []}
    for item in _list(listing):
        item = _dict(item)
        ident, tags = item.get("id"), set(_list(item.get("tags")))
        if not isinstance(ident, str):
            continue
        row = dict(repo=ident, downloads=item.get("downloads") if isinstance(item.get("downloads"), int) else None)
        if "gguf" in tags:
            kinds["gguf"].append(row)
        if "mlx" in tags or item.get("library_name") == "mlx":
            kinds["mlx"].append(row)
        if "onnx" in tags:
            kinds["onnx"].append(row)
        for fmt in ("awq", "gptq"):
            if fmt in tags:
                kinds[fmt].append(row)
        if "fp8" in tags or ident.lower().endswith("-fp8"):
            kinds["fp8"].append(row)
    return kinds


def vllm_architectures(text):
    """Architecture class names the vLLM documentation lists as supported."""
    if not isinstance(text, str):
        return None
    found = set(re.findall(r"\b[A-Za-z0-9]+(?:ForCausalLM|ForConditionalGeneration|LMHeadModel|ForSequenceClassification|Model)\b", text))
    return found or None


def card_facts(text):
    """Benchmark names cited by a model card, by family. Claims by the card, not verified here."""
    out = {}
    if isinstance(text, str):
        for family, names in CARD_BENCHMARKS.items():
            cited = [n for n in names if re.search(r"(?<![A-Za-z0-9])" + re.escape(n) + r"(?![A-Za-z0-9])", text)]
            if cited:
                out[family] = cited
    return out


def role_evidence(info, config, name, card_benchmarks):
    """Roles supported by structured metadata. Name hints count only when the card also cites benchmarks of that family."""
    tags = set(_list(info.get("tags")))
    pipeline = info.get("pipeline_tag")
    found, hints = {}, name_hints(name)
    if pipeline in PIPELINE_ROLES:
        found.setdefault(PIPELINE_ROLES[pipeline], []).append(f"pipeline_tag={pipeline}")
    for tag, role in TAG_ROLES.items():
        if tag in tags:
            found.setdefault(role, []).append(f"tag={tag}")
    if isinstance(config, dict) and isinstance(config.get("vision_config"), dict):
        found.setdefault("vision-language", []).append("config.vision_config")
    for role in hints:
        cited = card_benchmarks.get(role, [])
        if role not in found and len(cited) >= 2:
            found[role] = ["name hint plus card cites " + ", ".join(cited[:3])]
    unconfirmed = [h for h in hints if h not in found]
    return sorted(found), [dict(role=r, evidence=found[r]) for r in sorted(found)], unconfirmed


def license_facts(info, card, hf):
    tags = _list(info.get("tags"))
    ident = card.get("license") or next((t[8:] for t in tags if isinstance(t, str) and t.startswith("license:")), None)
    ident = ident if isinstance(ident, str) else None  # a card may list several licenses: that is not one identifier
    link = card.get("license_link")
    link = link if isinstance(link, str) and link.startswith("https://") else None
    names = [s.get("rfilename") for s in _list(info.get("siblings")) if isinstance(s, dict)]
    file = next((n for n in names if isinstance(n, str) and n.upper().split(".")[0] in ("LICENSE", "LICENCE", "USE_POLICY")), None)
    kind = None
    if ident:
        kind = "spdx-permissive" if ident in PERMISSIVE else "copyleft-or-restricted" if ident in COPYLEFT else "custom-or-unspecified"
    return ident, kind, link or (f"{HUGGINGFACE}/{hf}/blob/main/{file}" if file else f"{HUGGINGFACE}/{hf}")


def chat_template_tools(info):
    template = _dict(_dict(info.get("config")).get("tokenizer_config")).get("chat_template")
    if isinstance(template, list):  # some repos store named templates
        template = " ".join(str(_dict(t).get("template", "")) for t in template)
    if not isinstance(template, str):
        return None
    return bool(re.search(r"\btools\b", template))


def open_record(hosted, retrieved, fetch=None, fetch_text=None, vllm=None, depth=True):
    """Join a hosted record to Hugging Face. Failures leave fields None, never guessed."""
    fetch = fetch or _get
    hf = hosted["huggingface"]
    info, config = {}, {}
    try:
        info = fetch(f"{HUGGINGFACE}/api/models/{hf}")
    except (urllib.error.URLError, OSError, ValueError, ConfigError):
        pass
    try:
        config = fetch(f"{HUGGINGFACE}/{hf}/resolve/main/config.json", limit=1 << 20)
    except (urllib.error.URLError, OSError, ValueError, ConfigError):
        pass
    info = info if isinstance(info, dict) else {}
    card = _dict(info.get("cardData"))
    tags = _list(info.get("tags"))
    total = _dict(info.get("safetensors")).get("total")
    arch = parse_config(config) if isinstance(config, dict) and config else {}
    billions = round(total / 1e9, 3) if isinstance(total, (int, float)) and total > 0 else None
    named = name_size(hf.split("/")[-1])
    flags = []
    if billions and named and not 0.6 <= billions / named <= 1.6:
        flags.append(f"Safetensors total {billions}B differs from the {named:g}B in the model name. Check the card.")
    lic = card.get("license") or next((t[8:] for t in tags if isinstance(t, str) and t.startswith("license:")), None)
    record = dict(
        id=hosted["id"], huggingface=hf, parameters_billion=billions, disagreements=flags,
        license=lic if isinstance(lic, str) else None,
        gated=info.get("gated"), gguf="gguf" in tags or (info.get("gguf") is not None), architecture=arch,
        kv_bytes_per_token_fp16=kv_bytes_per_token(arch) if arch else None,
        roles=name_hints(hosted.get("name"), hf), quant_sizes_estimated=True,
        evidence="Hugging Face model API and config.json" if info or config else "Not retrieved",
        source=f"{HUGGINGFACE}/{hf}", retrieved=retrieved)
    if not depth or not info:
        return record
    # Everything below needs the model API record. Each part degrades to unknown on failure.
    text = None
    if fetch_text:
        try:
            text = fetch_text(f"{HUGGINGFACE}/{hf}/resolve/main/README.md", limit=1 << 19)
        except (urllib.error.URLError, OSError, ValueError, ConfigError):
            text = None
    bench = card_facts(text)
    roles_, evidence, unconfirmed = role_evidence(info, config, hosted.get("name") or hf, bench)
    ident, kind, link = license_facts(info, card, hf)
    kinds = {}
    try:
        quoted = urllib.parse.quote(hf, safe="/")
        kinds = derivatives(fetch(f"{HUGGINGFACE}/api/models?filter=base_model:quantized:{quoted}&sort=downloads&direction=-1&limit=100"))
    except (urllib.error.URLError, OSError, ValueError, ConfigError):
        kinds = None
    gguf_repos = []
    if kinds:
        for repo in sorted(kinds["gguf"], key=lambda r: -(r["downloads"] or 0))[:3]:
            try:
                tree = fetch(f"{HUGGINGFACE}/api/models/{repo['repo']}/tree/main?recursive=true", limit=2 << 20)
            except (urllib.error.URLError, OSError, ValueError, ConfigError):
                continue
            listing = gguf_files(tree)
            if billions:
                listing["files"], dropped = plausible_files(listing["files"], billions)
                flags.extend(f"GGUF listing {repo['repo']} {d}" for d in dropped)
            else:
                listing["validated"] = False  # no parameter count to check the file sizes against
            if listing["files"]:
                gguf_repos.append(dict(repo=repo["repo"], downloads=repo["downloads"], **listing))
    archs = _list(_dict(info.get("config")).get("architectures"))
    on_vllm = None
    if vllm is not None and archs and "safetensors" in tags:
        on_vllm = any(a in vllm for a in archs)
    present = lambda k: None if kinds is None else bool(kinds[k]) or (k == "onnx" and "onnx" in tags)
    record.update(
        pipeline_tag=info.get("pipeline_tag"), library=info.get("library_name"),
        downloads_30d=info.get("downloads") if isinstance(info.get("downloads"), int) else None,
        likes=info.get("likes") if isinstance(info.get("likes"), int) else None,
        roles=roles_, role_evidence=evidence, role_hints_unconfirmed=unconfirmed, card_benchmarks=bench,
        license_kind=kind, license_link=link, license_name=card.get("license_name"),
        tool_use=dict(openrouter=hosted.get("tools"), chat_template=chat_template_tools(info)),
        structured_outputs=hosted.get("structured_outputs"),
        weight_dtypes={k: v for k, v in _dict(_dict(info.get("safetensors")).get("parameters")).items()
                       if k in DTYPE_BYTES and isinstance(v, int)},
        runtimes=dict(
            llama_cpp=dict(available=bool(gguf_repos) if kinds is not None else None,
                           evidence="GGUF repos listing this model as base" if gguf_repos else None),
            mlx=dict(available=present("mlx"), repos=[r["repo"] for r in (kinds or {}).get("mlx", [])[:2]]),
            vllm=dict(compatible=on_vllm, architectures=archs[:2] or None,
                      evidence="Safetensors weights and an architecture class named in the vLLM supported-models page"
                      if on_vllm else None),
            onnx=dict(available=present("onnx"), repos=[r["repo"] for r in (kinds or {}).get("onnx", [])[:2]])),
        quantized_repos={k: len(v) for k, v in (kinds or {}).items() if v},
        gguf_repos=gguf_repos, gguf=bool(gguf_repos) or record["gguf"])
    return record


def encoder_record(info, config, pooling, retrieved, kind):
    """A small encoder, embedding or classifier model from the Hugging Face API. Unknown stays None."""
    info, config = _dict(info), _dict(config)
    card = _dict(info.get("cardData"))
    ident, lkind, link = license_facts(info, card, info.get("id", ""))
    st = _dict(info.get("safetensors"))
    dtypes = {k: v for k, v in _dict(st.get("parameters")).items() if k in DTYPE_BYTES and isinstance(v, int)}
    weights = sum(n * DTYPE_BYTES[k] for k, n in dtypes.items()) or None
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    dim, source = _dict(pooling).get("word_embedding_dimension"), "1_Pooling/config.json"
    if not isinstance(dim, int):
        dim, source = text.get("hidden_size"), "config.hidden_size"
    tags = set(_list(info.get("tags")))
    languages = card.get("language")
    languages = [languages] if isinstance(languages, str) else [x for x in _list(languages) if isinstance(x, str)]
    total = st.get("total")
    return dict(
        id=info.get("id"), kind=kind, pipeline_tag=info.get("pipeline_tag"), library=info.get("library_name"),
        parameters_billion=round(total / 1e9, 4) if isinstance(total, (int, float)) and total > 0 else None,
        weight_dtypes=dtypes, weights_bytes=weights, embedding_dim=dim if isinstance(dim, int) and dim > 0 else None,
        embedding_dim_source=source if isinstance(dim, int) and dim > 0 else None,
        max_position=text.get("max_position_embeddings"), model_type=config.get("model_type"),
        license=ident, license_kind=lkind, license_link=link, gated=info.get("gated"),
        downloads_30d=info.get("downloads") if isinstance(info.get("downloads"), int) else None,
        likes=info.get("likes") if isinstance(info.get("likes"), int) else None,
        languages=languages[:8], formats=sorted(t for t in ("safetensors", "onnx", "gguf", "openvino", "coreml", "tflite") if t in tags),
        source=f"{HUGGINGFACE}/{info.get('id')}", retrieved=retrieved)


def select_encoders(fetch, retrieved, per_pipeline=20, min_downloads=20000, max_params_billion=8.0):
    """Documented rule: for each encoder pipeline, the most downloaded English-compatible models with a permissive
    license and at most max_params_billion parameters, as ranked by Hugging Face over the last 30 days."""
    chosen, rejected = {}, {}
    for pipeline in ENCODER_PIPELINES:
        url = (f"{HUGGINGFACE}/api/models?pipeline_tag={pipeline}&sort=downloads&direction=-1&limit=100"
               "&expand[]=downloads&expand[]=likes&expand[]=tags&expand[]=pipeline_tag&expand[]=safetensors&expand[]=cardData&expand[]=library_name&expand[]=gated")
        try:
            rows = _list(fetch(url, limit=4 << 20))
        except (urllib.error.URLError, OSError, ValueError, ConfigError):
            continue
        kept = 0
        for row in rows:
            row, ident = _dict(row), _dict(row).get("id")
            if not isinstance(ident, str) or ident in chosen or kept >= per_pipeline:
                continue
            tags = set(_list(row.get("tags")))
            card = _dict(row.get("cardData"))
            licence = card.get("license") or next((t[8:] for t in tags if isinstance(t, str) and t.startswith("license:")), None)
            licence = licence if isinstance(licence, str) else None
            langs = card.get("language")
            langs = [langs] if isinstance(langs, str) else [x for x in _list(langs) if isinstance(x, str)]
            # Hugging Face also records declared languages as plain two-letter tags ("en", "bn").
            langs = sorted(set(langs) | {t for t in tags if re.fullmatch(r"[a-z]{2}", t) and t != "tf"})
            total = _dict(row.get("safetensors")).get("total")
            why = None
            if licence not in PERMISSIVE:
                why = "license not on the permissive list"
            elif (row.get("downloads") or 0) < min_downloads:
                why = "below the download floor"
            elif "multilingual" in tags or re.search(r"multilingual|xlm|mbert", ident, re.I) or "en" not in langs:
                why = "English not declared"
            elif isinstance(total, (int, float)) and total > max_params_billion * 1e9:
                why = "over the parameter limit"
            elif row.get("gated"):
                why = "gated repository"
            if why:
                rejected[why] = rejected.get(why, 0) + 1
                continue
            chosen[ident] = (pipeline, row)
            kept += 1
    return chosen, rejected


def build(payload, retrieved, fetch=None, workers=6, limit=None, deep=True, encoders=True):
    """Create a snapshot from an OpenRouter payload. `fetch` is injectable for offline tests."""
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        raise ConfigError("Unexpected model list")
    fetch = fetch or _get
    fetch_text = _get_text if fetch is _REAL_GET else (lambda url, limit=0, timeout=0: fetch(url, limit=limit, timeout=timeout))
    hosted, seen = [], set()
    for entry in data:
        if isinstance(entry, dict) and isinstance(entry.get("id"), str) and entry["id"] not in seen:
            seen.add(entry["id"])
            hosted.append(hosted_record(entry, retrieved))
    base = {}
    for record in hosted:  # variants such as :free, :batch, :tee repeat the same weights
        if record["huggingface"] and ":" not in record["id"]:
            base.setdefault(record["huggingface"], record)
    targets = sorted(base.values(), key=lambda r: r["released"] or "", reverse=True)[:limit]
    vllm = None
    if deep:
        try:
            vllm = vllm_architectures(fetch_text(VLLM_MODELS, limit=4 << 20))
        except (urllib.error.URLError, OSError, ValueError, ConfigError):
            vllm = None
    with ThreadPoolExecutor(workers) as pool:
        weights = list(pool.map(lambda r: open_record(r, retrieved, fetch, fetch_text if deep else None, vllm, deep), targets))
    snapshot = dict(schema=SCHEMA, retrieved=retrieved, sources=[OPENROUTER, HUGGINGFACE] + ([VLLM_MODELS] if vllm else []),
                    notes=["Prices are USD per million tokens from the listed provider endpoint and can differ by route.",
                           "Variant ids (:free, :batch, :tee, :thinking) keep their own prices. Free is only a listed price of 0.",
                           "Quantized sizes are estimates from parameters and nominal bits per weight, except where a GGUF repository "
                           "lists a real file size (gguf_repos)."],
                    hosted=sorted(hosted, key=lambda r: r["id"]), open_weights=sorted(weights, key=lambda r: r["id"]))
    if deep and encoders:
        chosen, rejected = select_encoders(fetch, retrieved)

        def one(item):
            ident, (pipeline, row) = item
            kind = ENCODER_KIND[pipeline]
            info = {}
            try:
                info = fetch(f"{HUGGINGFACE}/api/models/{ident}")
            except (urllib.error.URLError, OSError, ValueError, ConfigError):
                info = dict(row)
            config = pooling = {}
            try:
                config = fetch(f"{HUGGINGFACE}/{ident}/resolve/main/config.json", limit=1 << 20)
            except (urllib.error.URLError, OSError, ValueError, ConfigError):
                pass
            if kind == "embedding":
                try:
                    pooling = fetch(f"{HUGGINGFACE}/{ident}/resolve/main/1_Pooling/config.json", limit=1 << 16)
                except (urllib.error.URLError, OSError, ValueError, ConfigError):
                    pass
            return encoder_record(info if isinstance(info, dict) and info.get("id") else dict(row), config, pooling, retrieved, kind)

        with ThreadPoolExecutor(workers) as pool:
            snapshot["encoders"] = sorted(pool.map(one, chosen.items()), key=lambda r: (r["kind"], -(r["downloads_30d"] or 0), r["id"]))
        snapshot["encoder_selection"] = dict(
            rule="Per pipeline tag, the top 100 by 30-day downloads as ranked by Hugging Face; keep a permissive SPDX license "
                 f"({', '.join(sorted(PERMISSIVE))}), at least 20000 downloads, at most 8B parameters, not gated, English-targeted "
                 "(English must be declared in the card or as a language tag; no multilingual tag or name); first 20 per pipeline.",
            pipelines=list(ENCODER_PIPELINES), rejected=rejected)
    return snapshot


ENCODER_KIND = {"feature-extraction": "embedding", "sentence-similarity": "embedding", "text-ranking": "reranker",
                "text-classification": "classifier", "zero-shot-classification": "classifier",
                "token-classification": "token-classifier", "fill-mask": "encoder"}


def validate(snapshot):
    if not isinstance(snapshot, dict) or snapshot.get("schema") != SCHEMA:
        raise ConfigError("Unsupported catalog snapshot")
    for key in ("hosted", "open_weights", "retrieved"):
        if key not in snapshot:
            raise ConfigError("Incomplete catalog snapshot")
    ids = [r["id"] for r in snapshot["hosted"]]
    if len(ids) != len(set(ids)):
        raise ConfigError("Duplicate model ids in snapshot")
    return snapshot


def load(path=None):
    path = Path(path) if path else BUNDLED
    try:
        with path.open(encoding="utf-8") as f:
            snapshot = validate(json.load(f))
        details = (snapshot.get("details") or {}).get("gguf")
        if isinstance(details, str) and "/" not in details and "\\" not in details and (path.parent / details).is_file():
            with (path.parent / details).open(encoding="utf-8") as f:
                repos = json.load(f).get("repos", {})
            for rec in snapshot["open_weights"]:
                if rec["id"] in repos:
                    rec["gguf_repos"] = repos[rec["id"]]
        return snapshot
    except (OSError, ValueError) as exc:
        raise ConfigError("Could not read the model catalog snapshot") from exc


def diff(old, new):
    """Reportable disagreements between snapshots: price changes, additions, removals."""
    a, b = {r["id"]: r for r in old["hosted"]}, {r["id"]: r for r in new["hosted"]}
    changed = sorted(k for k in a.keys() & b.keys() if a[k]["price"] != b[k]["price"])
    return dict(added=sorted(b.keys() - a.keys()), removed=sorted(a.keys() - b.keys()), price_changed=changed)


def weights_gib(parameters_billion, quant):
    return parameters_billion * 1e9 * QUANTS[quant] / 8 / GIB


def real_weights_gib(record, quant):
    """(GiB, source text) of a real GGUF file of this quantization from the most downloaded repository that has it, else None."""
    for repo in sorted(record.get("gguf_repos") or [], key=lambda r: -(r.get("downloads") or 0)):
        if repo.get("validated") is False:
            continue
        size = (repo.get("files") or {}).get(quant)
        if isinstance(size, int) and size > 0:
            return size / GIB, f"GGUF file in {repo['repo']}"
    return None


def kv_gib(record, context, streams=1, kv_type="f16"):
    """KV cache at the chosen cache type. None when the architecture is not fully known or uses a compressed latent cache."""
    per_token = record.get("kv_bytes_per_token_fp16")
    return None if per_token is None else per_token * (KV_BYTES[kv_type] / 2) * context * streams / GIB


