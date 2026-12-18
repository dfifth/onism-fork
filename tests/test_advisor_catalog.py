"""Catalog snapshot: provenance, unknowns stay unknown, architecture-aware memory, no network in tests."""
import json
import urllib.error

import pytest

from onism import advisor_catalog as cat
from onism.errors import ConfigError

PAYLOAD = {"data": [
    {"id": "acme/dense-8b", "name": "Acme Dense 8B", "created": 1790000000, "context_length": 32768,
     "hugging_face_id": "acme/Dense-8B", "is_open_weight": True,
     "pricing": {"prompt": "0.0000002", "completion": "0.0000006"}, "supported_parameters": ["tools"],
     "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]}},
    {"id": "acme/dense-8b:free", "name": "Acme Dense 8B (free)", "created": 1790000000, "context_length": 32768,
     "hugging_face_id": "acme/Dense-8B", "is_open_weight": True, "pricing": {"prompt": "0", "completion": "0"}},
    {"id": "big/closed", "name": "Closed", "created": 1795000000, "context_length": 1000000,
     "pricing": {"prompt": None, "completion": "oops"}, "supported_parameters": []},
    {"id": "acme/hybrid-30b", "name": "Hybrid 30B A3B", "created": 1795000000, "hugging_face_id": "acme/Hybrid-30B",
     "is_open_weight": True, "pricing": {"prompt": "0.0000001", "completion": "0.0000002"}},
    {"id": "acme/mystery", "name": "Mystery", "created": 1795000000, "hugging_face_id": "acme/Mystery", "is_open_weight": True},
]}
HF = {
    "acme/Dense-8B": (dict(safetensors=dict(total=8e9), cardData=dict(license="apache-2.0"), tags=[]),
                      dict(model_type="llama", num_hidden_layers=32, num_attention_heads=32, num_key_value_heads=8, hidden_size=4096)),
    "acme/Hybrid-30B": (dict(safetensors=dict(total=30e9), tags=["license:mit"]),
                        dict(model_type="hybrid", num_hidden_layers=40, num_attention_heads=16, num_key_value_heads=2, head_dim=128,
                             layer_types=["linear_attention"] * 30 + ["full_attention"] * 10)),
}


def fake(url, limit=0, timeout=0):
    for ident, (info, config) in HF.items():
        if url == f"{cat.HUGGINGFACE}/api/models/{ident}":
            return info
        if url == f"{cat.HUGGINGFACE}/{ident}/resolve/main/config.json":
            return config
    raise urllib.error.URLError("offline")


@pytest.fixture
def snap():
    return cat.build(PAYLOAD, "2026-12-14", fetch=fake)


def test_unknown_prices_are_none_never_zero(snap):
    closed = next(r for r in snap["hosted"] if r["id"] == "big/closed")
    assert closed["price"]["input"] is None and closed["price"]["output"] is None
    free = next(r for r in snap["hosted"] if r["id"].endswith(":free"))
    assert free["price"]["input"] == 0.0  # a listed price of zero, not a missing one
    dense = next(r for r in snap["hosted"] if r["id"] == "acme/dense-8b")
    assert dense["price"]["input"] == pytest.approx(0.2) and dense["tools"] and dense["released"]


def test_variants_do_not_duplicate_weights_and_failures_stay_unknown(snap):
    ids = [r["id"] for r in snap["open_weights"]]
    assert sorted(ids) == ["acme/dense-8b", "acme/hybrid-30b", "acme/mystery"]
    mystery = next(r for r in snap["open_weights"] if r["id"] == "acme/mystery")
    assert mystery["parameters_billion"] is None and mystery["license"] is None
    assert mystery["kv_bytes_per_token_fp16"] is None and mystery["evidence"] == "Not retrieved"


def test_kv_cache_uses_real_architecture(snap):
    dense = next(r for r in snap["open_weights"] if r["id"] == "acme/dense-8b")
    assert dense["kv_bytes_per_token_fp16"] == 2 * 32 * 8 * 128 * 2
    hybrid = next(r for r in snap["open_weights"] if r["id"] == "acme/hybrid-30b")
    # Only the 10 full-attention layers keep a cache, so it is a quarter of a same-shape dense model.
    assert hybrid["kv_bytes_per_token_fp16"] == 2 * 10 * 2 * 128 * 2
    assert cat.parse_config(dict(num_hidden_layers=4, kv_lora_rank=512, qk_rope_head_dim=64,
                                 layer_types=["x"] * 4))["kv_latent_rank"] == 512
    assert cat.kv_bytes_per_token(dict(attention_layers=4, kv_latent_rank=512, rope_head_dim=64)) == 4 * 576 * 2
    assert cat.kv_bytes_per_token(dict(attention_layers=4, kv_latent_rank=512)) is None  # incomplete: unknown


def test_name_size_disagreement_is_recorded():
    payload = {"data": [dict(PAYLOAD["data"][0], hugging_face_id="acme/Odd-70B", id="acme/odd")]}
    info = (dict(safetensors=dict(total=8e9)), dict(num_hidden_layers=2, num_attention_heads=2, hidden_size=8))
    out = cat.build(payload, "2026-12-14", fetch=lambda u, limit=0, timeout=0: info[0] if "/api/" in u else info[1])
    assert out["open_weights"][0]["disagreements"]


def test_diff_and_validation_and_host_allowlist(snap):
    newer = json.loads(json.dumps(snap))
    newer["hosted"][0]["price"]["input"] = 9.99
    newer["hosted"].append(dict(newer["hosted"][0], id="new/model"))
    delta = cat.diff(snap, newer)
    assert delta["added"] == ["new/model"] and len(delta["price_changed"]) == 1
    with pytest.raises(ConfigError):
        cat.validate(dict(snap, schema=99))
    with pytest.raises(ConfigError):
        cat._get("https://example.com/private")


def test_bundled_snapshot_is_valid_and_dated():
    s = cat.load()
    assert cat.BUNDLED.name == f"catalog-{s['retrieved']}.json"            # the file is named for the day it was retrieved
    assert len(s["hosted"]) > 100 and len(s["open_weights"]) > 50
    assert all(r["source"] and r["retrieved"] for r in s["hosted"][:50])
    families = {r["id"].split("/")[0] for r in s["open_weights"]}
    assert {"qwen", "mistralai", "deepseek", "google"} <= families | {r["id"].split("/")[0] for r in s["hosted"]}


def test_refresh_catalog_uses_only_public_hosts(tmp_path, monkeypatch):
    from onism import advisor, cli
    seen = []
    monkeypatch.setattr(cat, "_get", lambda url, limit=0, timeout=0: seen.append(url) or (PAYLOAD if "openrouter" in url else
                        (HF["acme/Dense-8B"][0] if "/api/" in url else HF["acme/Dense-8B"][1])))
    out = tmp_path / "snap.json"
    assert cli.main(["refresh-catalog", "--out", str(out), "--compare"]) == 0
    assert all(u.startswith((cat.OPENROUTER, cat.HUGGINGFACE, cat.VLLM_MODELS)) for u in seen)
    assert cat.load(out)["open_weights"]
    assert cli.main(["refresh-catalog", "--out", str(out)]) != 0  # never overwrites


def test_catalog_prices_current_models_and_marks_unverified_tiers(tmp_path):
    from onism import advisor, advisor_hardware as hw, advisor_sources
    from tests.test_advisor import records
    rows = [dict(r, model="openai/gpt-6.2-sol") for r in records(12)] + [dict(r, model="qwen3.8-27b") for r in records(3)]
    path = tmp_path / "c.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    calls, stats = advisor_sources.read([path])
    r = advisor.build(calls, stats, dict(metered=True), {"manual": True}, hw.MODELS)
    assert r["stats"]["priced_requests"] == 15
    assert set(r["models"]) == {"openai/gpt-6.2-sol", "qwen/qwen3.8-27b"}
    assert any("public model list" in x for x in r["limitations"])
    # An unknown name is never given another model's price.
    odd = [dict(x, model="gpt-6.2-sol-typo") for x in records(3)]
    path.write_text("".join(json.dumps(x) + "\n" for x in odd))
    calls, stats = advisor_sources.read([path])
    assert advisor.build(calls, stats, dict(metered=True), {"manual": True}, hw.MODELS)["stats"]["priced_requests"] == 0


def test_name_resolution_still_works_after_the_optimizer_runs(tmp_path):
    """priced_id is called again after evaluate(); an index reused as an integer would crash it."""
    from onism import advisor, advisor_hardware as hw, advisor_sources
    from tests.test_advisor import records
    path = tmp_path / "c.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records(12, model="openai/gpt-6.2-sol")))
    calls, stats = advisor_sources.read([path])
    r = advisor.build(calls, stats, dict(metered=True), {"manual": True}, hw.MODELS)
    assert r["answer"] and r["stats"]["priced_requests"] == 12

# ------------------------------------------------------------------ evidence, quantizations, runtimes, encoders

def test_gguf_listing_sums_shards_and_reads_quantization_from_names_and_folders():
    tree = [dict(type="file", path="m-Q4_K_M.gguf", size=5_000), dict(type="file", path="m-Q8_0.gguf", size=9_000),
            dict(type="file", path="big/m-Q6_K-00001-of-00002.gguf", size=3_000), dict(type="file", path="big/m-Q6_K-00002-of-00002.gguf", size=3_500),
            dict(type="file", path="UD-IQ2_M/model-00001-of-00001.gguf", size=1_000), dict(type="file", path="m-BF16.gguf", size=16_000),
            dict(type="file", path="mmproj-F16.gguf", size=600), dict(type="file", path="README.md", size=10), dict(type="file", path="odd.gguf", size=5),
            dict(type="directory", path="big"), dict(type="file", path="x-Q4_0.gguf")]
    got = cat.gguf_files(tree)
    assert got["files"] == {"Q4_K_M": 5_000, "Q8_0": 9_000, "Q6_K": 6_500, "UD-IQ2_M": 1_000, "BF16": 16_000}
    assert got["projector_bytes"] == 600
    assert cat.gguf_files("nonsense") == dict(files={}) and cat.gguf_files([None, 3]) == dict(files={})


def test_derivative_repos_are_grouped_by_runtime_format():
    rows = [dict(id="a/x-GGUF", tags=["gguf"], downloads=50), dict(id="mlx-community/x-4bit", tags=["mlx", "safetensors"], library_name="mlx"),
            dict(id="b/x-onnx", tags=["onnx"]), dict(id="c/x-AWQ", tags=["awq"]), dict(id="d/x-FP8", tags=[]), dict(id=5), "junk"]
    kinds = cat.derivatives(rows)
    assert [r["repo"] for r in kinds["gguf"]] == ["a/x-GGUF"] and kinds["mlx"][0]["repo"] == "mlx-community/x-4bit"
    assert kinds["onnx"] and kinds["awq"] and kinds["fp8"] and not kinds["gptq"]
    assert cat.derivatives(None) == {k: [] for k in kinds}


def test_roles_come_from_structured_evidence_not_names():
    info = dict(pipeline_tag="image-text-to-text", tags=["math", "text-generation"])
    roles, evidence, unconfirmed = cat.role_evidence(info, {}, "Coder Math Model", {})
    assert roles == ["math-reasoning", "vision-language"] and unconfirmed == ["coding"]
    assert {e["role"]: e["evidence"] for e in evidence}["vision-language"] == ["pipeline_tag=image-text-to-text"]
    # A name hint alone never confers a role. It does when the card also cites two benchmarks of that family.
    plain = dict(pipeline_tag="text-generation", tags=[])
    assert cat.role_evidence(plain, {}, "Acme Coder", {})[0] == []
    roles, evidence, unconfirmed = cat.role_evidence(plain, {}, "Acme Coder", cat.card_facts("We report HumanEval and MBPP scores."))
    assert roles == ["coding"] and "HumanEval" in evidence[0]["evidence"][0] and unconfirmed == []
    assert cat.role_evidence(plain, dict(vision_config={}), "Plain", {})[0] == ["vision-language"]
    assert cat.card_facts("MATH is hard; GSM8K and AIME too")["math-reasoning"] == ["GSM8K", "AIME", "MATH"]
    assert cat.card_facts(None) == {} and cat.card_facts("nothing here") == {}


def test_license_pointer_and_kind():
    info = dict(tags=["license:other"], siblings=[dict(rfilename="LICENSE"), dict(rfilename="a.bin")])
    ident, kind, link = cat.license_facts(info, dict(license="other", license_link="https://example.org/terms"), "o/m")
    assert (ident, kind, link) == ("other", "custom-or-unspecified", "https://example.org/terms")
    assert cat.license_facts(info, dict(license="apache-2.0"), "o/m") == ("apache-2.0", "spdx-permissive", f"{cat.HUGGINGFACE}/o/m/blob/main/LICENSE")
    assert cat.license_facts(dict(), dict(), "o/m") == (None, None, f"{cat.HUGGINGFACE}/o/m")
    assert cat.license_facts(dict(), dict(license="gpl-3.0"), "o/m")[1] == "copyleft-or-restricted"
    assert cat.license_facts(dict(), dict(license_link="http://plain"), "o/m")[2].startswith(cat.HUGGINGFACE)  # only https pointers


def test_chat_template_tool_evidence():
    tpl = lambda t: dict(config=dict(tokenizer_config=dict(chat_template=t)))
    assert cat.chat_template_tools(tpl("{% if tools %}x{% endif %}")) is True
    assert cat.chat_template_tools(tpl("{{ messages }}")) is False
    assert cat.chat_template_tools(tpl([dict(name="d", template="{{ tools }}")])) is True
    assert cat.chat_template_tools({}) is None


DEEP = {
    "acme/Dense-8B": dict(
        info=dict(safetensors=dict(total=8e9, parameters=dict(BF16=8_000_000_000)), cardData=dict(license="apache-2.0"),
                  tags=["safetensors", "license:apache-2.0"], pipeline_tag="text-generation", library_name="transformers",
                  downloads=1234, likes=12, config=dict(architectures=["LlamaForCausalLM"], tokenizer_config=dict(chat_template="{{ tools }}")),
                  siblings=[dict(rfilename="LICENSE")]),
        config=dict(model_type="llama", num_hidden_layers=32, num_attention_heads=32, num_key_value_heads=8, hidden_size=4096),
        derivs=[dict(id="x/Dense-8B-GGUF", tags=["gguf"], downloads=900), dict(id="y/Dense-8B-GGUF", tags=["gguf"], downloads=100),
                dict(id="mlx-community/Dense-8B-4bit", tags=["mlx"]), dict(id="z/Dense-8B-onnx", tags=["onnx"])],
        readme="Results: HumanEval 80, MBPP 70.")}
TREES = {"x/Dense-8B-GGUF": [dict(type="file", path="Dense-8B-Q4_K_M.gguf", size=4_300_000_000),
                              dict(type="file", path="Dense-8B-Q8_0.gguf", size=8_500_000_000)],
         "y/Dense-8B-GGUF": [dict(type="file", path="d-Q4_K_M.gguf", size=5_000_000_000)]}
VLLM = "| `LlamaForCausalLM` | Llama |"


def deep_fetch(url, limit=0, timeout=0):
    base = f"{cat.HUGGINGFACE}"
    for ident, d in DEEP.items():
        if url == f"{base}/api/models/{ident}":
            return d["info"]
        if url == f"{base}/{ident}/resolve/main/config.json":
            return d["config"]
        if url == f"{base}/{ident}/resolve/main/README.md":
            return d["readme"]
        if url.startswith(f"{base}/api/models?filter=base_model:quantized:{ident}"):
            return d["derivs"]
    for repo, tree in TREES.items():
        if url.startswith(f"{base}/api/models/{repo}/tree/main"):
            return tree
    if url == cat.VLLM_MODELS:
        return VLLM
    raise urllib.error.URLError("offline")


def test_open_record_collects_evidence_formats_and_real_quantized_sizes():
    host = cat.hosted_record(PAYLOAD["data"][0], "2026-12-14")
    rec = cat.open_record(host, "2026-12-14", deep_fetch, deep_fetch, cat.vllm_architectures(VLLM))
    assert rec["pipeline_tag"] == "text-generation" and rec["downloads_30d"] == 1234 and rec["license_kind"] == "spdx-permissive"
    assert rec["tool_use"] == dict(openrouter=True, chat_template=True)
    assert rec["roles"] == [] and rec["role_hints_unconfirmed"] == []
    assert rec["card_benchmarks"]["coding"] == ["HumanEval", "MBPP"]
    assert [r["repo"] for r in rec["gguf_repos"]] == ["x/Dense-8B-GGUF", "y/Dense-8B-GGUF"]
    assert rec["gguf_repos"][0]["files"]["Q4_K_M"] == 4_300_000_000
    assert rec["runtimes"]["llama_cpp"]["available"] and rec["runtimes"]["mlx"]["available"] and rec["runtimes"]["onnx"]["available"]
    assert rec["runtimes"]["vllm"]["compatible"] is True and rec["weight_dtypes"] == dict(BF16=8_000_000_000)
    assert cat.real_weights_gib(rec, "Q4_K_M") == (pytest.approx(4.3e9 / cat.GIB), "GGUF file in x/Dense-8B-GGUF")
    assert cat.real_weights_gib(rec, "Q5_K_M") is None
    # Without the model API nothing is guessed.
    bare = cat.open_record(host, "2026-12-14", lambda *a, **k: (_ for _ in ()).throw(urllib.error.URLError("x")), None, None)
    assert "gguf_repos" not in bare and bare["evidence"] == "Not retrieved"


ENC_ROWS = [
    dict(id="o/embed-small", downloads=900_000, likes=5, tags=["sentence-transformers", "license:apache-2.0"], cardData=dict(license="apache-2.0", language="en"),
         safetensors=dict(total=33e6, parameters=dict(F32=33_000_000)), library_name="sentence-transformers"),
    dict(id="o/multi", downloads=800_000, tags=["multilingual", "license:mit"], cardData=dict(license="mit"), safetensors=dict(total=1e8)),
    dict(id="o/french", downloads=700_000, tags=[], cardData=dict(license="mit", language=["fr"]), safetensors=dict(total=1e8)),
    dict(id="o/restricted", downloads=600_000, tags=[], cardData=dict(license="cc-by-nc-4.0"), safetensors=dict(total=1e8)),
    dict(id="o/huge", downloads=500_000, tags=["en"], cardData=dict(license="mit"), safetensors=dict(total=20e9)),
    dict(id="o/rare", downloads=100, tags=[], cardData=dict(license="mit"), safetensors=dict(total=1e8)),
    dict(id="o/gated", downloads=500_000, tags=["en"], cardData=dict(license="mit"), gated="auto", safetensors=dict(total=1e8)),
    dict(id="o/embed-small", downloads=900_000, tags=[], cardData=dict(license="mit")),
    dict(id="o/tagged-bn", downloads=450_000, tags=["bn", "license:mit"], cardData=dict(license="mit"), safetensors=dict(total=1e8)),
    dict(id="o/xlm-base", downloads=440_000, tags=["license:mit"], cardData=dict(license="mit"), safetensors=dict(total=1e8)),
    dict(id="o/second", downloads=400_000, tags=["en", "license:mit"], cardData=dict(license="mit"), safetensors=dict(total=2e8)),
]


def test_encoder_selection_rule_is_applied_and_counted():
    def fetch(url, limit=0, timeout=0):
        if "pipeline_tag=feature-extraction" in url:
            return ENC_ROWS
        raise urllib.error.URLError("offline")
    chosen, rejected = cat.select_encoders(fetch, "2026-12-14", per_pipeline=2)
    assert list(chosen) == ["o/embed-small", "o/second"]
    assert rejected == {"English not declared": 4, "license not on the permissive list": 1, "over the parameter limit": 1,
                        "below the download floor": 1, "gated repository": 1}
    assert cat.select_encoders(fetch, "2026-12-14", per_pipeline=1)[0].keys() == {"o/embed-small"}


def test_details_file_is_merged_by_load(tmp_path):
    base = cat.build(PAYLOAD, "2026-12-14", fetch=deep_fetch, deep=False)
    rec = base["open_weights"][0]
    side = dict(schema=1, repos={rec["id"]: [dict(repo="x/y", downloads=1, files={"Q4_K_M": 7})]})
    (tmp_path / "side.json").write_text(json.dumps(side))
    base["details"] = dict(gguf="side.json")
    (tmp_path / "snap.json").write_text(json.dumps(base))
    assert cat.load(tmp_path / "snap.json")["open_weights"][0]["gguf_repos"][0]["files"] == {"Q4_K_M": 7}
    base["details"] = dict(gguf="../side.json")  # never a path outside the snapshot folder
    (tmp_path / "snap.json").write_text(json.dumps(base))
    assert "gguf_repos" not in cat.load(tmp_path / "snap.json")["open_weights"][0]


def test_bundled_catalog_is_split_small_and_clean():
    import pathlib
    data = pathlib.Path(cat.BUNDLED).parent
    for path in data.glob("catalog-*.json"):
        assert path.stat().st_size < 1_000_000
    s = cat.load()
    assert len(s["encoders"]) >= 30 and {r["kind"] for r in s["encoders"]} >= {"embedding", "classifier"}
    assert sum(1 for r in s["open_weights"] if r.get("gguf_repos")) >= 50
    assert all(r["license"] for r in s["encoders"]) and all(r["source"] for r in s["encoders"])
    assert s["omitted_for_repository_policy"] == 0 and s["revision"] == 2 and s["encoder_selection"]["rule"]
    assert all("role_evidence" in r for r in s["open_weights"] if r.get("pipeline_tag"))


def test_implausible_gguf_sizes_are_dropped_and_recorded():
    kept, dropped = cat.plausible_files({"Q4_K_M": 4_800_000_000, "Q8_0": 900_000_000, "F32": 32_000_000_000, "IQ2_S": 100}, 8.0)
    assert kept == {"Q4_K_M": 4_800_000_000, "F32": 32_000_000_000} and len(dropped) == 2
    host = cat.hosted_record(PAYLOAD["data"][0], "2026-12-14")

    def fetch(url, limit=0, timeout=0):
        if "/tree/" in url:
            return [dict(type="file", path="a-Q4_K_M.gguf", size=1_000_000), dict(type="file", path="a-Q8_0.gguf", size=8_500_000_000)]
        return deep_fetch(url, limit, timeout)
    rec = cat.open_record(host, "2026-12-14", fetch, fetch, None)
    assert all(set(r["files"]) == {"Q8_0"} for r in rec["gguf_repos"]) and any("Q4_K_M dropped" in d for d in rec["disagreements"])
    # Sizes that cannot be checked are kept but never used for the memory screen.
    rec["gguf_repos"][0]["validated"] = False
    assert cat.real_weights_gib(dict(gguf_repos=[dict(repo="r", downloads=1, files={"Q8_0": 9}, validated=False)]), "Q8_0") is None
