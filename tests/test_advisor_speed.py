"""How fast an owned model would run, from public results for one reference model. Invented devices and figures, except
where a test names the bundled table on purpose."""
import json
from pathlib import Path

from onism import advisor_confidence as C, advisor_speed as S
from onism.logs import Call
from tests.test_advisor_decide import GPU, build_session, decide

BOARD = dict(reference=dict(size_gib=4.0, parameters_billion=8.0), sources=dict(CUDA="cuda", Vulkan="vulkan", Metal="metal"),
             devices=[dict(device="RTX 1234", backend="CUDA", pp512=8000., tg128=100.),
                      dict(device="Nvidia RTX 1234", backend="Vulkan", pp512=6000., tg128=90.),
                      dict(device="AMD Radeon RX 999 XT", backend="Vulkan", pp512=3000., tg128=80.),
                      dict(device="H900 80 GB", backend="CUDA", pp512=9000., tg128=200.),
                      dict(device="Apple M9 Max", backend="Metal", gpu_cores=30, pp512=500., tg128=40.),
                      dict(device="Apple M9 Max", backend="Metal", gpu_cores=40, pp512=700., tg128=50.)])


def call(i, at, inp=2_000, out=100, cached=0):
    return Call(call_id=str(i), model="m", system="", prompt="p", messages=(("user", "p"),), output="ok", input_tokens=inp,
                output_tokens=out, timestamp=None if at is None else 1.8e9 + at, workflow="agent-tool", accepted=None,
                cached_tokens=cached)


def test_device_names_match_across_vendors_words_memory_sizes_and_board_forms():
    assert S._key("NVIDIA GeForce RTX 1234") == S._key("RTX 1234") == "rtx 1234"
    assert S._key("NVIDIA H900-SXM5-80GB") == S._key("H900 80 GB") == "h900"
    assert S._key("Intel(R) Arc(TM) B9 Graphics") == "arc b9"
    assert S._key("RTX 1234 Mobile") == S._key("RTX 1234 Laptop GPU") == "rtx 1234 laptop"
    assert S.lookup("NVIDIA GeForce RTX 1234", data=BOARD)["backend"] == "CUDA"
    assert S.lookup("RTX 1234", "Vulkan", data=BOARD)["tg128"] == 90.             # a stated runtime picks its own board
    assert S.lookup("Radeon RX 999 XT", data=BOARD)["backend"] == "Vulkan"
    assert S.lookup("RTX 1234 Laptop GPU", data=BOARD) is None                      # a laptop part is not the desktop card
    assert S.lookup("H900 PCIe", data=BOARD) is None                                # nor a PCIe board the SXM one


def test_an_apple_chip_takes_the_listed_core_count_at_or_below_its_own():
    assert S.lookup("Apple M9 Max", cores=40, data=BOARD)["tg128"] == 50. and S.lookup("Apple M9 Max", cores=40, data=BOARD)["cores_known"]
    assert S.lookup("Apple M9 Max", cores=36, data=BOARD)["gpu_cores"] == 30
    unknown = S.lookup("Apple M9 Max", data=BOARD)
    assert unknown["gpu_cores"] == 30 and not unknown["cores_known"]


def test_writing_speed_scales_with_bytes_read_and_the_overhead_end_is_faster_for_larger_models():
    ref = dict(pp512=8000., tg128=100.)
    base = S.load()["reference"]
    (slow, fast), _ = S.model_speed(ref, 2 * base["size_gib"], 2 * base["parameters_billion"]).values()
    assert slow == 50.0 and 50 < fast < 100
    same = S.model_speed(ref, base["size_gib"], base["parameters_billion"])
    assert same["decode"] == (100.0, 100.0)
    longer = S.model_speed(ref, base["size_gib"], base["parameters_billion"], context=10_000, kv_gib_per_token=1e-4)
    assert longer["decode"][0] < 100                                               # the cache is read for every token too


def test_prompt_reading_scales_with_operations_and_attention_slows_the_slow_end_only():
    ref = dict(pp512=8000., tg128=100.)
    base = S.load()["reference"]
    flat = S.model_speed(ref, 1., 2 * base["parameters_billion"])["prefill"]
    assert flat == (round(4000 * S.PREFILL_RANGE[0]), round(4000 * S.PREFILL_RANGE[1]))
    deep = S.model_speed(ref, 1., 2 * base["parameters_billion"], context=50_000, attention_layers=40)["prefill"]
    assert deep[0] < flat[0] and deep[1] == flat[1]


def test_a_mixture_of_experts_gets_only_the_slow_end():
    est = S.model_speed(dict(pp512=8000., tg128=100.), 20., 30., moe=True)
    assert est["decode"][1] is None and est["prefill"][1] is None
    assert S._rate(est["decode"]).startswith("at least")


def test_a_request_reads_its_new_tokens_and_writes_its_output():
    speed = dict(decode=(10., 20.), prefill=(100., 200.))
    assert S.request_seconds(speed, 1_000, 50) == (15.0, 7.5)


def test_pace_is_the_median_gap_inside_a_session_with_breaks_left_out():
    one = [call(i, 20 * i) for i in range(12)] + [call(99, 20 * 11 + 4_000)]   # a long break is not the pace of work
    assert S.pace([one]) == 20.0
    assert S.pace([[call(i, 20 * i) for i in range(5)]]) is None                 # too few gaps to say
    assert S.pace([[call(i, None) for i in range(20)]]) is None


def test_the_estimate_reads_only_new_tokens_when_the_logs_show_a_cache():
    calls = [call(i, 30 * i, inp=40_000, cached=38_000, out=200) for i in range(12)]
    ref = dict(device="RTX 1234", backend="CUDA", pp512=8000., tg128=100.)
    est = S.estimate(ref, 4.0, 8.0, calls, [calls])
    assert est["new_tokens"] == 2_000 and est["context"] == 40_000 and est["cached"] and est["pace"] == 30.0
    assert S.against_pace(est) == "keeps up"
    text = " ".join(S.words(est))
    assert "2,000 new prompt tokens" in text and "inside the 30 seconds between your requests" in text
    uncached = S.estimate(ref, 4.0, 8.0, [call(i, 5 * i, inp=40_000, out=2_000) for i in range(12)], [[call(i, 5 * i) for i in range(12)]])
    assert S.against_pace(uncached) == "slower" and "counting the whole prompt" in " ".join(S.words(uncached))


def test_no_estimate_off_the_gpu_or_for_an_unnamed_or_unlisted_card():
    assert S.device(GPU, "partial_offload") == (None, "it would not run wholly on a GPU here")
    assert "not known" in S.device(GPU, "gpu")[1]                                 # the fixture names no card
    hw = dict(GPU, gpus=[dict(model="Some Card 7", vram_gib=24)])
    assert "Some Card 7 is not on the public llama.cpp boards" in S.device(hw, "gpu")[1]


def test_split_across_cards_the_slowest_card_sets_the_pace():
    hw = dict(GPU, gpus=[dict(model="RTX 4090", vram_gib=24), dict(model="RTX 3060", vram_gib=12)])
    ref, why = S.device(hw, "multi_gpu")
    assert why is None and ref["device"] == "RTX 3060"


def test_an_owned_answer_carries_the_speed_on_the_named_card_and_says_when_you_would_wait():
    fast = dict(GPU, gpus=[dict(model="NVIDIA GeForce RTX 4090", vram_gib=24)])
    w = decide(build_session(), hw=fast, p=dict(local_monthly=10.))[0]
    assert w["verdict"].startswith("own") and w["speed"]["device"] == "RTX 4090" and w["speed"]["where"] == "on this computer"
    assert any(r.startswith("Speed on this computer, from public llama.cpp results for RTX 4090") for r in w["reasons"])
    assert S.against_pace(w["speed"]) == "keeps up"
    # 50,000 uncached tokens per request, ten seconds apart in the fixture: on a slower card even the fast end cannot keep up.
    slow = dict(GPU, vram_gib=16, free_vram_gib=16, gpus=[dict(model="Tesla T4", vram_gib=16)])
    w = decide(build_session(), hw=slow, p=dict(local_monthly=10.))[0]
    assert w["verdict"].startswith("own") and S.against_pace(w["speed"]) == "slower"
    assert w["confidence"]["level"] == "close call" and "Tesla T4" in w["confidence"]["because"]


def test_the_speed_check_only_lowers_how_sure_an_answer_is():
    est = dict(device="RTX 1234", seconds=(30., 20.), pace=10.)
    assert C._speed(est)[0] == "close call" and "20 seconds or more" in C._speed(est)[1]
    assert C._speed(dict(est, pace=25.)) is None and C._speed(dict(est, pace=None)) is None


def test_the_bundled_board_brackets_the_measured_speeds_it_was_checked_on():
    """bench/speed_check: no measured writing speed below the slow end, and prompt reading inside its band but for one
    run that was most likely not wholly on the GPU."""
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "bench" / "speed_check" / "run.py"
    spec = importlib.util.spec_from_file_location("speed_check", path)
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    rows = run.check(json.loads(path.with_name("cases.json").read_text(encoding="utf-8"))["cases"])
    writing = [r for r in rows if r["test"] == "tg128"]
    assert writing and not [r for r in writing if r["where"] == "below"]
    assert max(r["over_fast"] or 0 for r in writing) < 1.3
    reading = [r for r in rows if r["test"] == "pp512" and r["where"] != "inside"]
    assert len(reading) <= 1
