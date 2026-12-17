"""Price imports fail closed. Memory estimates make no performance claim."""
import io
import json

import pytest

from onism import advisor_hardware as hw
from onism.errors import ConfigError


def test_screen_headroom_and_context():
    assert not hw.fit({}, 1024)["feasible"]
    small = dict(ram_gib=4, available_gib=3)
    assert hw.fit(small, 1024)["theoretical_fit"]
    assert not hw.fit(small, 1024)["feasible"]
    desktop = dict(ram_gib=16, available_gib=12, disk_gib=4)
    assert hw.fit(desktop, 8192)["required_gib"] == 4.46
    assert "CPU" in hw.fit(desktop, 8192)["reason"]
    assert "unified" in hw.fit(dict(desktop, unified=True), 8192)["reason"]
    assert not hw.fit(dict(desktop, disk_gib=2), 4096)["feasible"]
    assert not hw.fit(desktop, 32769)["feasible"]
    assert hw.fit(desktop, 32768)["feasible"]


def test_no_pooling():
    host = dict(ram_gib=4, vram_gib=4, gpus=[{}, {}])
    assert not hw.fit(host, 8192)["feasible"]
    assert "GPU" in hw.fit(dict(host, vram_gib=8), 8192)["reason"]
    assert not hw.fit(dict(host, vram_gib=8, free_vram_gib=2), 8192)["feasible"]


def test_linux_probes(monkeypatch):
    fs = {"/proc/meminfo": "MemTotal: 16777216 kB\nMemAvailable: 12582912 kB",
          "/sys/fs/cgroup/memory.max": str(8 * hw.GIB),
          "/sys/fs/cgroup/memory.current": str(3 * hw.GIB)}
    monkeypatch.setattr(hw, "_read", lambda path: fs.get(path, ""))
    monkeypatch.setattr(hw.platform, "system", lambda: "Linux")
    monkeypatch.setattr(hw, "_probe", lambda *args: "GPU A, 4096, 2048\nGPU B, 8192, 1024")
    monkeypatch.setattr(hw.Path, "glob", lambda *args: [])
    info = hw.detect()
    assert info["ram_gib"] == 8
    assert info["available_gib"] == 5
    assert info["vram_gib"] == 8
    assert info["free_vram_gib"] == 1


def rows():
    return [{"id": hw.MODELS[k]["provider"].lower() + "/" + k, "pricing": {
        "prompt": "0.000002", "input_cache_read": "0.0000005", "completion": "0.000008"}}
        for k in hw.MODELS if k not in hw.LOCALS]


def test_prices(monkeypatch, tmp_path):
    class Stub:
        def open(self, req, timeout):
            assert req.full_url == hw.PUBLIC and req.data is None
            return io.BytesIO(json.dumps(dict(data=rows())).encode())
    monkeypatch.setattr(hw.request, "build_opener", lambda *_: Stub())
    result = hw.refresh()
    assert hw.HOSTED in result["conflicts"]
    assert "gpt-4.1" not in result["conflicts"]
    path = tmp_path / "prices.json"
    path.write_text(json.dumps(result))
    assert hw.load_prices(path)[hw.HOSTED]["input"] == 2
    assert hw.MODELS[hw.HOSTED]["input"] == 0.15
    result["prices"][hw.HOSTED]["cached"] = True
    path.write_text(json.dumps(result))
    with pytest.raises(ConfigError):
        hw.load_prices(path)


@pytest.mark.parametrize("price", ["-1", "nan", "0", "inf", "1e90", True])
def test_malformed_price(price):
    data = rows()
    data[0]["pricing"]["prompt"] = price
    with pytest.raises(ConfigError):
        hw._parse(json.dumps(dict(data=data)))


def test_incomplete_or_duplicate_catalog():
    for data in (rows()[:-1], rows() + rows()):
        with pytest.raises(ConfigError):
            hw._parse(json.dumps(dict(data=data)))


def test_aliases():
    assert hw.canonical("ollama/qwen3:4b") == hw.LOCAL
    assert hw.canonical("openai/gpt-4.1-2025-04-14") == "gpt-4.1"
    assert hw.canonical("openai/gpt-4o-mini") == hw.HOSTED
    assert hw.canonical("other/gpt-4o-mini") == "other/gpt-4o-mini"
    assert hw.canonical("gpt-4o-unknown") == "gpt-4o-unknown"


def test_inventory(tmp_path, monkeypatch):
    monkeypatch.setattr(hw.Path, "home", lambda: tmp_path)
    assert hw._installed() == []
    path = tmp_path / ".ollama/models/manifests/registry.ollama.ai/library/qwen3/4b"
    path.parent.mkdir(parents=True)
    path.touch()
    assert hw._installed() == [hw.LOCAL]


def test_local_sizes_and_table_boundaries():
    sizes = [hw.fit({}, 8192, k)["required_gib"] for k in hw.LOCALS]
    assert sizes == [2.37, 3.18, 4.46, 6.97, 10.92, 19.45]
    laptop = dict(ram_gib=6, available_gib=4, disk_gib=2)
    assert hw.fit(laptop, 8192, "qwen3:1.7b")["feasible"]
    assert not hw.fit(laptop, 8192)["feasible"]
    assert not hw.fit(dict(ram_gib=64, disk_gib=15), 8192, "qwen3:30b")["feasible"]
    assert hw.fit(dict(ram_gib=64, disk_gib=25), 8192, "qwen3:30b")["feasible"]
    with pytest.raises(ConfigError):
        hw.fit({}, 8192, hw.HOSTED)
    for k in hw.LOCALS:
        assert hw.canonical("ollama/" + k) == k
        assert hw.MODELS[k]["url"].endswith("/" + k)
    payload = rows() + [{"id": "qwen/" + k} for k in hw.LOCALS]
    prices = hw._parse(json.dumps(dict(data=payload)))["prices"]
    assert not set(hw.LOCALS).intersection(prices)


def test_manifest_inventory_excludes_unrelated_and_symlinked_tags(tmp_path, monkeypatch):
    monkeypatch.setattr(hw.Path, "home", lambda: tmp_path)
    folder = tmp_path / ".ollama/models/manifests/registry.ollama.ai/library/qwen3"
    folder.mkdir(parents=True)
    (folder / "0.6b").touch()
    (folder / "8b").touch()
    (folder / "private").touch()
    (folder / "14b").symlink_to(folder / "private")
    assert hw._installed() == ["qwen3:0.6b", "qwen3:8b"]


def test_mac_unified_memory(monkeypatch):
    output = {"hw.memsize": str(16 * hw.GIB), "machdep.cpu.brand_string": "Apple M2 Max", "iogpu.wired_limit_mb": "0",
              "SPDisplaysDataType": "Graphics/Displays:\n  Apple M2 Max:\n    Total Number of Cores: 38\n    Metal Support: Metal 3",
              "/usr/bin/vm_stat": "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
              "Pages free: 65536.\nPages inactive: 131072.\nPages purgeable: 42000."}
    monkeypatch.setattr(hw.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hw.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(hw, "_probe", lambda *args: output[args[-1]])
    info = hw.detect()
    assert info["ram_gib"] == 16 and info["available_gib"] == 3
    assert info["unified"] and info["vram_gib"] is None
    assert info["gpus"][0]["model"] == "Apple M2 Max"
    assert info["gpu_cores"] == 38 and info["gpu_working_set_gib"] == pytest.approx(16 * 0.67)
    output["iogpu.wired_limit_mb"] = "12288"  # a configured wired limit replaces the default share
    assert hw.detect()["gpu_working_set_gib"] == 12
    output["/usr/bin/vm_stat"] = ""
    assert hw.detect()["available_gib"] is None


def test_windows_probes(monkeypatch, tmp_path):
    from types import SimpleNamespace

    class Kernel:
        @staticmethod
        def GlobalMemoryStatusEx(ptr):
            memory = hw.ctypes.cast(ptr, hw.ctypes.POINTER(hw.ctypes.c_ulonglong))
            assert memory[0] == 64
            memory[1], memory[2] = 32 * hw.GIB, 13 * hw.GIB
            return 1

        @staticmethod
        def GetSystemDirectoryW(buf, size):
            buf.value = str(tmp_path)
            return len(buf.value)

    def fake_probe(path, *args):
        assert path == str(tmp_path / "nvidia-smi.exe")
        return "NVIDIA GPU, 8192, 7168"

    monkeypatch.setattr(hw.platform, "system", lambda: "Windows")
    monkeypatch.setattr(hw.ctypes, "windll", SimpleNamespace(kernel32=Kernel()), raising=False)
    monkeypatch.setattr(hw, "_probe", fake_probe)
    info = hw.detect()
    assert info["ram_gib"] == 32 and info["available_gib"] == 13
    assert info["vram_gib"] == 8 and info["free_vram_gib"] == 7


# ------------------------------------------------------------------ devices, memory model, inventory (fixtures only)

ROCM = json.dumps({"card0": {"Card Series": "Radeon RX 7900 XTX", "Card Vendor": "Advanced Micro Devices, Inc.",
                             "VRAM Total Memory (B)": str(24 * hw.GIB), "VRAM Total Used Memory (B)": str(4 * hw.GIB)},
                   "card1": {"Card Series": "Radeon RX 7900 XTX", "VRAM Total Memory (B)": str(24 * hw.GIB),
                             "VRAM Total Used Memory (B)": str(hw.GIB)},
                   "system": {"Driver version": "6.x"}})


def test_rocm_xpu_clinfo_parsers_reject_garbage():
    cards = hw.parse_rocm_smi(ROCM)
    assert [c["model"] for c in cards] == ["AMD Radeon RX 7900 XTX"] * 2 and cards[0]["free_gib"] == 20
    assert hw.parse_rocm_smi("not json") == [] and hw.parse_rocm_smi("[1]") == []
    xpu = hw.parse_xpu_smi(json.dumps({"device_list": [{"device_name": "Intel(R) Arc(TM) A770 Graphics",
                                                        "memory_physical_size_byte": str(16 * hw.GIB)}]}))
    assert xpu[0]["vram_gib"] == 16 and xpu[0]["vendor"] == "Intel"
    assert hw.parse_xpu_smi("{}") == []
    text = ("[AMD/0] CL_DEVICE_NAME   gfx1100\n[AMD/0] CL_DEVICE_VENDOR   Advanced Micro Devices, Inc.\n"
            "[AMD/0] CL_DEVICE_TYPE   CL_DEVICE_TYPE_GPU\n[AMD/0] CL_DEVICE_GLOBAL_MEM_SIZE   %d\n"
            "[P/0] CL_DEVICE_NAME   some cpu\n[P/0] CL_DEVICE_TYPE   CL_DEVICE_TYPE_CPU\n[P/0] CL_DEVICE_GLOBAL_MEM_SIZE   99" % (8 * hw.GIB))
    found = hw.parse_clinfo(text)
    assert len(found) == 1 and found[0]["vram_gib"] == 8 and found[0]["backend"] == "opencl"


def test_sysfs_cards_and_integrated_detection(tmp_path):
    def card(name, vendor, total=None, used=None, product=None, lmem=None, gtt=None):
        dev = tmp_path / name / "device"
        dev.mkdir(parents=True)
        (dev / "vendor").write_text(vendor)
        for key, value in (("mem_info_vram_total", total), ("mem_info_vram_used", used), ("product_name", product),
                           ("mem_info_gtt_total", gtt)):
            if value is not None:
                (dev / key).write_text(str(value))
        if lmem:
            (tmp_path / name / "lmem_total_bytes").write_text(str(lmem))
    card("card0", "0x1002", 16 * hw.GIB, 2 * hw.GIB, "Radeon RX 7800 XT")
    card("card1", "0x1002", None, None, None, gtt=8 * hw.GIB)               # APU: shares system memory
    card("card2", "0x8086", lmem=16 * hw.GIB)                               # discrete Intel with local memory
    card("card3", "0x8086")                                                 # Intel integrated
    card("card4", "0x10de", 8 * hw.GIB)                                    # other vendors are ignored here
    cards = hw._drm_gpus(str(tmp_path))
    by = {c["card"]: c for c in cards}
    assert set(by) == {"card0", "card1", "card2", "card3"}
    assert by["card0"]["vram_gib"] == 16 and by["card0"]["free_gib"] == 14 and not by["card0"]["integrated"]
    assert by["card1"]["integrated"] and by["card1"]["vram_gib"] is None and by["card1"]["shared_gtt_gib"] == 8
    assert by["card2"]["vram_gib"] == 16 and not by["card2"]["integrated"]
    assert by["card3"]["integrated"]
    # A vendor tool that sees the same device fills gaps without adding a duplicate.
    merged = hw._merge_gpus([by["card0"]], hw.parse_rocm_smi(ROCM)[:1])
    assert len(merged) == 1 and merged[0]["free_gib"] == 14


def test_linux_amd_and_intel_through_detect(monkeypatch):
    fs = {"/proc/meminfo": "MemTotal: 33554432 kB\nMemAvailable: 25165824 kB"}
    monkeypatch.setattr(hw, "_read", lambda path: fs.get(path, ""))
    monkeypatch.setattr(hw.platform, "system", lambda: "Linux")
    calls = []

    def probe(path, *args):
        calls.append(path)
        return ROCM if path.endswith("rocm-smi") else ""
    monkeypatch.setattr(hw, "_probe", probe)
    monkeypatch.setattr(hw.Path, "glob", lambda *args: [])
    info = hw.detect()
    assert info["gpu_count"] == 2 and info["total_vram_gib"] == 48 and info["vram_gib"] == 24
    assert all(c.startswith("/") for c in calls)  # fixed system paths only, never a name looked up on PATH


def test_apple_working_set_rule():
    assert hw.apple_working_set_gib(16) == pytest.approx(16 * 0.67)
    assert hw.apple_working_set_gib(32) == pytest.approx(32 * 0.67)
    assert hw.apple_working_set_gib(64) == pytest.approx(48)
    assert hw.apple_working_set_gib(64, 20480) == 20  # a configured limit is used as stated
    assert hw.parse_gpu_cores("Chipset Model: Apple M3 Max\n  Total Number of Cores: 40") == 40
    assert hw.parse_gpu_cores("") is None


def test_unified_memory_respects_the_gpu_working_set():
    mac = dict(ram_gib=32, available_gib=28, unified=True, gpu_working_set_gib=32 * 0.67)
    # qwen3:14b needs 10.92 GiB at 8,192 tokens, which is inside the working set
    assert hw.fit(mac, 8192, "qwen3:14b")["feasible"]
    tight = dict(mac, ram_gib=16, available_gib=14, gpu_working_set_gib=16 * 0.67 - 2)
    out = hw.fit(tight, 8192, "qwen3:14b")
    assert not out["feasible"] and out["theoretical_fit"] and "working set" in out["reason"]
    # Without a working-set figure the earlier rule is unchanged.
    assert hw.fit(dict(tight, gpu_working_set_gib=None), 8192, "qwen3:14b")["feasible"]


def test_multiple_gpus_pool_only_under_the_rule():
    card = lambda gib, vendor="NVIDIA", **kw: dict(model=vendor + " card", vendor=vendor, vram_gib=gib, free_gib=gib, integrated=False, **kw)
    two = dict(ram_gib=8, available_gib=6, vram_gib=12, free_vram_gib=12, gpus=[card(12), card(12)])
    single = hw.fit(dict(two, gpus=[card(12)]), 8192, "qwen3:30b")
    pooled = hw.fit(two, 8192, "qwen3:30b")
    # qwen3:30b needs 19.45 GiB; one 12 GiB card gives 10.2 usable, two give 20.4 less one compute buffer
    assert pooled["feasible"] and pooled["memory_plan"]["placement"] == "multi_gpu"
    assert not single["feasible"]
    assert len(pooled["memory_plan"]["gpu_split"]) == 2
    # Mixed vendors, an unknown size, or a tiny extra card are never pooled.
    assert not hw.fit(dict(two, gpus=[card(12), card(12, "AMD")]), 8192, "qwen3:30b")["feasible"]
    assert not hw.fit(dict(two, gpus=[card(12), dict(card(12), vram_gib=None)]), 8192, "qwen3:30b")["feasible"]
    assert not hw.fit(dict(two, gpus=[card(12), card(2)]), 8192, "qwen3:30b")["feasible"]
    # Free memory, not total memory, limits each card.
    busy = [dict(card(12), free_gib=2), card(12)]
    assert not hw.fit(dict(two, gpus=busy), 8192, "qwen3:30b")["feasible"]
    # Two integrated chips are not discrete cards.
    assert not hw.fit(dict(ram_gib=4, gpus=[dict(card(12), integrated=True)] * 2), 8192, "qwen3:30b")["feasible"]


def test_partial_offload_is_reported_but_not_feasible():
    gpu = dict(ram_gib=32, available_gib=24, vram_gib=8, free_vram_gib=8)
    out = hw.fit(gpu, 8192, "qwen3:14b")  # 10.92 GiB needed, 6.8 usable on the card, 22 in RAM
    assert out["feasible"]  # fits in system memory, as before
    out = hw.fit(dict(gpu, ram_gib=8, available_gib=7), 8192, "qwen3:14b")
    assert not out["feasible"] and out["theoretical_fit"]
    plan = out["memory_plan"]["offload"]
    assert 0 < plan["gpu_fraction"] < 1 and plan["gpu_layers"] < plan["layers"] == 40
    assert "system memory" in plan["speed_class"] or "GPU" in plan["speed_class"]
    assert "offload" in out["reason"]


def test_apps_reservation_cache_type_and_streams():
    base = dict(ram_gib=16, available_gib=12)
    assert hw.fit(base, 8192, "qwen3:14b")["feasible"]
    assert not hw.fit(dict(base, apps_reserved_gib=3), 8192, "qwen3:14b")["feasible"]
    f16 = hw.fit(base, 32768, "qwen3:14b", streams=2)["required_gib"]
    q8 = hw.fit(dict(base, kv_cache="q8_0"), 32768, "qwen3:14b", streams=2)["required_gib"]
    q4 = hw.fit(dict(base, kv_cache="q4_0"), 32768, "qwen3:14b", streams=2)["required_gib"]
    assert f16 > q8 > q4
    weights_and_runtime = 9.3e9 / hw.GIB + 1
    assert f16 - weights_and_runtime == pytest.approx(2 * 40 * 8 * 128 * 2 * 32768 * 2 / hw.GIB, abs=0.01)
    assert q4 - weights_and_runtime == pytest.approx(2 * 40 * 8 * 128 * (18 / 32) * 32768 * 2 / hw.GIB, abs=0.01)


def test_apply_machine_validates_and_describes_remote_machines():
    base = dict(ram_gib=16, vram_gib=4)
    assert hw.apply_machine(base, None) == base
    out = hw.apply_machine(base, dict(apps_reserved_gib=2, kv_cache="q8_0", runtime="CUDA", gpus=[dict(model="RTX 4090", vram_gib=24, count=2)]))
    assert out["gpu_count"] == 2 and out["total_vram_gib"] == 48 and out["apps_reserved_gib"] == 2 and out["gpus"][0]["vendor"] == "NVIDIA"
    rented = hw.apply_machine(base, dict(remote=dict(name="rented box", ram_gib=128, hourly_usd=1.2,
                                                     gpus=[dict(model="A100 80GB", vram_gib=80, count=4)])))
    assert rented["remote"] and rented["vram_gib"] == 80 and rented["total_vram_gib"] == 320 and rented["ram_gib"] == 128
    assert hw.fit(rented, 8192, "qwen3:30b")["feasible"]
    for bad in (dict(kv_cache="q2"), dict(runtime="Vulkan2"), dict(unknown=1), dict(apps_reserved_gib=-1),
                dict(gpus=[]), dict(gpus=[dict(vram_gib=8, count=0)]), dict(gpus=[dict(model="x; rm", vram_gib=8)]),
                dict(remote=dict(name="x")), "text"):
        with pytest.raises(ConfigError):
            hw.apply_machine(base, bad)


def test_inventory_documented_locations_read_only(tmp_path, monkeypatch):
    import subprocess

    def refuse(*a, **k):
        raise AssertionError("inventory must not run programs")
    monkeypatch.setattr(subprocess, "check_output", refuse)
    monkeypatch.setattr(subprocess, "run", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    manifests = tmp_path / ".ollama/models/manifests/registry.ollama.ai"
    (manifests / "library/qwen3").mkdir(parents=True)
    (manifests / "library/qwen3/4b").write_text(json.dumps(dict(layers=[
        dict(mediaType="application/vnd.ollama.image.model", size=2_500_000_000),
        dict(mediaType="application/vnd.ollama.image.license", size=11000)])))
    (manifests / "someone/tool").mkdir(parents=True)
    (manifests / "someone/tool/latest").write_text("not json")
    lm = tmp_path / ".lmstudio/models/pub/repo"
    lm.mkdir(parents=True)
    (lm / "m-Q4_K_M.gguf").write_bytes(b"x" * 2048)
    (lm / "notes.txt").write_text("ignored")
    cache = tmp_path / ".cache/llama.cpp"
    cache.mkdir(parents=True)
    (cache / "org_repo_file.gguf").write_bytes(b"y" * 1024)
    blobs = tmp_path / ".cache/huggingface/hub/models--org--name/blobs"
    blobs.mkdir(parents=True)
    (blobs / "abc").write_bytes(b"z" * 4096)
    found = hw.inventory(tmp_path, {}, "Linux")
    assert found["ollama"]["count"] == 2 and {m["name"] for m in found["ollama"]["models"]} == {"qwen3:4b", "someone/tool:latest"}
    assert next(m for m in found["ollama"]["models"] if m["name"] == "qwen3:4b")["size_gib"] == pytest.approx(2.5e9 / hw.GIB, abs=1e-3)
    assert found["lm_studio"]["count"] == 1 and found["llama_cpp_cache"]["count"] == 1
    assert found["huggingface_cache"]["models"][0]["name"] == "org/name"
    assert "models" not in hw.inventory(tmp_path, {}, "Linux", names=False)["ollama"]
    # Platform and environment variants choose the documented folders.
    mac = tmp_path / "Library/Caches/llama.cpp"
    mac.mkdir(parents=True)
    (mac / "a.gguf").write_bytes(b"1")
    assert hw.inventory(tmp_path, {}, "Darwin")["llama_cpp_cache"]["models"][0]["name"] == "a.gguf"
    win = tmp_path / "AppData/Local/llama.cpp"
    win.mkdir(parents=True)
    (win / "b.gguf").write_bytes(b"1")
    assert hw.inventory(tmp_path, {"LOCALAPPDATA": str(tmp_path / "AppData/Local")}, "Windows")["llama_cpp_cache"]["models"][0]["name"] == "b.gguf"
    custom = tmp_path / "elsewhere"
    (custom / "manifests/registry.ollama.ai/library/m").mkdir(parents=True)
    (custom / "manifests/registry.ollama.ai/library/m/t").write_text("{}")
    assert hw.inventory(tmp_path, {"OLLAMA_MODELS": str(custom)}, "Linux")["ollama"]["models"][0]["name"] == "m:t"
    # Links are never followed.
    (tmp_path / "link.gguf").symlink_to(lm / "m-Q4_K_M.gguf")
    (cache / "evil.gguf").symlink_to(tmp_path / "link.gguf")
    assert all(m["name"] != "evil.gguf" for m in hw.inventory(tmp_path, {}, "Linux")["llama_cpp_cache"]["models"])


def test_windows_registry_adapters_read_only():
    import types
    entries = {
        "0000": {"DriverDesc": "AMD Radeon RX 7900 XT", "HardwareInformation.qwMemorySize": (20 * hw.GIB).to_bytes(8, "little")},
        "0001": {"DriverDesc": "Intel(R) UHD Graphics 770"},
        "0002": {"DriverDesc": "Microsoft Basic Display Adapter"}}

    class Key:
        def __init__(self, name):
            self.name = name

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    fake = types.SimpleNamespace(HKEY_LOCAL_MACHINE=0,
                                 OpenKey=lambda root, path: Key(path[-4:]) if path[-4:] in entries else (_ for _ in ()).throw(OSError()),
                                 QueryValueEx=lambda key, name: (entries[key.name][name], 1) if name in entries[key.name] else (_ for _ in ()).throw(OSError()))
    cards = hw._windows_registry_gpus(fake)
    assert [c["vendor"] for c in cards] == ["AMD", "Intel"]
    assert cards[0]["vram_gib"] == 20 and not cards[0]["integrated"]
    assert cards[1]["integrated"] and cards[1]["vram_gib"] is None


def test_machine_profile_reaches_the_report(tmp_path):
    """A `machine` option adds GPUs and a reservation to the computer the answer is screened against."""
    from onism import advisor, advisor_sources
    from tests.test_advisor import records
    path = tmp_path / "h.json"
    path.write_text(json.dumps(records(40, "Extract totals")))
    calls, stats = advisor_sources.read([path])
    profile = dict(metered=True, machine=dict(
        apps_reserved_gib=1, gpus=[dict(model="NVIDIA GeForce RTX 4090", vram_gib=24)], runtime="CUDA"))
    report = advisor.build(calls, stats, profile, dict(ram_gib=32, available_gib=24, disk_gib=100, manual=True), hw.MODELS)
    assert report["hardware"]["apps_reserved_gib"] == 1 and report["hardware"]["gpu_count"] == 1


def test_clinfo_is_a_last_resort_for_amd_and_intel(monkeypatch):
    clinfo = ("[Intel/0] CL_DEVICE_NAME   Intel(R) Arc(TM) A750 Graphics\n[Intel/0] CL_DEVICE_VENDOR   Intel(R) Corporation\n"
              "[Intel/0] CL_DEVICE_TYPE   CL_DEVICE_TYPE_GPU\n[Intel/0] CL_DEVICE_GLOBAL_MEM_SIZE   %d\n" % (8 * hw.GIB))
    monkeypatch.setattr(hw, "_read", lambda path: "MemTotal: 16777216 kB\nMemAvailable: 8388608 kB" if path == "/proc/meminfo" else "")
    monkeypatch.setattr(hw.platform, "system", lambda: "Linux")
    monkeypatch.setattr(hw.Path, "glob", lambda *args: [])
    monkeypatch.setattr(hw, "_probe", lambda path, *a: clinfo if path.endswith("clinfo") else "")
    info = hw.detect()
    assert info["gpu_count"] == 1 and info["gpus"][0]["vendor"] == "Intel" and info["vram_gib"] == 8


def test_machine_profile_field_is_accepted_end_to_end(tmp_path):
    import json
    from onism import advisor, advisor_hardware as hw, advisor_sources
    from tests.test_advisor import records
    path = tmp_path / "h.json"
    path.write_text(json.dumps(records(50)))
    calls, stats = advisor_sources.read([path])
    r = advisor.build(calls, stats, dict(metered=True, days=1, machine=dict(ram_gib=64, gpus=[dict(model="RTX 4090", vram_gib=24, count=2)])),
                      {"manual": True}, hw.MODELS)
    assert r["hardware"]["gpu_count"] == 2


import sys as _sys


@pytest.mark.skipif(not _sys.platform.startswith("linux"), reason="reads the real Linux memory files")
def test_linux_detection_agrees_with_the_real_proc_files():
    """Not a fixture: compares detect() with this machine's own /proc/meminfo and logical core count."""
    import os
    from onism import advisor_hardware as hw
    found = hw.detect()
    total_kib = next(int(line.split()[1]) for line in open("/proc/meminfo") if line.startswith("MemTotal"))
    # A Linux container can have a lower usable ceiling than the host's MemTotal.
    from pathlib import Path
    total_bytes = total_kib * 1024
    try:
        cap = Path("/sys/fs/cgroup/memory.max").read_text().strip()
    except OSError:
        cap = ""
    if cap.isdecimal():
        total_bytes = min(total_bytes, int(cap))
    assert found["ram_gib"] == pytest.approx(total_bytes / 1024**3, rel=0.01)
    assert found["logical_cores"] == os.cpu_count()
    assert found["gpu_count"] == len(found["gpus"])


def test_a_dated_snapshot_name_is_priced_as_the_model_it_snapshots():
    index = hw.index_of({"lab/model-4-5": {}, "lab/other": {}})
    assert hw.resolve("model-4-5-20251001", index) == "lab/model-4-5"
    assert hw.resolve("lab/model-4-5-2026-05-14", index) == "lab/model-4-5"
    assert hw.resolve("unknown-20250101", index) is None
