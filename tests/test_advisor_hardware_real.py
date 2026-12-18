"""The device readers on real tool outputs from public reports (sources in tests/fixtures/hardware/SOURCES.md)."""
import re
from pathlib import Path

import pytest

from onism import advisor_hardware as hw

REAL = Path(__file__).resolve().parent / "fixtures" / "hardware"


def real(name):
    return (REAL / name).read_text(encoding="utf-8")


def seen(gpus):
    return [(g["model"], None if g["vram_gib"] is None else round(g["vram_gib"], 2)) for g in gpus]


def test_every_fixture_has_a_source():
    sources = real("SOURCES.md")
    files = sorted(str(p.relative_to(REAL)) for p in REAL.glob("*/*.txt"))
    assert files and all(f"`{f}`" in sources for f in files)


def test_nvidia_smi_lists_every_card():
    assert seen(hw.parse_nvidia_smi(real("nvidia-smi/rtx5070ti_5060ti_noheader_nounits.txt"))) == [
        ("NVIDIA GeForce RTX 5070 Ti", 15.92), ("NVIDIA GeForce RTX 5060 Ti", 15.93)]


@pytest.mark.parametrize("name, expected", [
    ("mi100_x4_json.txt", [("AMD Instinct MI100", 31.98)] * 4),
    ("rx6900xt_json.txt", [("AMD Radeon RX 6900 XT", 15.98)] * 2),
    ("rx7900xt_showproductname_showuse_meminfo.txt", [("AMD Radeon RX 7900 XT", 19.98)]),
    ("rx7900xtx_json.txt", [("AMD Radeon RX 7900 XTX", 23.98)]),
    ("rx9070xt_json.txt", [("AMD Radeon RX 9070 XT", 15.92)]),
    ("r9700_json.txt", [("AMD Radeon AI PRO R9700", 31.86), ("AMD Radeon 8060S Graphics", 1.0)]),
    # Strix Halo reports "Card Series": "N/A" and a bare PCI id as its model; the graphics target names it instead.
    ("strix_halo_gfx1151_meminfo_all.txt", [("AMD GPU (gfx1151)", 1.0)]),
    # Hygon's ROCm-derived tool uses other keys; its cards are not read as AMD ones.
    ("hygon_k100_ai_x4_json.txt", []),
])
def test_rocm_smi(name, expected):
    assert seen(hw.parse_rocm_smi(real("rocm-smi/" + name))) == expected


def test_amd_smi_reads_the_gpu_data_root_and_skips_warning_lines():
    text = real("amd-smi/rx7800xt_static_json.txt")
    assert seen(hw.parse_amd_smi(text)) == [("AMD Radeon RX 7800 XT", 15.98)]
    # ROCm 6 printed a bare list of cards; the same card in that layout reads the same.
    import json
    card = json.loads(text[text.index("{"):])["gpu_data"][0]
    assert seen(hw.parse_amd_smi(json.dumps([card]))) == [("AMD Radeon RX 7800 XT", 15.98)]
    assert hw.parse_amd_smi("not json") == [] and hw.parse_amd_smi('{"gpu_data": [{"asic": {}}]}') == []


def test_xpu_smi():
    b70 = hw.parse_xpu_smi(real("xpu-smi/b70_discovery_json.txt"))
    assert [(g["model"], g["integrated"], g.get("card")) for g in b70] == [
        ("Intel(R) Arc(TM) Pro B70 Graphics", False, "card1"), ("Intel(R) Arc(TM) Pro B70 Graphics", False, "card2"),
        ("Intel(R) Graphics", True, "card0")]           # the integrated chip at PCI 00:02.0
    assert all(g["vram_gib"] is None for g in b70)       # newer versions list devices without memory
    # Error lines before the JSON, and a device in survivability mode with no name, are skipped.
    masked = hw.parse_xpu_smi(real("xpu-smi/b70_discovery_json_masked.txt"))
    assert [g["model"] for g in masked] == ["Intel(R) Arc(TM) Pro B70 Graphics", "Intel(R) Graphics"]
    # A card the driver cannot name yet is listed by PCI id; memory comes as a JSON string.
    assert seen(hw.parse_xpu_smi(real("xpu-smi/b60_discovery_json_dump.txt"))) == [("Intel(R) Graphics (0xe211)", 23.91)] * 4


def test_xpu_smi_memory_comes_from_the_per_device_query(monkeypatch):
    listing = real("xpu-smi/b70_discovery_json.txt")
    one = '{"device_id": 0, "device_name": "Intel(R) Arc(TM) Pro B70 Graphics", "memory_physical_size_byte": "%d"}' % (32 * hw.GIB)
    calls = []

    def probe(path, *args):
        calls.append(args)
        return (one if "-d" in args else listing) if path.endswith("xpu-smi") else ""
    monkeypatch.setattr(hw, "_read", lambda path: "MemTotal: 67108864 kB\nMemAvailable: 33554432 kB" if path == "/proc/meminfo" else "")
    monkeypatch.setattr(hw.platform, "system", lambda: "Linux")
    monkeypatch.setattr(hw.Path, "glob", lambda *args: [])
    monkeypatch.setattr(hw, "_probe", probe)
    info = hw.detect()
    assert ("discovery", "-d", "0", "-j") in calls and ("discovery", "-d", "1", "-j") in calls
    assert ("discovery", "-d", "2", "-j") not in calls   # not asked for the integrated chip
    assert info["vram_gib"] == 32 and info["total_vram_gib"] == 64 and info["gpu_count"] == 3


def test_clinfo_integrated_chip_is_not_vram(monkeypatch):
    text = real("clinfo/intel_gen9_hd_raw.txt")
    (gpu,) = hw.parse_clinfo(text)
    assert gpu["model"] == "Intel(R) Gen9 HD Graphics NEO" and gpu["integrated"]   # CL_DEVICE_HOST_UNIFIED_MEMORY CL_TRUE
    # The default (not --raw) layout is not what Onism asks for, and reads as nothing rather than as wrong numbers.
    assert hw.parse_clinfo(real("clinfo/gfx803_default_format_gist_1620a99.txt")) == []
    monkeypatch.setattr(hw, "_read", lambda path: "MemTotal: 32505856 kB\nMemAvailable: 16252928 kB" if path == "/proc/meminfo" else "")
    monkeypatch.setattr(hw.platform, "system", lambda: "Linux")
    monkeypatch.setattr(hw.Path, "glob", lambda *args: [])
    monkeypatch.setattr(hw, "_probe", lambda path, *a: text if path.endswith("clinfo") else "")
    info = hw.detect()
    assert not info["vram_gib"] and not any(g.get("source") == "clinfo" for g in info["gpus"])


def _sysfs(tmp_path, values):
    for card, key, value in values:
        dev = tmp_path / card / "device"
        dev.mkdir(parents=True, exist_ok=True)
        (dev / "vendor").write_text("0x1002")
        (dev / key).write_text(value)
    return hw._drm_gpus(str(tmp_path))


def test_sysfs_values_from_real_machines(tmp_path):
    # An RX 7600 next to a Radeon 680M whose BIOS reserves 512 MiB: the small reservation is not pooled with the card.
    found = re.findall(r"/sys/class/drm/(card\d)/device/(mem_info_vram_\w+): (\d+)",
                       real("sysfs/rx7600_plus_680m_vram_total_used_loop.txt"))
    cards = {g["card"]: g for g in _sysfs(tmp_path / "a", found)}
    assert round(cards["card1"]["vram_gib"], 2) == 7.98 and cards["card2"]["vram_gib"] == .5
    room, count, split = hw._gpu_room(dict(gpus=list(cards.values()), vram_gib=cards["card1"]["vram_gib"]))
    assert count == 1 and split is None
    # Strix Halo with 96 GiB set aside for graphics in the BIOS.
    (size,) = re.findall(r"^(\d+)$", real("sysfs/strix_halo_vram_total_96gib_cat.txt"), re.M)
    (apu,) = _sysfs(tmp_path / "b", [("card0", "mem_info_vram_total", size)])
    assert apu["vram_gib"] == 96
