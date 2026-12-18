# Real tool outputs

Each file is output of a GPU tool on a real machine, copied from a public issue, gist or bug report. Only the shell
prompt or surrounding prose was left out; the tool's own lines, warnings included, are unchanged. The tests in
tests/test_advisor_hardware_real.py read them with the same parsers Onism runs on your computer.

| File | Hardware | Source |
|---|---|---|
| `amd-smi/rx7800xt_static_json.txt` | AMD Radeon RX 7800 XT (gfx1101), Bazzite (Fedora 44) | https://github.com/nathaninline/ajean/issues/39 |
| `clinfo/gfx803_default_format_gist_1620a99.txt` | AMD gfx803 (Polaris) | https://gist.github.com/kazuki/1620a990984468ffc2387ea839a77b92 |
| `clinfo/intel_gen9_hd_raw.txt` | Intel Gen9 HD Graphics (NEO), 26.7 GB global mem | https://stateson.net/images/intel_raw.txt (linked from https://github.com/Ricks-Lab/benchMT/issues/6) |
| `nvidia-smi/rtx5070ti_5060ti_noheader_nounits.txt` | RTX 5070 Ti + RTX 5060 Ti, Windows 11 | https://github.com/NousResearch/hermes-agent/issues/107960 |
| `rocm-smi/hygon_k100_ai_x4_json.txt` | 4x Hygon DCU K100_AI (not AMD, ROCm-derived) | https://github.com/gpustack/gpustack/issues/3257 |
| `rocm-smi/mi100_x4_json.txt` | 4x AMD Instinct MI100 (gfx908), Linux 6.12 Debian | https://github.com/mw00/project-maya/issues/229 |
| `rocm-smi/r9700_json.txt` | AMD Radeon AI PRO R9700 (gfx1201) + second card (gfx1151 Strix Halo iGPU) | https://github.com/iTechMedic/kestrel/issues/1 |
| `rocm-smi/rx6900xt_json.txt` | AMD Radeon RX 6900 XT (gfx1030) (+ any other card in file) | https://github.com/mw00/project-maya/issues/681 |
| `rocm-smi/rx7900xt_showproductname_showuse_meminfo.txt` | AMD Radeon RX 7900 XT (gfx1100) | https://github.com/marimo-team/marimo/issues/9237 |
| `rocm-smi/rx7900xtx_json.txt` | AMD Radeon RX 7900 XTX (gfx1100) | https://github.com/mw00/project-maya/issues/1697 |
| `rocm-smi/rx9070xt_json.txt` | AMD Radeon RX 9070 XT (gfx1201) | https://github.com/zephel01/Abyss/issues/54 |
| `rocm-smi/strix_halo_gfx1151_meminfo_all.txt` | AMD Strix Halo APU (gfx1151, device 0x1586) | https://github.com/marimo-team/marimo/issues/9237 |
| `sysfs/rx7600_plus_680m_vram_total_used_loop.txt` | RX 7600 (Navi 33) card1 + Radeon 680M (Rembrandt) card2 | https://github.com/signerless/llm-checker/issues/59 |
| `sysfs/strix_halo_vram_total_96gib_cat.txt` | AMD Strix Halo, 96 GiB BIOS carve-out | https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/1471 |
| `xpu-smi/b60_discovery_json_dump.txt` | 4x Intel GPU 0xe211 (Arc Pro B60 / BMG-G21), device_name "Intel(R) Graphics [0xe211]" | https://github.com/intel/xpumanager/issues/127 |
| `xpu-smi/b70_discovery_json.txt` | 2x Intel Arc Pro B70 (0xe223) + Intel iGPU (0x7d67) | https://github.com/intel/xpumanager/issues/187 |
| `xpu-smi/b70_discovery_json_masked.txt` | same host as b70_discovery_json, ZE_AFFINITY_MASK=0,1 | https://github.com/intel/xpumanager/issues/187 |

Not covered by a real sample: the Windows registry reader (no public dump of the display adapter keys with
`HardwareInformation.qwMemorySize` was found), and Apple Silicon, whose readers use `sysctl` and `system_profiler`.
