"""The public-users bench rebuilds text-free traces as agent logs Onism reads with the same token counts and tool calls."""
import importlib.util
from pathlib import Path

from onism import advisor_sources

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("public_users", ROOT / "bench" / "public_users" / "run.py")
pu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pu)


def test_filler_never_repeats_and_holds_no_digits():
    texts = [pu.filler(n) for n in range(2000)]
    assert len(set(texts)) == 2000 and not any(ch.isdigit() for t in texts for ch in t)


def test_a_rebuilt_session_is_read_with_its_tokens_and_tool_calls(tmp_path):
    folder = tmp_path / "projects" / "-x"
    folder.mkdir(parents=True)
    reqs = [dict(k=i, t=1.8e9 + 60 * i, model="model-omega", input=100 + i, cache_read=5000 * i, cache_write=700, output=50,
                 tools=["Bash"] if i % 2 == 0 else [], user=i == 0, side=False) for i in range(6)]
    pu.write_session(folder, "s-1", reqs)
    calls, stats = advisor_sources.read([tmp_path / "projects"])
    assert len(calls) == 6
    assert [c.cached_tokens for c in calls] == [5000 * i for i in range(6)]
    assert [c.input_tokens for c in calls] == [100 + i + 5000 * i + 700 for i in range(6)]
    assert sum("[tool call] Bash" in c.output for c in calls) == 3
