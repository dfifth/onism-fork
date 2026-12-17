import copy
import json

import pytest

from tests import demo_data as demo


@pytest.fixture
def settings():
    return copy.deepcopy(demo.demo_settings())


@pytest.fixture
def log_lines():
    return demo.synthetic_calls()


@pytest.fixture
def log_file(tmp_path, log_lines):
    path = tmp_path / "calls.jsonl"
    path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def settings_file(tmp_path, settings):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(settings), encoding="utf-8")
    return path
