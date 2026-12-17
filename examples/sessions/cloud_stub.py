"""Stands in for a cloud service in this example: prints the sessions of cloud-export.json as the answer of a command.

A real source is an `http_json` source that asks a service for its sessions, or a command that calls the service's own tool.
This stub only shows how a `command` source works without any network.
"""

import sys
from pathlib import Path

sys.stdout.write((Path(__file__).resolve().parent / "cloud-export.json").read_text(encoding="utf-8"))
