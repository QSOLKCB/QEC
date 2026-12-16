# SPDX-License-Identifier: MPL-2.0
from pathlib import Path


WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/build-test.yml"


def test_container_gate_configures_cache_before_build() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    cache = text.index("- name: Configure Docker Hub cache")
    build = text.index("- name: Build with runner-provided Docker")
    suite = text.index("- name: Run complete container suite without swallowing failures")
    assert cache < build < suite
    assert '["https://mirror.gcr.io"]' in text[cache:build]
    assert "sudo systemctl restart docker" in text[cache:build]
    assert "docker build -t qsolkcb-qec:ci -f Dockerfile ." in text[build:suite]
    assert "qsolkcb-qec:ci python -m pytest -q" in text[suite:]
