"""Tests for the offline-test runner: same prompt as training, resumable runs, API client behaviour."""

import argparse
import json

import httpx
import pytest

from phone_agent import evaluate
from phone_agent.evaluate import FireworksChat, RequestError, ordered
from phone_agent.prompt import prompt_messages, training_row


def _steps(n: int = 12) -> list[dict]:
    steps = []
    for i in range(n):
        label = {"action": "tap", "x": 500, "y": 500} if i % 3 else {"action": "back"}
        steps.append({
            "id": f"e{i}-s0", "goal": "Do it", "history": [], "step_instruction": None,
            "label": json.dumps(label), "label_source": "human" if i < n - 2 else "end_of_demo",
            "groups": ["IDD"] if i % 2 else ["app_unseen", "task_unseen"], "image": "x.jpg",
            "target_boxes": [{"box": [400, 400, 600, 600], "interactive": True}],
        })
    return steps


def test_eval_prompt_is_exactly_the_training_prompt():
    step = _steps(1)[0]
    assert prompt_messages(step, "data:image/jpeg;base64,AAAA") == training_row(step, "data:image/jpeg;base64,AAAA")["messages"][:-1]


def test_order_is_fixed_and_complete():
    steps = _steps()
    assert [s["id"] for s in ordered(steps)] == [s["id"] for s in ordered(list(reversed(steps)))]
    assert sorted(s["id"] for s in ordered(steps)) == sorted(s["id"] for s in steps)


@pytest.fixture
def fake_project(tmp_path, monkeypatch):
    steps = _steps()
    monkeypatch.setattr(evaluate, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(evaluate, "load_steps", lambda split="test": steps)
    monkeypatch.setattr(evaluate, "image_data_url", lambda path: "data:image/jpeg;base64,AAAA")
    return tmp_path


def _run_args(**kw):
    base = dict(run="t", tag="oracle", model=None, fake="oracle", split="test", limit=None, max_minutes=None,
                workers=2, max_tokens=64, max_errors=50, progress_every=100, base_url="")
    base.update(kw)
    return argparse.Namespace(**base)


def test_run_is_resumable_and_report_scores_it(fake_project, capsys):
    out = fake_project / "runs" / "eval-t" / "oracle.jsonl"
    assert evaluate.run(_run_args(limit=5)) == 0
    assert len(out.read_text().splitlines()) == 5
    assert evaluate.run(_run_args(limit=5)) == 0  # nothing new: already answered
    assert len(out.read_text().splitlines()) == 5
    assert evaluate.run(_run_args()) == 0  # the rest
    assert len(out.read_text().splitlines()) == 12
    assert evaluate.run(_run_args(tag="garbage", fake="garbage")) == 0

    rep = argparse.Namespace(run="t", a="garbage", b="oracle", split="test")
    assert evaluate.report(rep) == 0
    result = json.loads((fake_project / "runs" / "eval-t" / "report.json").read_text())
    human = result["sections"]["all human steps"]
    assert human["n"] == 10 and human["b"]["accuracy"] == 1.0 and human["a"]["accuracy"] == 0.0
    assert human["paired"]["only_b_right"] == 10 and human["paired"]["mcnemar_p"] < 0.01
    assert result["sections"]["demo end: says done (added rows)"]["n"] == 2
    assert "unseen apps" in (fake_project / "runs" / "eval-t" / "report.md").read_text()


def _client(handler, monkeypatch):
    monkeypatch.setenv("FIREWORKS_API_KEY", "fw_secret_for_tests")
    monkeypatch.setattr(evaluate.time, "sleep", lambda s: None)
    return FireworksChat("m", "https://example.invalid", 64, transport=httpx.MockTransport(handler))


def test_client_reads_answer_and_retries_busy_server(monkeypatch):
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429, json={"error": "busy"})
        body = json.loads(request.content)
        assert body["temperature"] == 0 and body["max_tokens"] == 64 and body["model"] == "m"
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"action": "back"}'}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 1400, "completion_tokens": 6}})

    out = _client(handler, monkeypatch)({}, [{"role": "user", "content": "hi"}])
    assert out["answer"] == '{"action": "back"}' and out["usage"]["prompt_tokens"] == 1400 and len(calls) == 2
    assert calls[1].headers["authorization"] == "Bearer fw_secret_for_tests"


def test_client_does_not_retry_bad_requests_or_leak_the_key(monkeypatch):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(400, json={"error": "bad model"})

    with pytest.raises(RequestError) as e:
        _client(handler, monkeypatch)({}, [])
    assert len(calls) == 1 and "400" in str(e.value) and "fw_secret_for_tests" not in str(e.value)
