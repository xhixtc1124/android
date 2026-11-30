"""Tests for the offline-test scoring rules and statistics."""

import json

import pytest

from phone_agent.score import mcnemar_exact, paired_difference, score_step, target_box, wilson


def _step(label: dict, boxes=None) -> dict:
    return {"label": json.dumps(label), "target_boxes": boxes}


TAP = {"action": "tap", "x": 500, "y": 500}
BUTTON = [{"box": [480, 490, 520, 510], "interactive": False}, {"box": [400, 450, 600, 550], "interactive": True}]


def test_tap_must_land_in_the_clickable_target():
    step = _step(TAP, BUTTON)
    assert target_box(step) == [400, 450, 600, 550]  # the clickable one, not the smaller label inside it
    inside = score_step(step, '{"action": "tap", "x": 590, "y": 545}')
    assert inside["correct"] and inside["type_correct"]
    outside = score_step(step, '{"action": "tap", "x": 610, "y": 500}')
    assert not outside["correct"] and outside["type_correct"] and outside["near"]


def test_tap_fallbacks():
    no_clickable = _step(TAP, [{"box": [490, 490, 510, 510], "interactive": False}])
    assert score_step(no_clickable, '{"action": "tap", "x": 505, "y": 505}')["correct"]
    assert not score_step(no_clickable, '{"action": "tap", "x": 530, "y": 500}')["correct"]
    no_boxes = _step(TAP, [])
    assert score_step(no_boxes, '{"action": "tap", "x": 600, "y": 590}')["correct"]  # ~135 units away
    assert not score_step(no_boxes, '{"action": "tap", "x": 650, "y": 500}')["correct"]  # 150 units away


def test_long_press_is_not_a_tap():
    s = score_step(_step(TAP, BUTTON), '{"action": "long_press", "x": 500, "y": 500}')
    assert not s["correct"] and not s["type_correct"]


@pytest.mark.parametrize(
    "label, answer, correct",
    [
        ({"action": "scroll", "direction": "down"}, '{"action": "scroll", "direction": "DOWN"}', True),
        ({"action": "scroll", "direction": "down"}, '{"action": "scroll", "direction": "up"}', False),
        ({"action": "type", "text": "Welsh cakes"}, '{"action": "type", "text": "  welsh   CAKES "}', True),
        ({"action": "type", "text": "Welsh cakes"}, '{"action": "type", "text": "Welsh cake"}', False),
        ({"action": "open_app", "app": "Zoho Meeting"}, '{"action": "open_app", "app": "zoho meeting"}', True),
        ({"action": "open_app", "app": "Zoho Meeting"}, '{"action": "open_app", "app": "Zoom"}', False),
        ({"action": "done", "status": "complete"}, '{"action": "done", "status": "complete", "answer": "3"}', True),
        ({"action": "done", "status": "complete"}, '{"action": "done", "status": "infeasible"}', False),
        ({"action": "back"}, '{"action": "back"}', True),
        ({"action": "wait"}, '{"action": "home"}', False),
        ({"action": "back"}, 'Sure, I will go back. {"action": "back"}', True),  # prose around the JSON is fine
    ],
)
def test_other_actions(label, answer, correct):
    assert score_step(_step(label), answer)["correct"] is correct


def test_thinking_before_the_answer_is_skipped():
    answer = '<think>Maybe {"action": "back"}? No, tap the button.</think>{"action": "tap", "x": 500, "y": 500}'
    assert score_step(_step(TAP, BUTTON), answer)["correct"]
    assert score_step(_step(TAP, BUTTON), "<think>tap the button</think>")["parse_error"] == "no_json"


@pytest.mark.parametrize("answer, reason", [("I would tap OK", "no_json"), ('{"action": "fly"}', "unknown_action"),
                                            ('{"action": "tap", "x": 1200, "y": 5}', "out_of_range"), ("", "no_json")])
def test_unparseable_answers_are_wrong(answer, reason):
    s = score_step(_step(TAP, BUTTON), answer)
    assert not s["correct"] and s["parse_error"] == reason


def test_mcnemar_exact():
    assert mcnemar_exact(10, 2) == pytest.approx(2 * 79 / 4096)  # P(X<=2), X~Bin(12, .5), two-sided
    assert mcnemar_exact(2, 10) == mcnemar_exact(10, 2)
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 3000) < 1e-300 or mcnemar_exact(0, 3000) == 0.0  # big counts don't overflow


def test_wilson_and_paired_difference():
    lo, hi = wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    assert wilson(0, 0) == (0.0, 0.0)
    d, lo, hi = paired_difference(b=10, c=30, n=200)
    assert d == pytest.approx(0.10) and lo < 0.10 < hi and lo > 0
