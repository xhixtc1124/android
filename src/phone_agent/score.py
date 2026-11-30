"""Scoring for the offline test: is the model's next action right, and is B better than A?

A step counts as correct when the predicted action has the same type as the human's
action and its details match:
  tap / long_press  the point lands inside the target box: the smallest clickable box
                    under the human's tap (from the screen's accessibility tree). If the
                    tap hit no clickable box, the smallest box of any kind; if there are
                    no boxes at all, within 140 units (14% of the screen) of the human tap.
  scroll            same direction
  type              same text after trimming, lower-casing and collapsing spaces
  open_app          same app name after the same clean-up
  done              same status ("complete" for every demo end)
  back/home/wait    type only
An answer that cannot be parsed is wrong, for both models alike. If an answer contains
thinking in <think>...</think>, only the text after the last </think> is read.

Secondary numbers: action-type accuracy, and for taps the looser "within 14% of the
human tap" rule that many papers use, so results can be compared with them.

Statistics: Wilson 95% intervals for each accuracy, and an exact McNemar test on the
steps where exactly one of the two models is right (the paired comparison).
"""

from __future__ import annotations

import json
import math

from phone_agent.actions import POINT_ACTIONS, Action, ParseError, parse_action

DIST_UNITS = 140  # 14% of the 0-1000 range


def _clean(text: str | None) -> str:
    return " ".join((text or "").split()).lower()


def target_box(step: dict) -> list[int] | None:
    """The box a predicted tap must land in, or None (then the distance rule applies)."""
    boxes = step.get("target_boxes") or []
    for b in boxes:
        if b["interactive"]:
            return b["box"]
    return boxes[0]["box"] if boxes else None


def _inside(x: int, y: int, box: list[int]) -> bool:
    left, top, right, bottom = box
    return left <= x <= right and top <= y <= bottom


def _near(a: Action, b: Action) -> bool:
    return math.dist((a.x, a.y), (b.x, b.y)) <= DIST_UNITS


def score_step(step: dict, answer: str) -> dict:
    """Score one model answer against one step record."""
    gold = parse_action(step["label"])
    out = {"correct": False, "type_correct": False, "parse_error": None, "pred": None, "near": None}
    try:
        pred = parse_action((answer or "").rsplit("</think>", 1)[-1])
    except ParseError as e:
        out["parse_error"] = e.reason
        return out
    out["pred"] = json.loads(pred.to_json())
    out["type_correct"] = pred.action == gold.action
    if not out["type_correct"]:
        return out

    if gold.action in POINT_ACTIONS:
        box = target_box(step)
        out["near"] = _near(pred, gold)
        out["correct"] = _inside(pred.x, pred.y, box) if box else out["near"]
    elif gold.action == "scroll":
        out["correct"] = pred.direction == gold.direction
    elif gold.action == "type":
        out["correct"] = _clean(pred.text) == _clean(gold.text)
    elif gold.action == "open_app":
        out["correct"] = _clean(pred.app) == _clean(gold.app)
    elif gold.action == "done":
        out["correct"] = pred.status == gold.status
    else:
        out["correct"] = True
    return out


# --- statistics -------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion k/n (Wilson score interval)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value. b = steps only A got right, c = steps only B got right."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1))
    return min(1.0, 2 * tail / 2**n)


def paired_difference(b: int, c: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Accuracy of B minus accuracy of A over n paired steps, with a 95% interval."""
    if n == 0:
        return (0.0, 0.0, 0.0)
    d = (c - b) / n
    var = ((b + c) - (c - b) ** 2 / n) / n**2
    half = z * math.sqrt(max(var, 0.0))
    return (d, d - half, d + half)
