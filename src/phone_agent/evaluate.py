"""Offline test: ask a model for the next action on every test step, then compare two models.

    python main.py eval run --run NAME --tag base  --model MODEL_ID [--limit N] [--max-minutes M]
    python main.py eval run --run NAME --tag tuned --model MODEL_ID
    python main.py eval report --run NAME --a base --b tuned

    # free, no network: checks the whole pipeline with a stand-in model
    python main.py eval run --run dry --tag oracle --fake oracle
    python main.py eval run --run dry --tag noisy  --fake noisy
    python main.py eval report --run dry --a noisy --b oracle

`run` sends each test step's prompt (built by prompt.py, word for word what training
used) to a model behind Fireworks' OpenAI-compatible chat API and appends every answer
to runs/eval-NAME/TAG.jsonl as it arrives.
- Rows go in a fixed random order (seed 0), the same for every model, so a run that is
  stopped early still covers a fair sample, and two runs stopped early still overlap.
- A rerun skips rows already answered: nothing is paid for twice.
- --limit caps the rows; --max-minutes stops sending new requests after that long.
  Both exist to bound the time a rented GPU is used.

`report` scores both answer files on the rows they share (score.py) and writes
report.md and report.json to the same folder.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from phone_agent.actions import Action
from phone_agent.prompt import image_data_url, prompt_messages
from phone_agent.score import mcnemar_exact, paired_difference, score_step, wilson

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed" / "android_control"
RUNS_DIR = ROOT / "runs"
DEFAULT_BASE_URL = "https://api.fireworks.ai"
GROUPS = ("IDD", "app_unseen", "category_unseen", "task_unseen")
GROUP_NAMES = {
    "IDD": "same apps as training",
    "app_unseen": "unseen apps",
    "category_unseen": "unseen app categories",
    "task_unseen": "unseen tasks",
}


def load_steps(split: str = "test") -> list[dict]:
    with open(DATA_DIR / "steps" / f"{split}.jsonl") as f:
        return [json.loads(line) for line in f]


def ordered(steps: list[dict], seed: int = 0) -> list[dict]:
    """A fixed random order: any prefix is a fair sample of the whole split."""
    out = sorted(steps, key=lambda s: s["id"])
    random.Random(seed).shuffle(out)
    return out


def read_answers(path: Path) -> dict[str, dict]:
    """Answered rows by id (rows that ended in an error are not counted as answered)."""
    rows: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if "error" not in r:
                    rows[r["id"]] = r
    return rows


# --- models -----------------------------------------------------------------
class RequestError(RuntimeError):
    pass


class FireworksChat:
    """One model on Fireworks' OpenAI-compatible chat API. Never prints the API key."""

    RETRY_STATUS = {408, 409, 425, 429}

    def __init__(self, model: str, base_url: str, max_tokens: int, timeout: float = 120, retries: int = 6,
                 transport=None):
        import httpx

        key = os.environ.get("FIREWORKS_API_KEY")
        if not key:
            raise SystemExit("FIREWORKS_API_KEY is not set")
        self.model, self.max_tokens, self.retries = model, max_tokens, retries
        self._http = httpx.Client(base_url=base_url, headers={"Authorization": f"Bearer {key}"}, timeout=timeout,
                                  transport=transport)  # transport: tests pass a fake server
        self._transport_errors = (httpx.TransportError,)

    def __call__(self, step: dict, messages: list[dict]) -> dict:
        body = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens, "temperature": 0}
        last = ""
        for attempt in range(self.retries):
            if attempt:
                time.sleep(min(60, 2**attempt) + random.random())
            try:
                r = self._http.post("/inference/v1/chat/completions", json=body)
            except self._transport_errors as e:
                last = type(e).__name__
                continue
            if r.status_code == 200:
                data = r.json()
                choice = data["choices"][0]
                msg = choice.get("message") or {}
                reasoning = msg.get("reasoning_content") or ""
                return {
                    "answer": msg.get("content") or "",
                    "reasoning": reasoning[:2000],
                    "reasoning_chars": len(reasoning),
                    "finish": choice.get("finish_reason"),
                    "usage": data.get("usage") or {},
                }
            last = f"HTTP {r.status_code}: {r.text[:300]}"
            if r.status_code not in self.RETRY_STATUS and r.status_code < 500:
                break  # a request problem; retrying will not help
        raise RequestError(last)


class FakeChat:
    """Stand-in model for free pipeline checks. Deterministic per row.
    oracle: always the human's action. noisy: right ~70% of the time, otherwise a
    plausible mistake. garbage: never valid JSON."""

    def __init__(self, mode: str):
        self.model, self.mode = f"fake-{mode}", mode

    def __call__(self, step: dict, messages: list[dict]) -> dict:
        rng = random.Random(step["id"])
        if self.mode == "garbage":
            answer = "I would tap the button."
        elif self.mode == "oracle" or rng.random() < 0.7:
            answer = step["label"]
        else:
            answer = rng.choice([
                Action("tap", x=rng.randint(0, 1000), y=rng.randint(0, 1000)).to_json(),
                Action("scroll", direction=rng.choice(["up", "down"])).to_json(),
                Action("back").to_json(),
                "Sure! " + Action("wait").to_json(),
            ])
        return {"answer": answer, "reasoning": "", "reasoning_chars": 0, "finish": "stop", "usage": {}}


# --- run ----------------------------------------------------------------------
def run(args: argparse.Namespace) -> int:
    out_dir = RUNS_DIR / f"eval-{args.run}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.tag}.jsonl"
    client = FakeChat(args.fake) if args.fake else FireworksChat(args.model, args.base_url, args.max_tokens)

    steps = ordered(load_steps(args.split))
    done = read_answers(out_path)
    todo = [s for s in steps if s["id"] not in done]
    if args.limit is not None:
        todo = todo[: max(0, args.limit - len(done))]
    settings = {"tag": args.tag, "model": client.model, "split": args.split, "max_tokens": args.max_tokens,
                "temperature": 0, "started": time.strftime("%Y-%m-%d %H:%M:%S %z")}
    (out_dir / f"settings-{args.tag}.json").write_text(json.dumps(settings, indent=2))
    print(f"{args.tag}: {len(done)} already answered, {len(todo)} to go ({client.model})", flush=True)

    lock = threading.Lock()
    stats = Counter()
    started = time.monotonic()
    deadline = started + args.max_minutes * 60 if args.max_minutes else None

    def one(step: dict) -> None:
        t0 = time.monotonic()
        messages = prompt_messages(step, image_data_url(DATA_DIR / step["image"]))
        row = {"id": step["id"], "tag": args.tag, "model": client.model}
        try:
            row.update(client(step, messages))
        except RequestError as e:
            row["error"] = str(e)
        except Exception as e:  # e.g. an unexpected reply shape: record it, keep the paid run going
            row["error"] = f"{type(e).__name__}: {e}"[:300]
        row["latency_s"] = round(time.monotonic() - t0, 2)
        with lock:
            with open(out_path, "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            stats["error" if "error" in row else "ok"] += 1
            usage = row.get("usage") or {}
            stats["prompt_tokens"] += usage.get("prompt_tokens", 0)
            stats["completion_tokens"] += usage.get("completion_tokens", 0)
            n = stats["ok"] + stats["error"]
            if n % args.progress_every == 0 or n == len(todo):
                rate = n / max(1e-9, time.monotonic() - started)
                print(f"  {n}/{len(todo)} done, {stats['error']} errors, {rate:.2f} rows/s, "
                      f"tokens in {stats['prompt_tokens']:,} out {stats['completion_tokens']:,}", flush=True)

    pending: set = set()
    stopped_early = False
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for step in todo:
            if deadline and time.monotonic() > deadline:
                stopped_early = True
                break
            if stats["error"] >= args.max_errors:
                print(f"stopping: {stats['error']} errors (limit {args.max_errors})", flush=True)
                stopped_early = True
                break
            pending.add(pool.submit(one, step))
            if len(pending) >= args.workers * 2:
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for fut in finished:
                    fut.result()
        for fut in pending:
            fut.result()
    total = len(read_answers(out_path))
    print(f"{args.tag}: {total} rows answered in total; this session {stats['ok']} ok, {stats['error']} errors, "
          f"{(time.monotonic() - started) / 60:.1f} min" + (" (stopped early)" if stopped_early else ""), flush=True)
    return 0 if stats["error"] == 0 else 1


# --- report -----------------------------------------------------------------
def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def compare(scores_a: dict[str, dict], scores_b: dict[str, dict] | None, ids: list[str]) -> dict:
    """Accuracy of A (and B), with intervals and the paired test, over the given rows."""
    n = len(ids)
    out: dict = {"n": n}
    for name, scores in (("a", scores_a), ("b", scores_b)):
        if scores is None:
            continue
        k = sum(scores[i]["correct"] for i in ids)
        out[name] = {
            "correct": k,
            "accuracy": k / n if n else 0.0,
            "ci95": wilson(k, n),
            "type_accuracy": sum(scores[i]["type_correct"] for i in ids) / n if n else 0.0,
            "unparseable": sum(scores[i]["parse_error"] is not None for i in ids),
        }
    if scores_b is not None:
        b = sum(scores_a[i]["correct"] and not scores_b[i]["correct"] for i in ids)
        c = sum(scores_b[i]["correct"] and not scores_a[i]["correct"] for i in ids)
        d, lo, hi = paired_difference(b, c, n)
        out["paired"] = {"only_a_right": b, "only_b_right": c, "difference": d, "ci95": (lo, hi),
                         "mcnemar_p": mcnemar_exact(b, c)}
    return out


def report(args: argparse.Namespace) -> int:
    out_dir = RUNS_DIR / f"eval-{args.run}"
    steps = {s["id"]: s for s in load_steps(args.split)}
    answers_a = read_answers(out_dir / f"{args.a}.jsonl")
    answers_b = read_answers(out_dir / f"{args.b}.jsonl") if args.b else None
    ids = sorted(set(answers_a) & (set(answers_b) if answers_b is not None else set(answers_a)) & set(steps))
    if not ids:
        print("no answered rows to score")
        return 1
    scores_a = {i: score_step(steps[i], answers_a[i]["answer"]) for i in ids}
    scores_b = {i: score_step(steps[i], answers_b[i]["answer"]) for i in ids} if answers_b is not None else None

    human = [i for i in ids if steps[i]["label_source"] == "human"]
    ends = [i for i in ids if steps[i]["label_source"] == "end_of_demo"]
    sections = {"all human steps": compare(scores_a, scores_b, human)}
    for g in GROUPS:
        sections[f"{GROUP_NAMES[g]} ({g})"] = compare(scores_a, scores_b, [i for i in human if g in steps[i]["groups"]])
    by_type = defaultdict(list)
    for i in human:
        by_type[json.loads(steps[i]["label"])["action"]].append(i)
    for kind in sorted(by_type, key=lambda k: -len(by_type[k])):
        sections[f"action: {kind}"] = compare(scores_a, scores_b, by_type[kind])
    sections["demo end: says done (added rows)"] = compare(scores_a, scores_b, ends)

    extra = {}
    for name, scores, answers in (("a", scores_a, answers_a), ("b", scores_b, answers_b)):
        if scores is None:
            continue
        parse = Counter(scores[i]["parse_error"] for i in ids if scores[i]["parse_error"])
        pts = [i for i in human if json.loads(steps[i]["label"])["action"] in ("tap", "long_press")]
        extra[name] = {
            "tap_within_14pct": sum(bool(scores[i]["near"]) for i in pts) / len(pts) if pts else 0.0,
            "parse_errors": dict(parse),
            "cut_off_by_max_tokens": sum(answers[i].get("finish") == "length" for i in ids),
            "mean_output_tokens": (sum((answers[i].get("usage") or {}).get("completion_tokens", 0) for i in ids) / len(ids)),
            "mean_reasoning_chars": sum(answers[i].get("reasoning_chars", 0) for i in ids) / len(ids),
        }
    result = {"run": args.run, "a": args.a, "b": args.b, "rows_scored": len(ids),
              "rows_missing": {"a": len(steps) - len(answers_a), "b": (len(steps) - len(answers_b)) if answers_b is not None else None},
              "sections": sections, "extra": extra}
    (out_dir / "report.json").write_text(json.dumps(result, indent=2))
    md = render_markdown(result)
    (out_dir / "report.md").write_text(md)
    print(md)
    return 0


def render_markdown(r: dict) -> str:
    a, b = r["a"], r["b"]
    lines = [f"# Offline test: {a}" + (f" vs {b}" if b else ""), "",
             f"Rows scored: {r['rows_scored']} (answered by both)." if b else f"Rows scored: {r['rows_scored']}.", ""]
    head = f"| Part | Steps | {a} | {b} | {b} − {a} (95% CI) | Only {a} right / only {b} right | McNemar p |" if b \
        else f"| Part | Steps | {a} (95% CI) |"
    lines += [head, "|" + "---|" * (7 if b else 3)]
    for name, s in r["sections"].items():
        if s["n"] == 0:
            continue
        if b:
            p = s["paired"]
            lines.append(f"| {name} | {s['n']} | {_pct(s['a']['accuracy'])} | {_pct(s['b']['accuracy'])} | "
                         f"{100 * p['difference']:+.1f} pts ({100 * p['ci95'][0]:+.1f} to {100 * p['ci95'][1]:+.1f}) | "
                         f"{p['only_a_right']} / {p['only_b_right']} | "
                         f"{'<1e-300' if p['mcnemar_p'] < 1e-300 else format(p['mcnemar_p'], '.2g')} |")
        else:
            lo, hi = s["a"]["ci95"]
            lines.append(f"| {name} | {s['n']} | {_pct(s['a']['accuracy'])} ({_pct(lo)}–{_pct(hi)}) |")
    lines += ["", "Other numbers (all scored rows):", ""]
    for name, e in r["extra"].items():
        tag = a if name == "a" else b
        lines.append(f"- **{tag}**: taps within 14% of the human tap {_pct(e['tap_within_14pct'])}; "
                     f"unparseable answers {sum(e['parse_errors'].values())} {e['parse_errors'] or ''}; "
                     f"cut off by the token limit {e['cut_off_by_max_tokens']}; "
                     f"mean output tokens {e['mean_output_tokens']:.0f}; mean reasoning characters {e['mean_reasoning_chars']:.0f}")
    lines += ["", "A step is correct when the action type and its details match the human's (see score.py). "
              "McNemar compares the two models on the same steps; p < 0.05 means the difference is unlikely to be chance."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python main.py eval")
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="ask one model about every test step")
    r.add_argument("--run", required=True, help="name of this test run (folder runs/eval-NAME)")
    r.add_argument("--tag", required=True, help="short name for this model, e.g. base or tuned")
    who = r.add_mutually_exclusive_group(required=True)
    who.add_argument("--model", help="Fireworks model id to query (with its deployment)")
    who.add_argument("--fake", choices=["oracle", "noisy", "garbage"], help="free stand-in model, no network")
    r.add_argument("--split", default="test")
    r.add_argument("--limit", type=int, help="answer at most this many rows in total for this tag")
    r.add_argument("--max-minutes", type=float, help="stop sending new requests after this many minutes")
    r.add_argument("--workers", type=int, default=8, help="requests in flight at once")
    r.add_argument("--max-tokens", type=int, default=512)
    r.add_argument("--max-errors", type=int, default=50, help="stop after this many failed requests")
    r.add_argument("--progress-every", type=int, default=250)
    r.add_argument("--base-url", default=os.environ.get("FIREWORKS_BASE_URL", DEFAULT_BASE_URL))
    p = sub.add_parser("report", help="score and compare answer files")
    p.add_argument("--run", required=True)
    p.add_argument("--a", required=True, help="first model tag (the baseline)")
    p.add_argument("--b", help="second model tag (the one being tested)")
    p.add_argument("--split", default="test")
    args = parser.parse_args(argv)
    return run(args) if args.cmd == "run" else report(args)


if __name__ == "__main__":
    sys.exit(main())
