# Project history

What was done, in order, with the results. Newest entries at the bottom.
Money spent so far: **$0**.

## 2026-11-19: Setup

- Git repo with a `.gitignore` written before the first commit. It keeps data, model files, run logs and secrets out of git.
- The Fireworks training cookbook is pinned at commit `74e103ab` (`scripts/setup_cookbook.sh`). It runs from its own Python 3.11 environment.
- `source scripts/env.sh` turns off telemetry (Fireworks skill analytics, Hugging Face, Weights & Biases) and activates that environment.
- `python main.py check` runs read-only setup checks. `python main.py sessions` is a read-only check for open Fireworks training sessions, because the account allows only one Glimmer training run at a time.
- Decisions:
  - **Model:** Meta's Muse Glimmer 30B, LoRA fine-tuned on Fireworks Serverless Training. That is free for jobs started before 2026-12-01 00:00 Pacific.
  - **Testing:** always at full precision (BF16) on Fireworks. This Mac (16 GB) cannot run a 30B model, and a 4-bit local copy would blur the results.
  - **Action format:** taps use a 0–1000 grid, so one label format works on every screen size. Every action is one JSON object, for example `{"action": "tap", "x": 951, "y": 87}`.

## 2026-11-19: Data

- Downloaded **AndroidControl** (Google, Apache 2.0) from Google's official storage: 20 files, 49.9 GB, plus the official split lists (`scripts/download_android_control.sh`).
- Wrote readers that open the files without TensorFlow:
  - `wire.py` decodes the protobuf format by hand;
  - `tfrecord.py` reads the record files;
  - `a11y.py` reads each screen's accessibility tree (the boxes of buttons and text on screen).
- Wrote the converter (`convert.py`). Each step of a human demo becomes one row: screenshot + goal + the last 8 actions → the human's next action.
- Checks against the real data:
  - **Split counts match the official numbers:** 13,594 / 137 / 1,543 demos for train / validation / test. The 9 train demos missing from the 13,603 had no actions at all.
  - **Scroll direction:** `scroll down` means "show what is further down". The free-text step notes sometimes say the opposite; the action labels are consistent.
  - **Taps land on something:** 99.9% of human taps fall inside a box on screen. For scoring, the target is the smallest *clickable* box under the tap. The smallest box of any kind is clickable only 46% of the time, so it would make a poor target.
  - **Four screen sizes** appear (1080×2400 is most common). Labels are checked to come out the same on every size.
- Full conversion: about 15 minutes, 8.7 GB of screenshots.

  | Split | Rows | Of which human steps | Of which added "done" rows |
  |---|---:|---:|---:|
  | train | 88,308 | 74,714 | 13,594 |
  | validation | 827 | | |
  | test | 9,987 | 8,444 | |

  Each demo's last screen gets an added `{"action": "done", "status": "complete"}` row so the model learns to stop. These rows are marked `end_of_demo` and scored separately from human steps.

- Choices that can still change:
  - screenshots shrunk to at most 1,000 image tokens (1080×2400 → 588×1316);
  - the last 8 actions in the prompt;
  - goal only, without the per-step notes;
  - no reasoning text in the answers, with the prompt set to "Reasoning strength: low."

## 2026-11-19: Render test (free, local)

`python main.py render-check` runs rows through Glimmer's real renderer, the same code training uses.

- **500 train rows, 0 problems.**
- **The screenshot is kept:** exactly one image per row, 987 tokens (966–968 for other screen sizes). That matches the "one token per 28×28 square" count.
- **Only the answer is trained:** the trained tokens are ` to=user<|message|>` + the action JSON + `<|eot|>`, about 19 tokens per row. The prompt, goal and image are never trained.
- **Length:** about 1,400 tokens per row, at most 1,557. A 2,048-token limit fits every row. The training script silently drops longer rows, so this matters.
- **Size:** one pass over all train rows is about 124M tokens. That would cost about $720 at the normal $5.86 per million, but it is free before the deadline.

## 2026-11-20: Training plan

Settings for the full run (not launched yet):

| Setting | Value | Note |
|---|---|---|
| LoRA rank / alpha | 16 / 32 | small adapter layers; the 30B base is unchanged |
| Learning rate | 1e-4 | |
| Schedule | warm up over the first 2% of steps, then cosine decay to 10% | |
| Epochs | 1 | more passes mainly memorize the training apps |
| Batch size | 32 rows | about 2,760 updates for one pass |
| Max sequence length | 2,048 | longest row is 1,557 |
| Gradient clipping | 1.0 | |
| Weight decay, Adam beta2 | 0.01, 0.95 | cookbook defaults |
| Checkpoints | every 30 minutes | the training loop runs on this Mac, so a crash or sleep can resume |
| Check-set loss during training | off | Fireworks does not say whether it is free; worst case about $10–30 |

**What is free:** Fireworks' docs and pricing page say "Muse Glimmer 30B SFT is free through November 30" on the Serverless Training API. The cookbook says only LoRA SFT is covered, for jobs started before 2026-12-01 00:00 Pacific.

**What is not free:** running the model to test it (sampling), and rented GPUs (deployments). Each gets its own cost estimate and approval.

## 2026-11-20: Trial runs (free)

Two small runs check the setup before the multi-day full run. `python main.py train overfit|speed`. Both close their training session when they finish and save nothing to the account.

### Trial A: overfitting test

Train on 32 rows (a mix of every action type) over and over until the model memorizes them.
- **What it checks:** the answers reach the trainer and the model can learn them. If the loss doesn't fall close to zero, something in the setup is broken.
- **What it doesn't check:** whether the model looks at the screenshot. With only 32 rows, the goal and past actions are enough to tell rows apart.
- **Pass rule (set before the run):** the average loss over the last pass is below 0.1.

**Result: PASSED.** Ran 13:10–13:29 on 2026-11-20: 100 steps in 18.6 minutes, at no cost.

| Step | 1 | 5 | 20 | 40 | 60–90 (typical) | last pass (97–100) average |
|---|---|---|---|---|---|---|
| Loss | 1.44 | 0.15 | 0.056 | 0.0007 | about 0.0000003 | **0.044** |

- **The loss fell from 1.44 to almost zero, so the model memorized all 32 answers.** In plain terms: at the start the model gave each correct answer token about a 24% chance. By step 40 it was above 99.9%.
- **Late spikes.** After the loss reached about zero, a few single steps jumped back up: step 36 (0.16), 91 (0.11), 97 (0.05) and 100 (0.12). Each time the next step was back near zero.
  - **Cause:** the optimizer (Adam) sizes each update by how big recent corrections have been. Once the answers are perfect, corrections become tiny: the gradient size was 0.0005 at step 80. An ordinary small correction then gets blown up into an oversized step, and the step after fixes it.
  - **Effect on the full run:** none expected. It only happens near zero loss on data seen over and over. The full run sees each row once, and its learning rate shrinks toward the end.
- **Gradient clipping was active on almost every early step.** Gradient sizes were 50–85 in the first steps, far above the 1.0 cap. Adam rescales updates anyway, so this changes little, but the cap is acting as a constant rescale, not a rare safety guard.
- **Speed:** 11 seconds per step of 8 rows on average, ranging from 3 to 22 seconds. The training machines are shared with other users, so speed varies.
- **Clean-up:** the training session closed when the run ended; the session check found nothing open afterwards.
- **Fix made:** the first summary marked this run "failed" by mistake. Its log parser skipped 3 steps the log printed as "-0.0000" (rounding noise), which shifted the per-pass averages. It now reads exact losses from the metrics file, and a test covers this case.

### Trial B: speed test

1,000 random train rows, one pass, with the full-run settings.
- **What it checks:** how fast Fireworks trains, which gives the real time estimate for the full run. Also that the loss starts falling and that saving a checkpoint works.

**Result: done, and everything worked.** Ran 13:30–13:36 on 2026-11-20: 32 steps in 5.0 minutes, including start-up and the checkpoint save, at no cost.

- **Speed: 7.9 seconds per step of 32 rows, about 4 rows per second.** Most steps took 2–5 seconds, with a slow one of about 20 seconds every few steps. A step took no longer than in Trial A, even with 4× the rows, so bigger batches use the machines better.
- **Full-run estimate: about 6–9 hours** for all 88,308 rows (about 2,760 steps). That's 6 hours at this pace and 8.5 hours at Trial A's slower pace, and longer if the shared machines are busy.
- **Loss: 1.22 at step 1, 0.25 by step 4, then 0.2–0.3 for the rest** (0.19 at the last step).
  - The quick early drop is the model learning the answer format.
  - What remains is the hard part: which element to tap and exactly where. That needs far more than 1,000 rows.
  - Every row here was seen only once, so this is an honest learning signal, but it is not a test score.
- **Checkpoint saving works:** the resumable copy took 5 seconds and the testable copy 6 seconds (about 33 seconds in all).
- **No rows dropped** for being too long.
- **The learning-rate schedule ran as planned:** 1e-4 at the start, down to 1e-5 at the last step.
- **Gradient sizes were 90–4,320, so the 1.0 cap rescaled every step.** One odd batch at step 6 reached 4,320. Large numbers are expected because the trainer adds the gradient up over all ~600 answer tokens in a batch. The cap stays: with Adam it mainly stops one odd batch like step 6 from swamping the next updates.
- **Clean-up:** the session closed when the run ended; the session check found nothing open.

## 2026-11-20: Full training run (free)

Started at 14:08 on 2026-11-20 with `python main.py train full`, kept awake with `caffeinate`, on AC power.

- **Data:** all 88,308 train rows, one pass, 2,760 steps of 32 rows. The training file (`sft/train.jsonl`, 10.9 GB, screenshots embedded) took 46 seconds to build.
- **Settings:** as in the training plan above.
- **Checkpoints:** every 30 minutes, or every 1/20 of the estimated run time if that is longer, so a crash can resume from the last one. The session stays open when the script exits so a resume is possible, but only right away: the session expires soon after its run stops.
- **Saving the result:** the final adapter is saved to the account as model `glimmer-android-sft-20261120-1408`.
  - **Why:** a training session's checkpoints stop loading soon after its run ends, but a saved model stays.
  - **Consequence:** the paid test can run later on a rented full-precision GPU instead of having to happen inside the session.

Progress so far:

| Time | Step | Loss | Pace |
|---|---|---|---|
| 14:10 | 1 | 1.28 | |
| 14:39 | 41 | 0.31 | about 45 s per step |
| 15:09 | 99 | 0.18 | about 31 s per step |
| 15:37 | 138 | 0.21 | about 43 s per step; first checkpoint saved (60 s resumable copy + 72 s testable copy) |

- **Slower than the speed test.** Steps take 30–45 seconds, against 8 in the speed test an hour earlier.
  - **Cause:** Fireworks' shared training machines. The Mac was 85% idle, the training processes sat at 0% CPU waiting for replies, upload was near zero between steps, and there were no retry or capacity errors.
  - **Effect:** at this pace the run takes about 24–33 hours instead of 6–9. It is still free, because the offer counts the start date.
- **Mac memory:** swap is nearly full (about 13 of 14 GB), mostly from browser and editor windows open for days. The training processes use about 0.2 GB.
- **Power:** the Mac switched to battery three times during the afternoon. The run kept going each time.

**Result: stopped early on purpose at step 386 of 2,760 (14%), at 17:59.** The laptop had to go offline.

- **Why not pause:** a true pause isn't possible. A stopped run can only resume while its session is alive, and Fireworks says the session expires soon after the run stops. Being offline for hours meant the checkpoints (last one at step 272) would no longer load.
- **Choice:** stop cleanly and **restart from step 0** later with `python main.py train full`. It is still free if started before 2026-12-01 Pacific. Nothing besides the 3 h 51 min of training is lost; the data and code are ready.
- **No errors** in 386 steps: 0 crashes, 0 retries, 0 rows skipped. The only warning was Hugging Face noting that the cached tokenizer was downloaded without logging in.
- **Pace:** 36 seconds per step on average. At that pace a full run takes about 27 hours, so the restart needs about a day of Wi-Fi and power.
- **Loss over the 386 steps,** in ten equal slices: 0.49, 0.24, 0.22, 0.21, 0.22, 0.23, 0.24, 0.25, 0.24, 0.22.
  - The loss fell fast in the first ~40 steps as the model learned the answer format, then stayed flat around 0.22.
  - **Possible reason:** most of the ~19 trained tokens per answer are format tokens the model gets right early, so slower gains on the hard tokens (which element, exact coordinates) barely move the average. Batch-to-batch noise hides them further.
  - **What will decide it:** whether the model actually got better is decided by the held-out test, not this curve.

## 2026-11-23: Full training run #2 (free)

Restarted from step 0 at 15:30 Pacific on 2026-11-23 with the same settings and data. The model will be saved as `glimmer-android-sft-20261123-1530`.

- **Pre-flight checks before launch:**
  - no open Fireworks sessions (run #1's had expired);
  - training file had all 88,308 rows;
  - 57 tests pass;
  - 251 GB disk free;
  - Fireworks API reachable;
  - well before the free deadline.
  - Launch was held until the Mac was really on AC power. The first check found it on battery, although it was meant to be plugged in.
- **Same start as run #1:** step 1 loss was 1.2806, the same as run #1, because the seed and first batch are the same.
- **Events so far:**
  - **Power:** the charger dropped out once (16:18) and came back.
  - **Lid:** it was closed by accident and the Mac slept for 13 seconds (16:19:35–16:19:48). Training carried on; the next step finished at 16:20:31.
  - **Watcher fix:** the background watcher had silently stopped reading new log lines after a restructure (it missed step 100). Its power and process checks still worked. It was replaced with a simpler loop that re-reads new lines every 30 seconds, and was tested on the real log.
- **Heartbeat blip (01:25 on Nov 24):** the session heartbeat failed for about 2 minutes ("request timed out").
  - The SDK pings Fireworks every 10 seconds to keep the session alive, and Fireworks ends a session whose heartbeats keep failing.
  - It recovered on its own after one warning, and training steps never stopped. The watcher now flags every warning explicitly.

Progress:

| Time (Pacific) | Step | Loss | Note |
|---|---|---|---|
| Mon 15:31 | 1 | 1.28 | |
| Mon 17:32 | 138 | 0.25 | first checkpoint |
| Mon 21:35 | 400 | 0.16 | past run #1's stopping point |
| Tue 00:10 | 563 | 0.21 | checkpoint |
| Tue 04:32 | 860 | 0.21 | checkpoint (6th) |
| Tue 06:38 | 1,000 | 0.20 | 36% done |
| Tue 15:13 | 1,600 | 0.16 | |
| Tue 22:10 | 2,000 | 0.14 | |
| Wed 04:47 | 2,400 | 0.11 | |
| Wed 10:32 | **2,760** | 0.12 | all steps done |

**Result: DONE.** All 2,760 steps finished at 10:32 Pacific on Wed Nov 25, and the tuned model was saved to the account at 10:35. It cost $0.

- **The tuned model:** `glimmer-android-sft-20261123-1530` in the account.
  - Fireworks reports it READY and private.
  - It is a LoRA add-on (rank 16) for Muse Glimmer 30B, covering the attention and MLP layers (`q/k/v/o_proj`, `gate/up/down_proj`).
  - This was checked with a read-only lookup after training.
- **Time:** 43.1 hours (2,584 minutes), averaging 56 seconds per step. Speed varied from about 28 to 140 seconds per step depending on how busy Fireworks' shared machines were.
- **Clean run:**
  - 0 crashes and 0 rows skipped.
  - 20 checkpoints saved (19 periodic plus the final one).
  - 2 warnings: the startup Hugging Face notice, and one heartbeat blip at 01:25 on Nov 24 that recovered on its own.
  - The Mac slept once for 13 seconds (lid) and switched to battery a few times; none of this affected training.
- **Loss over the whole run** (average per tenth of the run):

  | Tenth | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | Loss | 0.259 | 0.207 | 0.191 | 0.186 | 0.173 | 0.163 | 0.156 | 0.153 | 0.146 | 0.140 |

  - The loss kept falling for the whole run, from 1.28 at step 1 to about 0.14 in the last tenth. The run-wide average was 0.177.
  - Run #1 only reached step 386, which is why it looked flat.
  - This is training loss on rows seen once, so it is a real learning signal, but it is **not a test score**. Whether the model got better at the task is decided by the held-out test (base vs tuned, including unseen apps).
- **Session:** the training session was left open on purpose, so a crash could have resumed. It will expire on its own; it costs nothing while idle, but holds the account's Glimmer training slot until it does.

## 2026-11-29: Offline test code (free)

`python main.py eval run ...` and `python main.py eval report ...` (`src/phone_agent/evaluate.py`, `src/phone_agent/score.py`).

**How a run works:**
- **Prompt:** each test step goes to a model with exactly the training prompt. A test checks this word for word.
- **Saving:** every answer is saved as it arrives.
- **Order:** rows go in a fixed random order, the same for both models, so a run stopped early is still a fair sample.
- **Resuming:** a rerun skips rows already answered, so nothing is paid for twice.
- **Spending limits:** `--limit` and `--max-minutes` cap how long a rented GPU is used, and `--max-errors` stops a broken run.

**Scoring rule:** a step is correct when the action type matches and:
- **Taps:** land inside the smallest clickable box under the human's tap. If the tap hit no clickable box, the smallest box of any kind; if there are no boxes, within 14% of the screen.
- **Scroll:** same direction.
- **Type and open_app:** same text after trimming spaces and case.
- **Done:** same status.
- **Thinking and parse failures:** text inside `<think>…</think>` is skipped. An answer that can't be parsed is wrong. Both rules apply to both models alike.

**Report:**
- Human steps overall, by test group (same apps, unseen apps, unseen categories, unseen tasks) and by action type, with the added "done" rows reported separately.
- 95% intervals, the paired difference, and an exact McNemar test.
- Also the looser "tap within 14%" rule many papers use, unparseable answers, and answers cut off by the token limit.

**Checks:**
- **Tests:** 26 new, 83 in total.
- **Full dry run on all 9,987 real test rows with stand-in models:**
  - A stand-in that always gives the human's action scored **100.0%**. So every human tap lands inside its target box, and the labels and scoring agree.
  - A stand-in that is right about 70% of the time scored 71.7%, and the report correctly flagged the gap as far beyond chance.
  - Took seconds and cost $0.

**Facts for the paid run** (from the cookbook docs):
- A tuned LoRA needs a dedicated deployment; Fireworks has no pay-per-token option for it.
- It is queried as `model="<full model path>#<full deployment path>"` at `/inference/v1/chat/completions`.
- A deployment bills by GPU-second while it is up, even with no traffic, so it is deleted right after use.

## 2026-12-08: Disk clean-up (free)

Training is done, so the training-only data was deleted to free space. The project went from **67 GB to 2.6 GB**.

**Deleted:**
- The original download: 20 TFRecord files, 47 GB.
- The training file `sft/train.jsonl` (10.9 GB).
- The training screenshots: 13,594 demo folders, 8.1 GB.

**Kept:**
- The test and validation screenshots (1.1 GB).
- The row lists for every split, including train (119 MB), so the write-up can still count training apps and steps.
- The split files `splits.json` and `test_subsplits.json`.
- Run logs.

**Checks after deleting:**
- All 9,987 test and 827 validation screenshots are present.
- The stand-in dry run still scores 100% on all test rows.
- All 83 tests pass.

**Trade-off:** retraining or re-converting the data would need the public download again (47 GB) and the ~15-minute conversion. `python main.py train` and `render-check` won't work until then. Neither is planned.

## Where things stand (2026-12-08)

- **Training is finished.** The tuned adapter `glimmer-android-sft-20261123-1530` is in the account.
- **The offline test code is finished and checked** (step A, free).
- **Training-only data deleted** to free disk space; the test data is kept.
- **Money spent:** $0.
- **Next: step B, the paid offline test.** Base vs tuned on the 9,987 test rows on rented full-precision (BF16) GPUs. It needs the user's approval and budget first.
