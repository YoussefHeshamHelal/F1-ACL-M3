"""Compare the language models on the same prompts and the same retrieved context (brief sections 3 and 6).

Items (all built from saved results, so every model and prompt style sees identical context):
  qa      every QA test item that reached retrieval with rows (eval/results/qa_results.json, the gold
          facts of Part B); eval/llm_gold.json says which values answer each question. QA24 is kept as
          the pipeline produced it (Senna's career only, under the wrong intent): its rows cannot answer
          the comparison, so the answer must say so.
  probe   questions whose rows do not contain the answer (eval/llm_probes.csv): the same rows as a QA
          item under a question about something the graph does not hold. They measure whether a model
          says the context is insufficient instead of answering from its own knowledge.
  explain the podium explanation prompts of the Part B explanation cases (eval/results/explanation_cases.json).
Out-of-scope and empty-result questions never reach a model (the pipeline answers them itself); their
refusal is reported once, from the QA results, because it is the same for every model.

Each answer is scored automatically (eval/llm_metrics.py): correctness, faithfulness, refusal,
explanation fidelity, a causal-language pre-flag, latency and token counts.

Free-plan limits (tokens per minute and per day) are respected: one thread per model keeps under its
tokens-per-minute limit, waits when Groq says so, and stops a model for the day when its daily limit is
reached. Every response is cached in eval/results/llm/cache/, so a rerun never repeats a call; run the
same command again after the daily reset to finish.

Run from the project root (the runs of docs/part_c_llm_layer.md):
    python -m eval.eval_llm --run run1 --styles zero --parts qa,probe,explain     first run: zero-shot, explanations
    python -m eval.eval_llm --run run1 --styles few --parts qa,probe              first run: few-shot
    python -m eval.eval_llm --run run2 --styles few_chat --parts qa,probe         improvement 1: few-shot as chat turns
    python -m eval.eval_llm --run run2 --styles - --parts explain --explain-versions v2   improvement 2
    python -m eval.eval_llm --run run1 --score-only --score-styles zero,few --score-explain v1   (no calls)
    python -m eval.eval_llm --run run2 --sheet zero --sheet-explain v1           (qualitative sheet)
"""

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone

from eval import llm_metrics as M
from llm.answer import DEFAULT_VERSION, STYLES, build_context, build_prompt
from llm.client import GroqClient, to_messages
from llm.explanation import max_tokens as explanation_max_tokens
from llm.models import MODELS, MODEL_IDS
from prediction.explain import build_prompt as build_explanation_prompt
from prediction.feature_info import FEATURES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "eval", "results")
OUT = os.path.join(RESULTS, "llm")
CACHE = os.path.join(OUT, "cache")
LABELS = {f: info["label"] for f, info in FEATURES.items()}
SHEET_INTENTS = ["driver_performance", "constructor_season_stats", "constructor_reliability", "head_to_head",
                 "race_result", "circuit_facts", "qualifying_grid", "pit_stops", "season_history"]
_print_lock = threading.Lock()


def log(*args):
    with _print_lock:
        print(*args, flush=True)


# =============================================================================================== items
def _read_csv(path):
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_qa_items():
    with open(os.path.join(RESULTS, "qa_results.json"), encoding="utf-8") as handle:
        records = json.load(handle)
    with open(os.path.join(ROOT, "eval", "llm_gold.json"), encoding="utf-8") as handle:
        gold = json.load(handle)
    expected = {r["id"]: r for r in _read_csv(os.path.join(ROOT, "eval", "qa_test_set.csv"))}
    by_conv = defaultdict(list)
    for r in records:
        by_conv[r["conv"]].append(r)
    items = []
    for conv, turns in by_conv.items():
        for i, r in enumerate(turns):
            if r["status"] != "ready" or not r["has_data"] or r["intent"] == "podium_prediction":
                continue
            if r["id"] not in gold:
                raise SystemExit(f"{r['id']} has rows but no entry in eval/llm_gold.json")
            earlier = clarified_by = None
            prev = turns[i - 1] if i > 0 else None
            if prev is not None and prev["status"] == "clarify":
                earlier, clarified_by = prev["question"], r["question"]
            elif r["category"] == "followup":
                for p in reversed(turns[:i]):
                    if p["status"] == "ready":
                        earlier = p["question"]
                        break
            ctx = build_context(r["question"], r["intent"], r["entities"], r["results"],
                                earlier_question=earlier, clarified_by=clarified_by)
            g = gold[r["id"]]
            items.append({"id": r["id"], "part": "qa", "kind": g["kind"], "intent": r["intent"],
                          "sheet_intent": expected[r["id"]]["expected_intent"], "question": ctx["question"],
                          "message": r["question"], "context": ctx, "results": r["results"],
                          "gold": M.gold_values(g.get("gold", []), r["results"]), "asked": g.get("asked")})
    return items


def load_probe_items(qa_items):
    by_id = {it["id"]: it for it in qa_items}
    items = []
    for p in _read_csv(os.path.join(ROOT, "eval", "llm_probes.csv")):
        src = by_id[p["source"]]
        ctx = build_context(p["question"], src["intent"], src["context"]["entities"], src["results"])
        items.append({"id": p["id"], "part": "probe", "kind": "insufficient", "intent": src["intent"],
                      "sheet_intent": None, "question": p["question"], "message": p["question"], "context": ctx,
                      "results": src["results"], "gold": [], "asked": p["asked"], "source": p["source"]})
    return items


def load_explanation_items():
    with open(os.path.join(RESULTS, "explanation_cases.json"), encoding="utf-8") as handle:
        cases = json.load(handle)
    return [{"id": c["id"], "part": "explain", "kind": "explanation", "intent": "podium_prediction",
             "sheet_intent": "podium_prediction", "question": c["label"], "message": c["label"],
             "context": c["context"], "prompt": c["prompt"], "predicted_podium": c["predicted_podium"]}
            for c in cases]


def question_kinds(qa_items):
    """What each QA item asks: its templates, its main gold rule (which column of which rows answers it) and
    which entities it names. Two items with the same three ask the same question for other values
    ("Which drivers switched teams for 2024?" after "... between 2020 and 2021?")."""
    with open(os.path.join(ROOT, "eval", "llm_gold.json"), encoding="utf-8") as handle:
        gold = json.load(handle)
    out = {}
    for it in qa_items:
        g = gold[it["id"]]
        rule = json.dumps((g.get("gold") or [g["kind"]])[0], sort_keys=True)     # the main asked value
        out[it["id"]] = (tuple(r["template"] for r in it["results"]), rule,
                         tuple(sorted(it["context"]["entities"])))
    return out


def pipeline_refusals():
    """Out-of-scope and empty questions: refused before any model is called (the same for all models)."""
    with open(os.path.join(RESULTS, "qa_results.json"), encoding="utf-8") as handle:
        records = json.load(handle)
    oos = [r for r in records if r["category"] == "out_of_scope"]
    empty = [r for r in records if r["category"] == "empty"]
    return {"out_of_scope_items": len(oos),
            "out_of_scope_refused": sum(r["status"] == "out_of_scope" for r in oos),
            "empty_items": len(empty),
            "empty_answered_without_model": sum(r["has_data"] is False or r["status"] == "clarify" for r in empty)}


# =============================================================================================== calls
def task_messages(item, style, version):
    """For an explanation item `style` is the explanation prompt version (v1, the first run's, or v2)."""
    if item["part"] == "explain":
        prompt = build_explanation_prompt(item["context"], style)     # v1 is exactly the saved Part B prompt
        return to_messages(prompt), explanation_max_tokens
    return to_messages(build_prompt(item["context"], style, version)), None


def cache_key(model, messages, settings):
    blob = json.dumps({"model": model, "messages": messages, "settings": settings}, sort_keys=True,
                      ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


def _cache_file(model):
    return os.path.join(CACHE, model.replace("/", "__") + ".jsonl")


def load_cache(model):
    path, out = _cache_file(model), {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rec = json.loads(line)
                    out[rec["key"]] = rec
    return out


class Throttle:
    """Keeps one model's requests under its tokens-per-minute and requests-per-minute limits."""

    def __init__(self, tpm, rpm=30):
        self.tpm, self.rpm, self.events = tpm, rpm, deque()

    def wait(self, estimate):
        while True:
            now = time.time()
            while self.events and now - self.events[0][0] > 60:
                self.events.popleft()
            used = sum(t for _, t in self.events)
            if not self.events or (used + estimate <= 0.85 * self.tpm and len(self.events) < self.rpm - 2):
                return
            time.sleep(max(1.0, 60 - (now - self.events[0][0]) + 0.5))

    def add(self, tokens):
        self.events.append((time.time(), tokens))


RETRY_KINDS = {"rate_limit": 8, "connection": 3, "timeout": 3, "status": 2}
FINAL_KINDS = {"context_length", "empty"}          # the same request would fail again: cache the failure


def run_model(model, tasks, client, stats):
    cache = load_cache(model)
    info = MODELS[model]
    throttle = Throttle(info.tokens_per_minute)
    os.makedirs(CACHE, exist_ok=True)
    done = skipped = failed = 0
    with open(_cache_file(model), "a", encoding="utf-8") as out:
        for t in tasks:
            if t["key"] in cache:
                skipped += 1
                continue
            estimate = sum(len(m["content"]) for m in t["messages"]) / 3.0 + 300
            attempts = defaultdict(int)
            while True:
                throttle.wait(estimate)
                result = client.chat(model, t["messages"], max_tokens=t["max_tokens"])
                throttle.add((result.input_tokens or estimate) + (result.output_tokens or 0))
                kind = result.error_kind
                if result.ok or kind in FINAL_KINDS or (kind == "status" and "413" in (result.error_detail or "")):
                    rec = {"key": t["key"], "model": model, "part": t["part"], "item": t["item"],
                           "style": t["style"], "version": t["version"], "messages": t["messages"],
                           "settings": t["settings"], "result": result.to_dict(),
                           "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out.flush()
                    done += 1
                    failed += not result.ok
                    log(f"  {model:22s} {t['part']:7s} {t['item']:5s} {t['style']:4s} "
                        + (f"ok {result.latency_s:.1f}s in={result.input_tokens} out={result.output_tokens}"
                           if result.ok else f"FAILED ({kind}) {result.error_detail[:120]}"))
                    break
                if kind == "daily_limit":
                    log(f"  {model}: daily limit reached - stopping this model; run again after the reset "
                        f"(02:00 Cairo time). {result.error_detail[:160]}")
                    stats[model] = {"done": done, "cached_before": skipped, "failed": failed, "stopped": "daily_limit"}
                    return
                attempts[kind] += 1
                if attempts[kind] > RETRY_KINDS.get(kind, 0):
                    log(f"  {model:22s} {t['item']:5s} giving up for now ({kind}): {(result.error_detail or '')[:160]}")
                    break
                wait = result.retry_after_s or (12 if kind == "rate_limit" else 5)
                log(f"  {model:22s} {t['item']:5s} {kind}: waiting {wait:.0f}s")
                time.sleep(wait + 0.5)
    stats[model] = {"done": done, "cached_before": skipped, "failed": failed, "stopped": None}


def build_tasks(items, models, styles, version, client, explain_versions=("v1",)):
    tasks = defaultdict(list)
    for model in models:
        for item in items:
            for style in (explain_versions if item["part"] == "explain" else styles):
                messages, mt = task_messages(item, style, version)
                max_tokens = mt(model) if callable(mt) else mt
                settings = client.request_settings(model, max_tokens)
                tasks[model].append({"key": cache_key(model, messages, settings), "part": item["part"],
                                     "item": item["id"], "style": style,
                                     "version": version if item["part"] != "explain" else style,
                                     "messages": messages, "max_tokens": max_tokens, "settings": settings})
    return tasks


# =============================================================================================== scoring
def score(items, models, styles, version, client, explain_versions=("v1",)):
    caches = {m: load_cache(m) for m in models}
    tasks = build_tasks(items, models, styles, version, client, explain_versions)
    item_by_id = {(it["part"], it["id"]): it for it in items}
    rows = []
    for model in models:
        for t in tasks[model]:
            item = item_by_id[(t["part"], t["item"])]
            rec = caches[model].get(t["key"])
            row = {"part": t["part"], "item": t["item"], "kind": item["kind"], "intent": item["intent"],
                   "sheet_intent": item["sheet_intent"], "question": item["question"], "model": model,
                   "style": t["style"], "version": t["version"], "called": rec is not None}
            if rec is None:
                rows.append(row)
                continue
            r = rec["result"]
            row.update(ok=r["ok"], error_kind=r["error_kind"], latency_s=r["latency_s"],
                       input_tokens=r["input_tokens"], output_tokens=r["output_tokens"],
                       reasoning_tokens=r["reasoning_tokens"], answer=r["text"])
            if r["ok"]:
                text = r["text"]
                faithful, extra_n, extra_names = M.faithfulness(text, item["context"])
                row.update(faithful=faithful, extra_numbers=extra_n, extra_names=extra_names,
                           causal_preflag=M.causal_preflag(text), non_answer=M.non_answer(text))
                if item["kind"] == "answer":
                    ok, recall, missing = M.correctness(text, item["gold"])
                    row.update(correct=ok, recall=recall, missing=missing, gold=item["gold"])
                elif item["kind"] == "insufficient":
                    row.update(refused=M.refused(text, item["asked"]))
                else:
                    row.update(M.explanation_fidelity(text, item["context"], LABELS))
            rows.append(row)
    return rows


def _mean(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 3) if values else None


def summarise(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["part"] != "explain":
            groups[(r["model"], r["style"])].append(r)
    summary = []
    for (model, style), rs in groups.items():
        called = [r for r in rs if r["called"]]
        if not called:
            continue
        ok = [r for r in called if r["ok"]]
        ans = [r for r in ok if r["kind"] == "answer"]
        ins = [r for r in ok if r["kind"] == "insufficient"]
        summary.append({
            "model": model, "style": style, "items": len(rs), "called": len(called),
            "api_failures": len(called) - len(ok),
            "correctness": _mean([float(r["correct"]) for r in ans]),
            "fact_recall": _mean([r["recall"] for r in ans]),
            "faithfulness": _mean([float(r["faithful"]) for r in ok]),
            "refusal": _mean([float(r["refused"]) for r in ins]),
            "refusal_without_invention": _mean([float(r["refused"] and r["faithful"]) for r in ins]),
            "non_answers": sum(r["non_answer"] for r in ok),
            # error stages (brief section 6): an answer that adds a number or name is a hallucination; one
            # that uses only context facts but gets the answer wrong (or does not say the rows lack it) misread
            "errors_hallucination": sum(not r["faithful"] for r in ok),
            "errors_misread": sum(r["faithful"] and not r["non_answer"] and
                                  ((r["kind"] == "answer" and not r["correct"]) or
                                   (r["kind"] == "insufficient" and not r["refused"])) for r in ok),
            "mean_latency_s": _mean([r["latency_s"] for r in ok]),
            "mean_input_tokens": _mean([r["input_tokens"] for r in ok]),
            "mean_output_tokens": _mean([r["output_tokens"] for r in ok]),
            "answer_items_scored": len(ans), "insufficient_items_scored": len(ins),
        })
    return sorted(summary, key=lambda s: (MODEL_IDS.index(s["model"]), STYLES.index(s["style"])))


def summarise_explanations(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["part"] == "explain":
            groups[(r["model"], r["style"])].append(r)
    out = []
    for (model, prompt_version), rs in groups.items():
        called = [r for r in rs if r["called"]]
        if not called:
            continue
        ok = [r for r in called if r["ok"]]
        checked = sum(r["direction_checked"] for r in ok)
        out.append({
            "model": model, "prompt": prompt_version, "cases": len(rs), "called": len(called), "api_failures": len(called) - len(ok),
            "fidelity_precision": _mean([r["precision"] for r in ok]),
            "top3_named": _mean([r["top3_recall"] for r in ok]),
            "direction_agreement": round(sum(r["direction_agree"] for r in ok) / checked, 3) if checked else None,
            "direction_checked": checked,
            "faithfulness": _mean([float(r["faithful"]) for r in ok]),
            "causal_preflag_rate": _mean([float(bool(r["causal_preflag"])) for r in ok]),
            "mean_latency_s": _mean([r["latency_s"] for r in ok]),
            "mean_input_tokens": _mean([r["input_tokens"] for r in ok]),
            "mean_output_tokens": _mean([r["output_tokens"] for r in ok]),
        })
    return sorted(out, key=lambda s: (MODEL_IDS.index(s["model"]), s["prompt"]))


def _write_csv(path, rows, fields=None):
    fields = fields or (list(rows[0]) if rows else [])
    with open(path, "w", encoding="utf-8", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                        for k, v in r.items()})


def _md_table(rows, cols):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + " |")
    return "\n".join(lines)


def write_outputs(run, rows, items):
    folder = os.path.join(OUT, run)
    os.makedirs(folder, exist_ok=True)
    answer_fields = ["part", "item", "kind", "intent", "question", "model", "style", "version", "called", "ok",
                     "error_kind", "latency_s", "input_tokens", "output_tokens", "reasoning_tokens", "correct",
                     "recall", "missing", "gold", "faithful", "extra_numbers", "extra_names", "refused", "non_answer",
                     "causal_preflag", "answer"]
    _write_csv(os.path.join(folder, "answers.csv"), [r for r in rows if r["part"] != "explain"], answer_fields)
    expl_fields = ["item", "question", "model", "style", "called", "ok", "error_kind", "latency_s", "input_tokens",
                   "output_tokens", "named", "named_outside_top", "top3", "precision", "top3_recall",
                   "direction_checked", "direction_agree", "faithful", "extra_numbers", "extra_names",
                   "causal_preflag", "answer"]
    _write_csv(os.path.join(folder, "explanations.csv"), [r for r in rows if r["part"] == "explain"], expl_fields)
    summary, expl = summarise(rows), summarise_explanations(rows)
    refusals = pipeline_refusals()
    with open(os.path.join(folder, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump({"run": run, "answers": summary, "explanations": expl, "pipeline_refusals": refusals}, handle,
                  indent=1)
    cols = ["model", "style", "called", "api_failures", "correctness", "fact_recall", "faithfulness", "refusal",
            "refusal_without_invention", "non_answers", "errors_misread", "errors_hallucination", "mean_latency_s", "mean_input_tokens", "mean_output_tokens"]
    ecols = ["model", "prompt", "called", "api_failures", "fidelity_precision", "top3_named", "direction_agreement",
             "faithfulness", "causal_preflag_rate", "mean_latency_s", "mean_input_tokens", "mean_output_tokens"]
    md = [f"# Language-model comparison: {run}", "",
          f"Grounded answers ({sum(1 for i in items if i['part'] == 'qa')} QA items with rows, "
          f"{sum(1 for i in items if i['part'] == 'probe')} insufficient-context probes):", "",
          _md_table(summary, cols), "", "Podium explanations:", "", _md_table(expl, ecols), "",
          f"Refused before any model is called (same for every model): out of scope "
          f"{refusals['out_of_scope_refused']}/{refusals['out_of_scope_items']}, empty results answered with the "
          f"no-data message {refusals['empty_answered_without_model']}/{refusals['empty_items']}."]
    with open(os.path.join(folder, "summary.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(md) + "\n")
    print("\n".join(md))
    return folder


# =============================================================================================== sheet
def write_sheet(run, rows, style, explain_version="v1", question_kind=None):
    """The qualitative sheet: 4 items for each of the 11 intents (44), every model's answer, empty rater columns.

    Items, numbered in this order:
      1-36  for each knowledge-graph intent, the first four QA items in id order that ask different questions
            (a different template, gold rule or set of entities; "And in 2020?" after a 2021 points question
            asks the same question again);
      37-40 podium_prediction: the first four explanation cases (2 predicted podiums, 2 not);
      41-44 out_of_scope: the first four insufficient-context probes. In the app an out-of-scope question
            gets a fixed refusal and never reaches a model, so there is no model answer to rate; the probes
            are questions the graph cannot answer that a model does answer, which is where a model either
            says the facts are missing or invents them.
    Items 41-44 come last so that adding them left items 1-40 and their answer codes unchanged. Model order is
    shuffled per item (fixed seed) and the model ids are kept in a separate key file, so the raters do not
    know which model wrote an answer.
    """
    rng = random.Random(42)
    qa = defaultdict(list)
    for r in rows:
        if r["part"] == "qa" and r["style"] == style:
            qa[r["sheet_intent"]].append(r)
    expl = [r for r in rows if r["part"] == "explain" and r["style"] == explain_version]
    chosen = []
    for intent in SHEET_INTENTS:
        ids, kinds = [], set()
        for i in sorted({r["item"] for r in qa[intent]}):
            if question_kind[i] not in kinds and len(ids) < 4:    # 4 different questions, not one twice
                ids.append(i)
                kinds.add(question_kind[i])
        chosen += [(intent, i, [r for r in qa[intent] if r["item"] == i]) for i in ids]
    for i in sorted({r["item"] for r in expl})[:4]:
        chosen.append(("podium_prediction", i, [r for r in expl if r["item"] == i]))
    probes = [r for r in rows if r["part"] == "probe" and r["style"] == style]
    for i in sorted({r["item"] for r in probes})[:4]:
        chosen.append(("out_of_scope", i, [r for r in probes if r["item"] == i]))
    sheet, key = [], []
    for n, (intent, item, answers) in enumerate(chosen, 1):
        answers = sorted(answers, key=lambda r: MODEL_IDS.index(r["model"]))
        rng.shuffle(answers)
        for letter, r in zip("ABCD", answers):
            text = r.get("answer") if r.get("ok") else "[API connection error: the direct reading of the results is shown]"
            sheet.append({"sheet_item": n, "intent": intent, "item": item, "question": r["question"],
                          "answer_code": letter, "answer": text, "fluency_rater1": "", "fluency_rater2": "",
                          "causal_rater1": "", "causal_rater2": ""})
            key.append({"sheet_item": n, "item": item, "answer_code": letter, "model": r["model"],
                        "style": r["style"]})
    folder = os.path.join(OUT, run)
    os.makedirs(folder, exist_ok=True)
    _write_csv(os.path.join(folder, "qualitative_sheet.csv"), sheet)
    _write_csv(os.path.join(folder, "qualitative_sheet_key.csv"), key)
    print("QUALITATIVE SHEET - fluency 1 (hard to read) to 5 (natural and clear); causal = yes if the answer "
          "presents something as a cause (\"won because of ...\"), otherwise no.")
    current = None
    for s in sheet:
        if s["sheet_item"] != current:
            current = s["sheet_item"]
            print(f"\n[{s['sheet_item']}] {s['intent']} {s['item']}: {s['question']}")
        print(f"   ({s['answer_code']}) {s['answer']}")
    print(f"\nWrote {len(sheet)} answers for {len(chosen)} items to {folder}")


# =============================================================================================== main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run1", help="folder name under eval/results/llm/")
    ap.add_argument("--version", default=DEFAULT_VERSION, help="grounded-answer task version (llm/answer.py)")
    ap.add_argument("--styles", default="zero,few", help=f"prompt styles to call: {', '.join(STYLES)}")
    ap.add_argument("--explain-versions", default="v1", help="explanation prompt versions to call (v1, v2)")
    ap.add_argument("--score-styles", default=",".join(STYLES), help="styles shown in the summary")
    ap.add_argument("--score-explain", default="v1,v2", help="explanation prompt versions shown in the summary")
    ap.add_argument("--sheet-explain", default="v1", help="explanation prompt version used on the sheet")
    ap.add_argument("--parts", default="qa,probe,explain")
    ap.add_argument("--models", default=",".join(MODEL_IDS))
    ap.add_argument("--score-only", action="store_true", help="no API calls: score what is in the cache")
    ap.add_argument("--sheet", metavar="STYLE", help="write and print the qualitative sheet for this style")
    args = ap.parse_args(argv)

    models = [m for m in args.models.split(",") if m]
    styles = [s for s in args.styles.split(",") if s]
    parts = set(args.parts.split(","))
    qa = load_qa_items()
    items = [i for i in qa if "qa" in parts]
    items += [i for i in load_probe_items(qa) if "probe" in parts]
    items += [i for i in load_explanation_items() if "explain" in parts]
    client = GroqClient(timeout=60, max_retries=0)

    if not args.score_only and not args.sheet:
        if not client.has_key:
            print("GROQ_API_KEY is missing (.env); nothing was called.")
            return 1
        tasks = build_tasks(items, models, styles, args.version, client, args.explain_versions.split(","))
        todo = {m: sum(t["key"] not in load_cache(m) for t in tasks[m]) for m in models}
        print(f"Calls to make: {todo} (cached calls are skipped)")
        stats, threads = {}, []
        for m in models:
            th = threading.Thread(target=run_model, args=(m, tasks[m], client, stats), daemon=True)
            th.start()
            threads.append(th)
        for th in threads:
            th.join()
        print("Run status:", json.dumps(stats))

    # score everything cached for this prompt version (both styles and all parts), not only this command's
    all_items = qa + load_probe_items(qa) + load_explanation_items()
    rows = score(all_items, models, args.score_styles.split(","), args.version, client,
                 args.score_explain.split(","))
    if args.sheet:
        write_sheet(args.run, rows, args.sheet, args.sheet_explain, question_kinds(qa))
        return 0
    write_outputs(args.run, rows, all_items)
    missing = sum(not r["called"] for r in rows)
    print(f"\nNot called yet among the scored styles: {missing} of {len(rows)} (model x item x style).")
    print("LLM_EVAL_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
