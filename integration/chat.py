"""One chat turn through the whole pipeline (brief sections 1-3 and 5, chat view).

    chat = ChatSession()                                   # one per browser session (keeps the entity cache)
    entry = chat.handle("How many wins did Hamilton have at Silverstone before 2020?", graph, client, models)

Flow of one message:
  Part A  NLUSession.process: intent + entities, the entity cache, clarifying questions
    clarify       -> the question is shown in the same thread; the next message is read as the answer
    out_of_scope  -> the refusal message, no retrieval and no trace; the cache is not touched
    rephrase      -> ask the user to rephrase
    ready, podium_prediction -> the prediction view, pre-filled (no question template runs)
    ready, other  -> Part B
  Part B  Graph.retrieve: the parameterised Cypher templates; no rows -> the "no data" message, no model
  Part C  build_context + answer() for each of the two chosen models, in two threads, on the same context

The context for the language model says where the entities came from (brief 1.b and 3.a):
  * the answer to a clarifying question: the original question and the user's reply ("Lewis");
  * a follow-up ("And in 2020?"): the previous answered question.
The template router reads the wording of the question (for example "changed teams"), so after a
clarification it reads the original question, not the reply.

Every turn is written to the turn log (integration/turnlog.py) and returned as an `entry` for the interface.
"""

import uuid
from concurrent.futures import ThreadPoolExecutor

from llm.answer import answer, build_context
from nlu.pipeline import NLUSession
from integration import turnlog


def _answer_view(out):
    """What the interface needs from one model's answer."""
    r = out.get("result")
    return {"model": out["model"], "text": out["text"], "fallback": out["fallback"],
            "user_message": out["user_message"],
            "latency_s": r.latency_s if r else None,
            "input_tokens": r.input_tokens if r else None, "output_tokens": r.output_tokens if r else None}


def answer_both(client, models, ctx):
    """Both models on the same context, at the same time (the wait is the slower call, not the sum)."""
    with ThreadPoolExecutor(max_workers=max(1, len(models))) as pool:
        return list(pool.map(lambda m: answer(client, m, ctx), models))


class ChatSession:
    def __init__(self, nlu=None):
        self.nlu = nlu or NLUSession()
        self.id = uuid.uuid4().hex[:8]
        self.messages = []           # [{"role": "user"|"assistant", ...}] in order: the thread shown
        self.last_question = None    # the last question that was answered (for follow-up context)
        self.turn_no = 0

    def cache(self):
        return self.nlu.cache_display()

    def handle(self, text, graph, client, models, prefill_fn=None, log=True):
        """Process one user message; append the user message and the reply to the thread; return the reply."""
        self.turn_no += 1
        self.messages.append({"role": "user", "text": text})
        pending = self.nlu.pending
        pending_text = pending.text if pending is not None else None
        # "What about Ferrari?" after a driver question asks "team results instead? (yes / no)": the "yes" makes
        # the follow-up go ahead, so its context is the follow-up's, not a choice between candidates.
        switch = pending is not None and pending.clarification.kind == "switch_intent"
        turn = self.nlu.process(text)
        clarified = turn.status == "ready" and pending_text is not None
        question = pending_text if clarified else text          # the question this turn answers

        entry = {"role": "assistant", "kind": turn.status, "text": turn.message, "answers": [], "trace": None}
        record = {"type": "chat", "session": self.id, "turn": self.turn_no, "message": text,
                  "status": turn.status, "intent": turn.intent,
                  "entities": turn.slots.display() if turn.slots else {},
                  "followup": turn.followup, "answer_to_clarification": pending_text if clarified else None,
                  "masked": turn.masked,
                  "classifier": {"method": turn.classification.method, "reason": turn.classification.reason}
                  if turn.classification else None}

        if turn.status == "ready" and turn.intent == "podium_prediction":
            self.last_question = question
            entry["kind"] = "prediction"
            entry["trace"] = self._trace(turn, [], question, clarified)
            pf = prefill_fn(turn.slots) if prefill_fn else None
            entry["prefill"] = pf
            if pf is not None:
                where = f" at the {pf.context.race_label}" if pf.context.race_label else ""
                entry["text"] = (f"Opening the prediction view for {pf.context.driver}{where}. "
                                 "Values from your message are shown in black, defaults in gray. "
                                 "Change any value, then press Predict.")
                record["prefill"] = {"record": pf.record, "source": pf.source, "no_history": sorted(pf.no_history),
                                     "note": pf.note}
            else:
                entry["text"] = "Opening the prediction view."
        elif turn.status == "ready":
            if clarified and switch:
                earlier, clarified_by = self.last_question, None
            elif clarified:
                earlier, clarified_by = pending_text, text
            else:
                earlier, clarified_by = (self.last_question if turn.followup else None), None
            try:
                retrieval = graph.retrieve(turn.intent, turn.slots, question)
            except Exception as exc:          # Neo4j not running, connection lost, ...
                entry["kind"] = "error"
                entry["text"] = ("The knowledge graph could not be reached, so this question cannot be answered "
                                 "right now. Please check that the Neo4j database is running.")
                record["error"] = f"{type(exc).__name__}: {exc}"[:500]
            else:
                self.last_question = question
                entry["trace"] = self._trace(turn, retrieval.results, question, clarified)
                record["templates"] = [r.to_dict() for r in retrieval.results]
                record["has_data"] = retrieval.has_data
                if not retrieval.has_data:
                    entry["kind"] = "no_data"
                    entry["text"] = retrieval.message
                else:
                    ctx = build_context(question if switch else text, turn.intent, turn.slots.display(),
                                        retrieval.results, earlier_question=earlier, clarified_by=clarified_by)
                    outs = answer_both(client, models, ctx)
                    entry["kind"] = "answer"
                    entry["answers"] = [_answer_view(o) for o in outs]
                    record["context"] = ctx
                    record["answers"] = [turnlog.llm_entry(o) for o in outs]
        record["reply"] = entry["text"] or None          # answered turns: the replies are in "answers"
        record["cache_after"] = self.cache()
        entry["cache"] = record["cache_after"]
        self.messages.append(entry)
        if log:
            entry["log_path"] = turnlog.write(record)
        return entry

    def _trace(self, turn, results, question, clarified):
        return {"intent": turn.intent, "entities": turn.slots.display() if turn.slots else {},
                "question": question, "followup": turn.followup, "clarified": clarified,
                "masked": turn.masked, "notes": list(turn.notes or []),
                "classifier": turn.classification.reason if turn.classification else "",
                "results": [r.to_dict() for r in results]}
