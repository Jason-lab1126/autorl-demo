"""Send one round of v8 proposer requests (written by llm_iterative.py --phase prepare) through the Claude API.

Runs in the separate LLM venv (no Isaac imports). The API key is read from ~/.config/anthropic_key only when a
phase that calls the API runs; it is never printed or written anywhere.

    env -u PYTHONPATH .venv-llm/bin/python scripts/llm_round_batch.py --exp iter7 --round 1 --phase test
    env -u PYTHONPATH .venv-llm/bin/python scripts/llm_round_batch.py --exp iter7 --round 1 --phase submit
    env -u PYTHONPATH .venv-llm/bin/python scripts/llm_round_batch.py --exp iter7 --round 1 --phase collect

Model claude-sonnet-5-5, default sampling (temperature 1.0; the field is not sent), no refusal fallback, structured
output with the knob set's schema. Costs at Sonnet 5.5 prices ($2 / $10 per million input / output tokens), batch 50%.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llm_knobs import KNOB_SETS  # noqa: E402

parser = argparse.ArgumentParser(description="One round of v8 proposer requests via the Messages / Batches API.")
parser.add_argument("--exp", required=True)
parser.add_argument("--round", type=int, required=True)
parser.add_argument("--phase", required=True, choices=["test", "submit", "collect"])
parser.add_argument("--root", default="results/attr/v8")
parser.add_argument("--key_file", default="~/.config/anthropic_key")
args = parser.parse_args()

PRICE = {"input": 2.0e-6, "output": 10.0e-6}
D = os.path.join(args.root, args.exp)
REQUESTS = os.path.join(D, f"round{args.round}_requests.json")
RAW = os.path.join(D, f"round{args.round}_raw.jsonl")
PROPOSALS = os.path.join(D, f"round{args.round}_proposals.json")
STATE = os.path.join(D, f"round{args.round}_batch_state.json")


def client():
    import anthropic

    with open(os.path.expanduser(args.key_file)) as f:
        return anthropic.Anthropic(api_key=f.read().strip())


def cost(usage, batch: bool) -> float:
    inp = (usage.input_tokens or 0) + (getattr(usage, "cache_creation_input_tokens", 0) or 0) + (getattr(usage, "cache_read_input_tokens", 0) or 0)
    return (0.5 if batch else 1.0) * (inp * PRICE["input"] + (usage.output_tokens or 0) * PRICE["output"])


def record_of(req, message, batch: bool, ks) -> tuple[dict, list[dict]]:
    text = next((b.text for b in message.content if b.type == "text"), "")
    rec = {"exp": args.exp, "round": args.round, "tag": req["tag"], "sample": req["sample"], "backend": "api_batch" if batch else "api",
           "model": req["params"]["model"], "served_by": [message.model], "stop_reason": message.stop_reason, "raw": text,
           "usage": {"input_tokens": message.usage.input_tokens, "output_tokens": message.usage.output_tokens},
           "cost_usd": cost(message.usage, batch)}
    cands = []
    if message.stop_reason == "end_turn" and text:
        try:
            cands = [{**c, "sample": req["sample"]} for c in ks.parse_reply(text)]
        except json.JSONDecodeError as e:
            rec["parse_error"] = str(e)
    rec["valid_candidates"] = len(cands)
    return rec, cands


def main():
    import anthropic

    spec = json.load(open(REQUESTS))
    ks = KNOB_SETS[spec["knobs"]]
    reqs = spec["requests"]
    if args.phase == "test":
        req = reqs[0]
        try:
            message = client().messages.create(**req["params"])
        except anthropic.APIStatusError as e:
            sys.exit(f"[llm_round_batch] test call failed: HTTP {e.status_code}: {e.message}")
        except anthropic.APIConnectionError as e:
            sys.exit(f"[llm_round_batch] test call failed: connection error: {e}")
        rec, cands = record_of(req, message, False, ks)
        rec["test_call"] = True
        with open(RAW, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[llm_round_batch] test call: model {message.model}, stop {message.stop_reason}, tokens in {message.usage.input_tokens}"
              f" / out {message.usage.output_tokens}, cost ${rec['cost_usd']:.4f}, {len(cands)} valid candidates")
        for c in cands:
            print(f"   {c['kind']}: {ks.changed(c)}")
    elif args.phase == "submit":
        if os.path.isfile(STATE):
            sys.exit(f"[llm_round_batch] {STATE} exists: this round was already submitted")
        batch = client().messages.batches.create(requests=[{"custom_id": r["custom_id"], "params": r["params"]} for r in reqs])
        with open(STATE, "w") as f:
            json.dump({"batch_id": batch.id, "n_requests": len(reqs), "created": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
        print(f"[llm_round_batch] {args.exp} round {args.round}: submitted batch {batch.id} with {len(reqs)} requests")
    else:
        state = json.load(open(STATE))
        c = client()
        while True:
            batch = c.messages.batches.retrieve(state["batch_id"])
            n = batch.request_counts
            print(f"[llm_round_batch] {time.strftime('%H:%M:%S')} {batch.processing_status}: processing {n.processing},"
                  f" succeeded {n.succeeded}, errored {n.errored}, expired {n.expired}", flush=True)
            if batch.processing_status == "ended":
                break
            time.sleep(60)
        index = {r["custom_id"]: r for r in reqs}
        proposals, total, failed = {}, 0.0, []
        with open(RAW, "a") as f:
            for result in c.messages.batches.results(state["batch_id"]):
                req = index[result.custom_id]
                if result.result.type == "succeeded":
                    rec, cands = record_of(req, result.result.message, True, ks)
                    total += rec["cost_usd"]
                    proposals.setdefault(req["tag"], []).extend(cands)
                else:
                    rec = {"exp": args.exp, "round": args.round, "tag": req["tag"], "sample": req["sample"],
                           "backend": "api_batch", "error": result.result.type, "valid_candidates": 0}
                    failed.append(result.custom_id)
                f.write(json.dumps(rec) + "\n")
        with open(PROPOSALS, "w") as f:
            json.dump(proposals, f, indent=1)
        print(f"[llm_round_batch] {args.exp} round {args.round} ended: {len(proposals)} logs with proposals,"
              f" failed {failed or 'none'}, cost ${total:.2f}")


if __name__ == "__main__":
    main()
