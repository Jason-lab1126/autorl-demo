"""Run the LLM proposer through the Claude Messages API: one test call, then the Message Batches API.

Runs in the separate LLM venv (no Isaac imports), on the episode summaries written by
``attribution_v7.py --phase summaries``. The API key is read from ~/.config/anthropic_key only when a
phase that calls the API runs; it is never printed or written anywhere.

    env -u PYTHONPATH .venv-llm/bin/python scripts/llm_batch.py --phase test
    env -u PYTHONPATH .venv-llm/bin/python scripts/llm_batch.py --phase submit
    env -u PYTHONPATH .venv-llm/bin/python scripts/llm_batch.py --phase collect   # polls until the batch ends

Model claude-sonnet-5-5, prompt style "neutral", context "both", 3 samples per log (independent requests,
default sampling, i.e. temperature 1.0), no refusal fallback. Costs use the Sonnet 5.5 prices: $2 / $10 per
million input / output tokens, half of that in a batch.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm_attribution as llm  # noqa: E402

parser = argparse.ArgumentParser(description="LLM proposer via the Messages / Batches API.")
parser.add_argument("--phase", required=True, choices=["test", "submit", "collect"])
parser.add_argument("--summaries", default="results/attr/v7_summaries.json")
parser.add_argument("--raw", default="results/attr/v7_llm_raw.jsonl")
parser.add_argument("--proposals", default="results/attr/v7_llm_proposals.json")
parser.add_argument("--state", default="results/attr/v7_batch_state.json")
parser.add_argument("--style", default="neutral")
parser.add_argument("--context", default="both")
parser.add_argument("--samples", type=int, default=3)
parser.add_argument("--key_file", default="~/.config/anthropic_key")
args = parser.parse_args()

PRICE = {"input": 2.0e-6, "output": 10.0e-6}  # claude-sonnet-5-5, standard; batch = 50%


def client():
    import anthropic

    with open(os.path.expanduser(args.key_file)) as f:
        return anthropic.Anthropic(api_key=f.read().strip())


def cost(usage, batch: bool) -> float:
    factor = 0.5 if batch else 1.0
    inp = (usage.input_tokens or 0) + (getattr(usage, "cache_creation_input_tokens", 0) or 0) + (getattr(usage, "cache_read_input_tokens", 0) or 0)
    return factor * (inp * PRICE["input"] + (usage.output_tokens or 0) * PRICE["output"])


def record_of(tag, sample, message, batch: bool) -> tuple[dict, list[dict]]:
    text = next((b.text for b in message.content if b.type == "text"), "")
    rec = {"tag": tag, "sample": sample, "model": llm.PROPOSER_MODEL, "backend": "api_batch" if batch else "api",
           "context": args.context, "prompt_style": args.style, "served_by": [message.model], "stop_reason": message.stop_reason,
           "raw": text, "usage": {"input_tokens": message.usage.input_tokens, "output_tokens": message.usage.output_tokens},
           "cost_usd": cost(message.usage, batch)}
    cands = []
    if message.stop_reason == "end_turn" and text:
        try:
            cands = [{**c, "sample": sample} for c in llm.parse_reply(text)]
        except json.JSONDecodeError as e:
            rec["parse_error"] = str(e)
    rec["valid_candidates"] = len(cands)
    return rec, cands


def requests():
    with open(args.summaries) as f:
        summaries = json.load(f)
    out = []
    for tag, summary in sorted(summaries.items()):
        system, user, schema = llm.build_prompt(summary, args.context, args.style)
        for i in range(args.samples):
            out.append((f"{tag}-s{i}", tag, i, llm.request_params(system, user, schema)))
    return out


def main():
    import anthropic

    if args.phase == "test":
        cid, tag, i, params = requests()[0]
        try:
            message = client().messages.create(**params)
        except anthropic.APIStatusError as e:
            sys.exit(f"[llm_batch] test call failed: HTTP {e.status_code}: {e.message}")
        except anthropic.APIConnectionError as e:
            sys.exit(f"[llm_batch] test call failed: connection error: {e}")
        rec, cands = record_of(tag, i, message, batch=False)
        rec["test_call"] = True
        with open(args.raw, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[llm_batch] test call: model {message.model}, stop {message.stop_reason}, usage in {message.usage.input_tokens}"
              f" / out {message.usage.output_tokens} tokens, cost ${rec['cost_usd']:.4f}, {len(cands)} valid candidates")
        for c in cands:
            changed = {k: c[k] for k in llm.KNOBS if c[k] != llm.KNOBS[k][1]}
            print(f"   {c['kind']}: {changed}")
    elif args.phase == "submit":
        if os.path.isfile(args.state):
            sys.exit(f"[llm_batch] {args.state} exists: a batch was already submitted")
        reqs = requests()
        batch = client().messages.batches.create(requests=[{"custom_id": cid, "params": params} for cid, _, _, params in reqs])
        with open(args.state, "w") as f:
            json.dump({"batch_id": batch.id, "n_requests": len(reqs), "created": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
        print(f"[llm_batch] submitted batch {batch.id} with {len(reqs)} requests, status {batch.processing_status}")
    else:
        with open(args.state) as f:
            state = json.load(f)
        c = client()
        while True:
            batch = c.messages.batches.retrieve(state["batch_id"])
            n = batch.request_counts
            print(f"[llm_batch] {time.strftime('%H:%M:%S')} {batch.processing_status}: processing {n.processing},"
                  f" succeeded {n.succeeded}, errored {n.errored}, expired {n.expired}", flush=True)
            if batch.processing_status == "ended":
                break
            time.sleep(60)
        index = {cid: (tag, i) for cid, tag, i, _ in requests()}
        proposals, total, failed = {}, 0.0, []
        with open(args.raw, "a") as f:
            for result in c.messages.batches.results(state["batch_id"]):
                tag, i = index[result.custom_id]
                if result.result.type == "succeeded":
                    rec, cands = record_of(tag, i, result.result.message, batch=True)
                    total += rec["cost_usd"]
                    proposals.setdefault(f"{tag}|{args.context}", []).extend(cands)
                else:
                    rec = {"tag": tag, "sample": i, "backend": "api_batch", "context": args.context, "prompt_style": args.style,
                           "error": result.result.type, "valid_candidates": 0}
                    failed.append(result.custom_id)
                f.write(json.dumps(rec) + "\n")
        with open(args.proposals, "w") as f:
            json.dump(proposals, f, indent=1)
        print(f"[llm_batch] batch ended: {len(proposals)} logs with proposals, failed requests {failed or 'none'},"
              f" batch cost ${total:.2f}")


if __name__ == "__main__":
    main()
