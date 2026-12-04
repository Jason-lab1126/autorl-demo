"""Fill PROGRESS.md's v7 block from results/attr/attribution_v7.md, then commit and push the v7 results.

Run by tmux `attr_v7_post` once the `attr_v7` pipeline has finished. Stages only the v7 files and PROGRESS.md, and
refuses to commit if the staged diff contains anything that looks like an Anthropic API key.
"""

import os
import re
import subprocess
import sys

ROOT = os.path.expanduser("~/autorl-demo")
REPORT = os.path.join(ROOT, "results/attr/attribution_v7.md")
PROGRESS = os.path.join(ROOT, "PROGRESS.md")
FILES = ["PROGRESS.md", "results/attr/attribution_v7.md", "results/attr/v7_random_proposals.json",
         "results/attr/v7_llm_raw.jsonl", "results/attr/v7_llm_proposals.json"]


def section(text: str, heading: str) -> list[str]:
    lines = text.splitlines()
    start = next((i for i, l in enumerate(lines) if l.startswith(heading)), None)
    if start is None:
        return []
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return lines[start:end]


def git(*cmd, check=True):
    return subprocess.run(["git", *cmd], cwd=ROOT, check=check, capture_output=True, text=True)


def main():
    if not os.path.isfile(REPORT):
        sys.exit("[progress_update_v7] attribution_v7.md missing: the pipeline did not produce a report")
    text = open(REPORT).read()
    results = [l for l in section(text, "## 1. Results on the flagged logs") if l.startswith("|")][:9]
    comps = [l for l in section(text, "## Paired comparisons") if l.startswith("|") and ("random search" in l or "comparison" in l or "---" in l)]
    block = ["<!-- v7-results-start -->", "### v7 results (filled in automatically from `attribution_v7.md`)", ""]
    block += results + [""] + (["Paired comparisons involving random search (Holm over the whole report):", ""] + comps if comps else [])
    block += ["", "See `results/attr/attribution_v7.md` for per-setting results, theta estimates and all comparisons.",
              "<!-- v7-results-end -->"]
    progress = open(PROGRESS).read()
    progress = re.sub(r"<!-- v7-results-start -->.*?<!-- v7-results-end -->", "\n".join(block), progress, flags=re.S)
    progress = progress.replace("- **v7** (`attribution_v7.md`, in progress)", "- **v7** (`attribution_v7.md`)")
    progress = progress.replace("Results below once the replays have run.", "Results below.")
    progress = re.sub(r"## Running now\n.*?\n## TODO", "## Running now\n\nNothing: the v7 pipeline finished and its results are committed.\n\n## TODO",
                      progress, flags=re.S)
    with open(PROGRESS, "w") as f:
        f.write(progress)

    present = [p for p in FILES if os.path.exists(os.path.join(ROOT, p))]
    git("add", *present)
    diff = git("diff", "--cached").stdout
    if re.search(r"sk-ant-[A-Za-z0-9_\-]{10,}", diff):
        git("reset", "-q", *present)
        sys.exit("[progress_update_v7] staged diff looks like it contains an API key; nothing committed")
    if not git("diff", "--cached", "--name-only").stdout.strip():
        sys.exit("[progress_update_v7] nothing to commit")
    git("commit", "-q", "-m", "Attribution v7 results: neutral-prompt LLM proposals vs random search\n\n"
        "Filled in automatically by scripts/progress_update_v7.py after the attr_v7 pipeline finished;\n"
        "see results/attr/attribution_v7.md.")
    push = git("push", "origin", "attribution", check=False)
    print(f"[progress_update_v7] committed {present}; push exit {push.returncode}: {push.stderr.strip()[-300:]}")


if __name__ == "__main__":
    main()
