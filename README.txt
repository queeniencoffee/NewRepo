#!/usr/bin/env python3
"""
Fast ICD -> SSS traceability with Llama 3.1 in Ollama.

Speed-up: instead of sending the whole SSS with every request, each ICD requirement is
compared only with its most similar SSS requirements (found with an embedding model plus
keyword overlap). Each request is small, so it takes seconds instead of minutes.

Inputs : ICD.md, SSS.md  ("ID: text" lines or a 2-column markdown table)
Outputs: link.md, review.md
Resume : finished ICD requirements are saved in progress.jsonl; re-running skips them.
         Delete progress.jsonl if you change SSS.md, the prompt, or the model.
"""

import json
import math
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

try:
    import numpy as np
except ImportError:
    sys.exit("ERROR: numpy is missing. Run: py -m pip install numpy")

# ------------------------------------------------------------------ settings
ICD_FILE = "ICD.md"
SSS_FILE = "SSS.md"
LINK_FILE = "link.md"
REVIEW_FILE = "review.md"
PROGRESS_FILE = "progress.jsonl"

OLLAMA_URL = "http://localhost:11434"
MODEL = "llama3.1:8b"
EMBED_MODEL = "nomic-embed-text"

TOP_K_EMBED = 15      # most similar SSS reqs by meaning, per ICD req
TOP_K_KEYWORD = 10    # extra SSS reqs by shared technical terms (catches what embeddings miss)
NUM_CTX = 8192        # small prompts now, so a small context window is enough (and faster)
WORKERS = 2           # parallel requests; set to 1 if your GPU memory is tight
MAX_ICD = None        # e.g. 16 for a quick test run; None = all ICD requirements
TIMEOUT_S = 900

SYSTEM_PROMPT = """You are a spacecraft systems engineer performing requirements traceability between an Interface Control Document (ICD) and Level 4 (L4) unit specifications.

YOUR TASK
For each ICD requirement provided, identify every L4 unit spec requirement that implements, satisfies, constrains, or verifies it. Create a link only when there is a real technical relationship.

THE UNIT SPECS AND THEIR SCOPE
- SSS: communications security, including encryption/decryption, crypto unit interfaces, key loading and management, zeroization, red/black separation, crypto alarms and bypass.

LINKING RULES
1. Use only requirement IDs that appear exactly in the provided text. Never invent, guess, renumber, or reformat an ID.
2. One ICD requirement may link to zero, one, or many spec requirements, across one or more specs.
3. Link only when the spec requirement addresses the same interface parameter, signal, message, protocol, timing, power, data, security, mechanical, or thermal characteristic as the ICD requirement.
4. Sharing keywords alone is not a link. The spec requirement must implement or constrain what the ICD requirement specifies.
5. If no spec requirement applies, report the ICD requirement as UNLINKED. An empty result is acceptable and expected for many pairs.
6. Classify each link with exactly one type:
   - IMPLEMENTS: the spec requirement directly satisfies the ICD requirement.
   - DERIVED: the spec requirement is a lower-level consequence of the ICD requirement.
   - CONSTRAINS: the ICD requirement limits values or behavior in the spec requirement.
   - VERIFIES: the spec requirement defines a test or verification for the ICD item.
7. Give a confidence rating: HIGH (same parameter or value), MEDIUM (same function, different detail level), LOW (plausible but needs engineer review).
8. Quote short evidence from both requirements (under 20 words each) showing why they link.
9. Do not summarize, explain your process, or add commentary. Output only the format requested."""

SCHEMA = {
    "type": "object",
    "properties": {
        "links": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "spec_req_id": {"type": "string"},
                    "link_type": {"type": "string",
                                  "enum": ["IMPLEMENTS", "DERIVED", "CONSTRAINS", "VERIFIES"]},
                    "confidence": {"type": "string", "enum": ["HIGH", "MEDIUM", "LOW"]},
                    "explanation": {"type": "string"},
                },
                "required": ["spec_req_id", "link_type", "confidence", "explanation"],
            },
        }
    },
    "required": ["links"],
}

CONF_RANK = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}
STOP = {"the", "and", "shall", "for", "with", "from", "that", "this", "are", "all", "any", "each",
        "per", "not", "than", "when", "which", "will", "its", "into", "only", "such", "have", "has",
        "been", "being", "used", "use", "must", "may", "can", "between", "within", "via"}


# ------------------------------------------------------------------ helpers
def load_requirements(path: str) -> dict[str, str]:
    """Read requirements from 'ID: text' lines or a markdown table. Returns {ID: text} in file order."""
    if not Path(path).exists():
        sys.exit(f"ERROR: {path} not found in {Path.cwd()}")
    reqs: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("|"):
            cells = [c.strip().replace("\\|", "|")
                     for c in re.split(r"(?<!\\)\|", line.strip("|"))]
            if len(cells) < 2 or set(cells[0]) <= set("-: ") or cells[0].lower() == "id":
                continue
            rid, text = cells[0], " ".join(cells[1:]).strip()
        else:
            m = re.match(r"^(?:[-*]\s+)?([^\s:|]+)\s*:\s*(.+)$", line)
            if not m:
                continue
            rid, text = m.group(1), m.group(2).strip()
        if rid in reqs:
            print(f"WARNING: duplicate ID {rid} in {path}; keeping the first one")
            continue
        reqs[rid] = text
    if not reqs:
        sys.exit(f"ERROR: no requirements found in {path}. Expected 'ID: text' lines or a markdown table.")
    return reqs


def post(path: str, body: dict) -> dict:
    req = urllib.request.Request(f"{OLLAMA_URL}{path}",
                                 data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        return json.loads(r.read().decode("utf-8"))


def check_ollama() -> None:
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=10) as r:
            names = {m["name"] for m in json.loads(r.read())["models"]}
    except (urllib.error.URLError, OSError):
        sys.exit("ERROR: cannot reach Ollama. Start the Ollama app and try again.")
    for m in (MODEL, EMBED_MODEL):
        if m not in names and f"{m}:latest" not in names:
            sys.exit(f"ERROR: model '{m}' not installed. Run: ollama pull {m}")


def embed(texts: list[str], prefix: str) -> "np.ndarray":
    vecs = []
    for i in range(0, len(texts), 64):
        out = post("/api/embed", {"model": EMBED_MODEL,
                                  "input": [prefix + t for t in texts[i:i + 64]]})
        vecs.extend(out["embeddings"])
    m = np.array(vecs, dtype=np.float32)
    return m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-9)


def terms(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+(?:[-_./][a-z0-9]+)*", text.lower())
    return {w for w in words if len(w) > 2 and w not in STOP}


def build_candidates(icd: dict, todo: list[str], sss: dict) -> dict[str, list[str]]:
    sss_ids = list(sss)
    print(f"Embedding {len(sss_ids)} SSS requirements...")
    sss_vecs = embed([sss[k] for k in sss_ids], "search_document: ")
    print(f"Embedding {len(todo)} ICD requirements...")
    icd_vecs = embed([icd[k] for k in todo], "search_query: ")
    sims = icd_vecs @ sss_vecs.T

    index: dict[str, list[int]] = {}
    for j, k in enumerate(sss_ids):
        for w in terms(sss[k]):
            index.setdefault(w, []).append(j)
    n = len(sss_ids)
    idf = {w: math.log((n + 1) / (len(js) + 1)) for w, js in index.items()}

    cands = {}
    for i, icd_id in enumerate(todo):
        top = [int(j) for j in np.argsort(-sims[i])[:TOP_K_EMBED]]
        kw: Counter = Counter()
        for w in terms(icd[icd_id]):
            for j in index.get(w, ()):
                kw[j] += idf[w]
        for j, _ in kw.most_common(TOP_K_KEYWORD + TOP_K_EMBED):
            if len(top) >= TOP_K_EMBED + TOP_K_KEYWORD:
                break
            if j not in top:
                top.append(j)
        cands[icd_id] = [sss_ids[j] for j in top]
    return cands


def ask_model(icd_id: str, icd_text: str, cand: dict[str, str]) -> dict:
    spec_text = "\n".join(f"{k}: {v}" for k, v in cand.items())
    user_msg = f"""<ICD_REQUIREMENT>
{icd_id}: {icd_text}
</ICD_REQUIREMENT>

TARGET SPEC: SSS
These are the SSS requirements most likely to be related. Many of them may not apply.
<SPEC_REQUIREMENTS>
{spec_text}
</SPEC_REQUIREMENTS>

List every SSS requirement above that links to the ICD requirement, following the linking rules.
If none apply, return an empty "links" list.
In "explanation", give one or two sentences on why they link, including short quotes (under 20 words) from both requirements.
Return JSON only."""
    body = {
        "model": MODEL,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": user_msg}],
        "stream": False,
        "format": SCHEMA,
        "options": {"temperature": 0, "num_ctx": NUM_CTX},
    }
    return json.loads(post("/api/chat", body)["message"]["content"])


def process(icd_id: str, icd_text: str, cand_ids: list[str], sss: dict):
    cand = {k: sss[k] for k in cand_ids}
    start = time.time()
    err = ""
    for _ in range(2):  # one automatic retry
        try:
            result = ask_model(icd_id, icd_text, cand)
            break
        except (urllib.error.URLError, OSError, json.JSONDecodeError, KeyError) as e:
            err = str(e)
    else:
        return None, err

    best: dict[str, dict] = {}
    rejected: list[str] = []
    for link in result.get("links", []):
        sid = str(link.get("spec_req_id", "")).strip()
        if sid not in cand:
            rejected.append(sid)
            continue
        rec = {"sss_id": sid,
               "type": str(link.get("link_type", "")).upper(),
               "conf": str(link.get("confidence", "LOW")).upper(),
               "why": " ".join(str(link.get("explanation", "")).split())}
        if sid not in best or CONF_RANK.get(rec["conf"], 0) > CONF_RANK.get(best[sid]["conf"], 0):
            best[sid] = rec
    return {"icd_id": icd_id, "text": icd_text, "links": list(best.values()),
            "rejected": rejected, "seconds": round(time.time() - start)}, ""


def load_progress(icd: dict) -> dict:
    done = {}
    p = Path(PROGRESS_FILE)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            k = rec.get("icd_id")
            if k in icd and rec.get("text") == icd[k]:  # skip if the ICD text has changed
                done[k] = rec
    return done


def fmt(seconds: float) -> str:
    m = int(seconds // 60)
    return f"{m // 60}h{m % 60:02d}m" if m >= 60 else f"{m}m"


def md(text: str) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def write_outputs(icd_ids, icd, sss, done, failed) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    sss_pos = {k: i for i, k in enumerate(sss)}
    rows = []
    for k in icd_ids:
        if k in done:
            for l in sorted(done[k]["links"], key=lambda x: sss_pos.get(x["sss_id"], 0)):
                rows.append(f"| {md(k)} | {md(l['sss_id'])} | {md(l['type'])} | "
                            f"{md(l['conf'])} | {md(l['why'])} |")
    Path(LINK_FILE).write_text("\n".join([
        "# ICD to SSS Requirements Links", "",
        f"Generated {now} with {MODEL}. {len(rows)} links. "
        "LLM-generated: every link needs engineer review before it goes into the baseline.", "",
        "| ICD ID | SSS ID | Classification | Confidence | Explanation |",
        "|---|---|---|---|---|", *rows]) + "\n", encoding="utf-8")

    linked_sss = {l["sss_id"] for k in icd_ids if k in done for l in done[k]["links"]}
    no_link = [k for k in icd_ids if k in done and not done[k]["links"]]
    not_done = [k for k in icd_ids if k not in done]
    rejected = [(k, r) for k in icd_ids if k in done for r in done[k].get("rejected", [])]

    rv = ["# ICD to SSS Traceability Review", "",
          f"Generated {now} with {MODEL}. Each ICD requirement was compared with up to "
          f"{TOP_K_EMBED + TOP_K_KEYWORD} candidate SSS requirements chosen by similarity. "
          "A link to an SSS requirement outside that candidate set would be missed, so spot-check this list.", "",
          "## ICD requirements with no SSS link", "Confirm each one is truly not applicable to SSS.", "",
          "| ICD ID | Requirement |", "|---|---|"]
    rv += [f"| {md(k)} | {md(icd[k])} |" for k in no_link] or ["| (none) | |"]
    rv += ["", "## ICD requirements not processed", "Failed or not reached yet. Run the script again to continue.", "",
           "| ICD ID | Reason | Requirement |", "|---|---|---|"]
    rv += [f"| {md(k)} | {md(failed.get(k, 'not reached'))} | {md(icd[k])} |" for k in not_done] \
          or ["| (none) | | |"]
    rv += ["", "## Links rejected because the SSS ID was not in the candidates sent", "",
           "| ICD ID | SSS ID returned |", "|---|---|"]
    rv += [f"| {md(k)} | {md(r)} |" for k, r in rejected] or ["| (none) | |"]
    rv += ["", "## SSS requirements not linked to any ICD requirement",
           "For information only; meaningful once all ICD requirements are processed.", "",
           "| SSS ID | Requirement |", "|---|---|"]
    rv += [f"| {md(k)} | {md(v)} |" for k, v in sss.items() if k not in linked_sss] or ["| (none) | |"]
    Path(REVIEW_FILE).write_text("\n".join(rv) + "\n", encoding="utf-8")

    print(f"\n{len(rows)} links -> {LINK_FILE}")
    print(f"No link: {len(no_link)} | not processed: {len(not_done)} | "
          f"rejected IDs: {len(rejected)} -> {REVIEW_FILE}")


# ------------------------------------------------------------------ main
def main() -> None:
    check_ollama()
    icd = load_requirements(ICD_FILE)
    sss = load_requirements(SSS_FILE)
    icd_ids = list(icd)[:MAX_ICD] if MAX_ICD else list(icd)

    done = load_progress(icd)
    todo = [k for k in icd_ids if k not in done]
    print(f"{len(icd_ids)} ICD reqs, {len(sss)} SSS reqs. "
          f"{len(icd_ids) - len(todo)} already done, {len(todo)} to go.\n")

    failed: dict[str, str] = {}
    if todo:
        cands = build_candidates(icd, todo, sss)
        print(f"\nLinking with {MODEL} ({WORKERS} worker(s)). Press Ctrl+C to stop; progress is saved.\n")
        start, count = time.time(), 0
        pool = ThreadPoolExecutor(max_workers=WORKERS)
        try:
            with open(PROGRESS_FILE, "a", encoding="utf-8") as prog:
                futures = {pool.submit(process, k, icd[k], cands[k], sss): k for k in todo}
                for fut in as_completed(futures):
                    k = futures[fut]
                    rec, err = fut.result()
                    count += 1
                    if rec is None:
                        failed[k] = err
                        msg = f"FAILED ({err})"
                    else:
                        done[k] = rec
                        prog.write(json.dumps(rec) + "\n")
                        prog.flush()
                        msg = f"{len(rec['links'])} link(s), {rec['seconds']}s"
                    eta = (time.time() - start) / count * (len(todo) - count)
                    print(f"[{count}/{len(todo)}] {k}: {msg} | about {fmt(eta)} left", flush=True)
            pool.shutdown()
        except KeyboardInterrupt:
            print("\nStopping (finishing requests already in progress)... "
                  "Run the script again to continue where it left off.")
            pool.shutdown(wait=False, cancel_futures=True)

    write_outputs(icd_ids, icd, sss, done, failed)


if __name__ == "__main__":
    main()
