# NewRepo
NewRepo

---

#!/usr/bin/env python3
"""
Trace ICD requirements to SSS requirements using Llama 3.1 in Ollama.

Inputs : ICD.md, SSS.md
         One requirement per line as "ID: text", or a 2-column markdown table (| ID | Text |).
Outputs: link.md   - every ICD -> SSS link the model found (IDs checked against the inputs)
         review.md - ICD reqs with no link, reqs the model skipped, rejected links, unlinked SSS reqs
"""

import json
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

# ------------------------------------------------------------------ settings
ICD_FILE = "ICD.md"
SSS_FILE = "SSS.md"
LINK_FILE = "link.md"
REVIEW_FILE = "review.md"

OLLAMA_URL = "http://localhost:11434"
MODEL = "llama3.1:8b"        # use "llama3.1:70b" if your hardware allows; it links more accurately
NUM_CTX = 32768              # context window requested from Ollama
ICD_BATCH_SIZE = 8           # ICD requirements per request (smaller = more thorough, slower)
SSS_CHUNK_TOKENS = 16000     # max estimated tokens of SSS text per request
TIMEOUT_S = 1800             # seconds to wait for one model response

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

# JSON structure the model is forced to return (Ollama structured output)
SCHEMA = {
    "type": "object",
    "properties": {
        "links": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "icd_req_id": {"type": "string"},
                    "spec_req_id": {"type": "string"},
                    "link_type": {"type": "string",
                                  "enum": ["IMPLEMENTS", "DERIVED", "CONSTRAINS", "VERIFIES"]},
                    "confidence": {"type": "string", "enum": ["HIGH", "MEDIUM", "LOW"]},
                    "explanation": {"type": "string"},
                },
                "required": ["icd_req_id", "spec_req_id", "link_type", "confidence", "explanation"],
            },
        },
        "unlinked_icd_reqs": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["links", "unlinked_icd_reqs"],
}

CONF_RANK = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}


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
                continue  # separator or header row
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


def est_tokens(text: str) -> int:
    return int(len(text) / 3.5) + 1


def chunk_by_tokens(reqs: dict[str, str], max_tokens: int) -> list[dict[str, str]]:
    chunks, cur, size = [], {}, 0
    for rid, text in reqs.items():
        t = est_tokens(f"{rid}: {text}")
        if cur and size + t > max_tokens:
            chunks.append(cur)
            cur, size = {}, 0
        cur[rid] = text
        size += t
    if cur:
        chunks.append(cur)
    return chunks


def check_ollama() -> None:
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=10) as r:
            models = [m["name"] for m in json.loads(r.read())["models"]]
    except (urllib.error.URLError, OSError):
        sys.exit("ERROR: cannot reach Ollama. Start the Ollama app (or run 'ollama serve') and try again.")
    if MODEL not in models:
        sys.exit(f"ERROR: model '{MODEL}' not installed. Run: ollama pull {MODEL}")


def ask_model(icd_batch: dict[str, str], sss_chunk: dict[str, str]) -> dict:
    icd_text = "\n".join(f"{k}: {v}" for k, v in icd_batch.items())
    sss_text = "\n".join(f"{k}: {v}" for k, v in sss_chunk.items())
    user_msg = f"""<ICD_REQUIREMENTS>
{icd_text}
</ICD_REQUIREMENTS>

TARGET SPEC: SSS
<SPEC_REQUIREMENTS>
{sss_text}
</SPEC_REQUIREMENTS>

For each ICD requirement above, list every SSS requirement it links to under "links", following the linking rules.
Put each ICD requirement that has no applicable SSS requirement in "unlinked_icd_reqs".
Every one of these {len(icd_batch)} ICD IDs must appear in "links" or in "unlinked_icd_reqs".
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
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat",
                                 data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
            data = json.loads(r.read().decode("utf-8"))
    except (urllib.error.URLError, OSError) as e:
        print(f"  WARNING: request failed ({e}); skipping this request.")
        return {"links": [], "unlinked_icd_reqs": []}

    used = data.get("prompt_eval_count", 0)
    if used >= NUM_CTX * 0.95:
        print(f"  WARNING: prompt used {used} of {NUM_CTX} tokens; input may have been cut off. "
              f"Lower SSS_CHUNK_TOKENS or ICD_BATCH_SIZE.")
    try:
        return json.loads(data["message"]["content"])
    except (json.JSONDecodeError, KeyError):
        print("  WARNING: model returned invalid JSON; skipping this request.")
        return {"links": [], "unlinked_icd_reqs": []}


def run_pair(icd_batch, sss_chunk, links, rejected) -> set[str]:
    """Run one request, keep valid links, return the ICD IDs the model accounted for."""
    result = ask_model(icd_batch, sss_chunk)
    accounted: set[str] = set()
    for link in result.get("links", []):
        icd_id = str(link.get("icd_req_id", "")).strip()
        sss_id = str(link.get("spec_req_id", "")).strip()
        if icd_id not in icd_batch or sss_id not in sss_chunk:
            rejected.append((icd_id, sss_id, "ID not in the text sent to the model"))
            continue
        accounted.add(icd_id)
        new = {
            "type": str(link.get("link_type", "")).upper(),
            "conf": str(link.get("confidence", "LOW")).upper(),
            "why": " ".join(str(link.get("explanation", "")).split()),
        }
        old = links.get((icd_id, sss_id))
        if old is None or CONF_RANK.get(new["conf"], 0) > CONF_RANK.get(old["conf"], 0):
            links[(icd_id, sss_id)] = new
    unlinked = {str(x).strip() for x in result.get("unlinked_icd_reqs", [])}
    accounted |= unlinked & set(icd_batch)
    return accounted


def md(text: str) -> str:
    """Make text safe for a markdown table cell."""
    return " ".join(str(text).split()).replace("|", "\\|")


# ------------------------------------------------------------------ main
def main() -> None:
    check_ollama()
    icd = load_requirements(ICD_FILE)
    sss = load_requirements(SSS_FILE)
    icd_ids = list(icd)
    sss_chunks = chunk_by_tokens(sss, SSS_CHUNK_TOKENS)
    n_batches = -(-len(icd_ids) // ICD_BATCH_SIZE)
    print(f"Loaded {len(icd)} ICD reqs and {len(sss)} SSS reqs "
          f"({len(sss_chunks)} SSS chunk(s), {n_batches} ICD batch(es))\n")

    links: dict[tuple[str, str], dict] = {}
    rejected: list[tuple[str, str, str]] = []
    skipped: dict[str, list[int]] = {}

    total, step = len(sss_chunks) * n_batches, 0
    for ci, chunk in enumerate(sss_chunks, 1):
        for bi in range(0, len(icd_ids), ICD_BATCH_SIZE):
            step += 1
            batch = {k: icd[k] for k in icd_ids[bi:bi + ICD_BATCH_SIZE]}
            print(f"[{step}/{total}] SSS chunk {ci}, ICD {icd_ids[bi]} .. {list(batch)[-1]}")
            accounted = run_pair(batch, chunk, links, rejected)

            # Retry any ICD requirement the model ignored, one at a time
            for k in (k for k in batch if k not in accounted):
                print(f"  retrying skipped ICD req {k}")
                if k not in run_pair({k: icd[k]}, chunk, links, rejected):
                    skipped.setdefault(k, []).append(ci)

    # ---------- link.md
    icd_pos = {k: i for i, k in enumerate(icd_ids)}
    sss_pos = {k: i for i, k in enumerate(sss)}
    ordered = sorted(links.items(), key=lambda kv: (icd_pos[kv[0][0]], sss_pos[kv[0][1]]))
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    out = [
        "# ICD to SSS Requirements Links", "",
        f"Generated {now} with {MODEL}. {len(ordered)} links. "
        "LLM-generated: every link needs engineer review before it goes into the baseline.", "",
        "| ICD ID | SSS ID | Classification | Confidence | Explanation |",
        "|---|---|---|---|---|",
    ]
    out += [f"| {md(i)} | {md(s)} | {md(v['type'])} | {md(v['conf'])} | {md(v['why'])} |"
            for (i, s), v in ordered]
    Path(LINK_FILE).write_text("\n".join(out) + "\n", encoding="utf-8")

    # ---------- review.md
    linked_icd = {i for i, _ in links}
    linked_sss = {s for _, s in links}
    no_link = [k for k in icd_ids if k not in linked_icd and k not in skipped]

    rv = ["# ICD to SSS Traceability Review", "", f"Generated {now} with {MODEL}.", ""]
    rv += ["## ICD requirements with no SSS link",
           "Confirm each one is truly not applicable to SSS.", "",
           "| ICD ID | Requirement |", "|---|---|"]
    rv += [f"| {md(k)} | {md(icd[k])} |" for k in no_link] or ["| (none) | |"]

    rv += ["", "## ICD requirements the model skipped even after retry",
           "These were never evaluated against the listed SSS chunk(s). Re-run or review manually.", "",
           "| ICD ID | SSS chunk(s) | Requirement |", "|---|---|---|"]
    rv += [f"| {md(k)} | {', '.join(map(str, c))} | {md(icd[k])} |" for k, c in skipped.items()] \
          or ["| (none) | | |"]

    rv += ["", "## Links rejected because an ID did not exist in the input", "",
           "| ICD ID returned | SSS ID returned | Reason |", "|---|---|---|"]
    rv += [f"| {md(i)} | {md(s)} | {md(r)} |" for i, s, r in rejected] or ["| (none) | | |"]

    rv += ["", "## SSS requirements not linked to any ICD requirement",
           "For information: not every SSS requirement needs an ICD parent.", "",
           "| SSS ID | Requirement |", "|---|---|"]
    rv += [f"| {md(k)} | {md(v)} |" for k, v in sss.items() if k not in linked_sss] or ["| (none) | |"]
    Path(REVIEW_FILE).write_text("\n".join(rv) + "\n", encoding="utf-8")

    print(f"\nDone. {len(ordered)} links -> {LINK_FILE}")
    print(f"ICD reqs with no link: {len(no_link)} | skipped by model: {len(skipped)} | "
          f"rejected links: {len(rejected)} -> {REVIEW_FILE}")


if __name__ == "__main__":
    main()
