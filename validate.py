"""
Validation script — run after pipeline.py to verify all artifacts meet spec.
Usage: python validate.py
"""

import json
import os
import sys

ARTIFACTS_DIR = "artifacts"
QUERIES_FILE  = "queries.json"

errors   = []
warnings = []

def err(msg):  errors.append(f"  ✗ {msg}")
def ok(msg):   print(f"  ✓ {msg}")

print("\n=== RAG Pipeline Validator ===\n")

# ── 1. Required files exist ────────────────────────────────────────────────────
print("[1] Checking required files exist...")
required = ["chunks.json", "retrieval.json", "answers.json", "eval.json"]
for fname in required:
    path = os.path.join(ARTIFACTS_DIR, fname)
    if os.path.exists(path):
        ok(f"{path} exists")
    else:
        err(f"{path} MISSING")

# ── 2. Valid JSON ──────────────────────────────────────────────────────────────
print("\n[2] Checking JSON validity...")
data = {}
for fname in required:
    path = os.path.join(ARTIFACTS_DIR, fname)
    try:
        with open(path) as f:
            data[fname] = json.load(f)
        ok(f"{fname} is valid JSON")
    except Exception as e:
        err(f"{fname} invalid JSON: {e}")

# ── 3. Load queries ────────────────────────────────────────────────────────────
print("\n[3] Checking all queries processed...")
with open(QUERIES_FILE) as f:
    queries = json.load(f)
query_ids = {q["query_id"] for q in queries}

# Check retrieval
if "retrieval.json" in data:
    ret_ids = {r["query_id"] for r in data["retrieval.json"]}
    missing = query_ids - ret_ids
    if not missing:
        ok("All queries have retrieval results")
    else:
        err(f"Missing retrieval for: {missing}")

# Check answers
if "answers.json" in data:
    ans_ids = {a["query_id"] for a in data["answers.json"]}
    missing = query_ids - ans_ids
    if not missing:
        ok("All queries have answers")
    else:
        err(f"Missing answers for: {missing}")

# ── 4. At least top-3 chunks per query ────────────────────────────────────────
print("\n[4] Checking top-3 chunks per query...")
if "retrieval.json" in data:
    for r in data["retrieval.json"]:
        n = len(r.get("top_k", []))
        if n >= 3:
            ok(f"{r['query_id']}: {n} chunks retrieved")
        else:
            err(f"{r['query_id']}: only {n} chunks (need ≥3)")

# ── 5. Retrieval scores are numeric ───────────────────────────────────────────
print("\n[5] Checking retrieval scores are numeric...")
if "retrieval.json" in data:
    for r in data["retrieval.json"]:
        for item in r.get("top_k", []):
            if not isinstance(item.get("score"), (int, float)):
                err(f"{r['query_id']} rank {item['rank']}: score not numeric")
    ok("All scores are numeric")

# ── 6. Answer labels use controlled vocabulary ────────────────────────────────
print("\n[6] Checking answer labels...")
ALLOWED_LABELS = {"grounded_answer", "insufficient_context", "conflicting_context"}
if "answers.json" in data:
    for a in data["answers.json"]:
        label = a.get("answer_label")
        if label in ALLOWED_LABELS:
            ok(f"{a['query_id']}: label '{label}' is valid")
        else:
            err(f"{a['query_id']}: invalid label '{label}'")

# ── 7. Grounded answers have citations ────────────────────────────────────────
print("\n[7] Checking grounded answers include citations...")
if "answers.json" in data:
    for a in data["answers.json"]:
        if a.get("answer_label") == "grounded_answer":
            if a.get("citations"):
                ok(f"{a['query_id']}: has {len(a['citations'])} citation(s)")
            else:
                err(f"{a['query_id']}: grounded_answer has no citations!")

# ── 8. Citations refer only to retrieved chunks ────────────────────────────────
print("\n[8] Checking citations refer to retrieved chunks only...")
if "retrieval.json" in data and "answers.json" in data:
    retrieved_map = {
        r["query_id"]: {item["chunk_id"] for item in r["top_k"]}
        for r in data["retrieval.json"]
    }
    for a in data["answers.json"]:
        qid = a["query_id"]
        for cid in a.get("used_chunk_ids", []):
            if cid in retrieved_map.get(qid, set()):
                ok(f"{qid}: chunk_id '{cid}' is in retrieval")
            else:
                err(f"{qid}: chunk_id '{cid}' NOT in retrieval")

# ── 9. Eval statuses use controlled vocabulary ────────────────────────────────
print("\n[9] Checking evaluation statuses...")
ALLOWED_STATUSES = {"hit", "partial_hit", "miss"}
if "eval.json" in data:
    for rec in data["eval.json"].get("per_query", []):
        status = rec.get("retrieval_status")
        if status in ALLOWED_STATUSES:
            ok(f"{rec['query_id']}: status '{status}' is valid")
        else:
            err(f"{rec['query_id']}: invalid status '{status}'")

# ── 10. Aggregate summary present ─────────────────────────────────────────────
print("\n[10] Checking aggregate summary...")
if "eval.json" in data:
    summary = data["eval.json"].get("summary", {})
    required_keys = {"top3_hit_rate", "total_queries", "hits", "partial_hits", "misses"}
    missing_keys  = required_keys - set(summary.keys())
    if not missing_keys:
        ok(f"Summary present: {summary}")
    else:
        err(f"Summary missing keys: {missing_keys}")

# ── Final report ───────────────────────────────────────────────────────────────
print("\n=== Validation Report ===")
if errors:
    print(f"\n❌ {len(errors)} error(s) found:")
    for e in errors:
        print(e)
    sys.exit(1)
else:
    print("✅ All checks passed!")
    sys.exit(0)