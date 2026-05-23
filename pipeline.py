"""
=============================================================================
MINI-RAG PIPELINE
=============================================================================
RAG = Retrieval-Augmented Generation.
The idea: instead of asking an LLM to answer from memory (which can be wrong),
we first RETRIEVE relevant text from our own documents, then ask the LLM to
answer using ONLY that retrieved text. This keeps answers grounded and accurate.

PIPELINE STAGES (enforced in order):
  INIT
  -> DOCUMENTS_LOADED       (read .txt files from kb/)
  -> DOCUMENTS_CHUNKED      (split documents into small pieces)
  -> INDEX_BUILT            (build a searchable index of chunks)
  -> RETRIEVAL_COMPLETE     (find best chunks for each question)
  -> ANSWERS_GENERATED      (ask Gemini to answer using only those chunks)
  -> EVALUATION_COMPLETE    (check if retrieval found the right documents)
  -> VALIDATION_COMPLETE    (verify citations are legitimate)
  -> RESULTS_FINALISED      (all artifacts saved)
=============================================================================
"""

import os
import re
import json
import time
import glob
import hashlib
import datetime
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai

# =============================================================================
# CONFIGURATION
# Replace GEMINI_API_KEY with your actual key from:
# https://aistudio.google.com/apikey  -> "Create API key in new project"
# =============================================================================
GEMINI_API_KEY = "AIzaSyDUtHFhWZJobi8fnhwN_ICJvx69YnTUKNI"   # <-- paste your new project key here

KB_DIR        = "kb"               # folder with .txt knowledge base files
QUERIES_FILE  = "queries.json"     # questions + ground truth
ARTIFACTS_DIR = "artifacts"        # all output files go here
LLM_LOG_FILE  = "llm_calls.jsonl"  # one log line per LLM call
TOP_K         = 3                  # how many chunks to retrieve per question
MODEL_NAME    = "gemini-2.0-flash-lite"   # model to use for answer generation

# Controlled vocabularies — ONLY these values are allowed in outputs
ALLOWED_ANSWER_LABELS      = {"grounded_answer", "insufficient_context", "conflicting_context"}
ALLOWED_RETRIEVAL_STATUSES = {"hit", "partial_hit", "miss"}

# =============================================================================
# SETUP
# =============================================================================
os.makedirs(ARTIFACTS_DIR, exist_ok=True)   # create artifacts/ if not exists
client = genai.Client(api_key=GEMINI_API_KEY)  # new google-genai SDK client

# Stage tracker
stage = "INIT"
def advance(next_stage):
    global stage
    stage = next_stage
    print(f"[STAGE] {stage}")


# =============================================================================
# STAGE 1: LOAD DOCUMENTS
# =============================================================================
# WHY: Read all .txt files from kb/ and parse Title/Section headers.
#      We use glob("*.txt") so the pipeline works even if filenames change.
#      Each file becomes one document dict with title, section, and body.
# =============================================================================
advance("DOCUMENTS_LOADED")

def load_documents(kb_dir):
    """
    Read every .txt file in kb/ and extract:
      - title:   from the "Title: ..." line
      - section: from the "Section: ..." line
      - body:    all remaining non-empty lines
    Returns a list of document dicts.
    """
    docs = []
    for filepath in sorted(glob.glob(os.path.join(kb_dir, "*.txt"))):
        with open(filepath, "r", encoding="utf-8") as f:
            raw = f.read()

        title, section = "", ""
        body_lines = []

        for line in raw.strip().splitlines():
            if line.startswith("Title:"):
                title = line.replace("Title:", "").strip()
            elif line.startswith("Section:"):
                section = line.replace("Section:", "").strip()
            elif line.strip():
                body_lines.append(line.strip())

        body = "\n".join(body_lines)
        docs.append({
            "filepath": filepath,
            "title":    title,
            "section":  section,
            "body":     body
        })
        print(f"  Loaded: {filepath} | Title: {title}")

    return docs

documents = load_documents(KB_DIR)


# =============================================================================
# STAGE 2: CHUNKING
# =============================================================================
# WHY: A full document is too broad to match one specific question.
#      Breaking into small chunks lets us retrieve just the relevant sentence.
#
# Strategy A — Sentence chunking (PRIMARY):
#   Each sentence = one chunk. Very precise for single-fact questions.
#   Con: loses surrounding context.
#
# Strategy B — Paragraph chunking (for comparison):
#   Each paragraph = one chunk. More context per chunk.
#   Con: one irrelevant sentence can lower the relevance score.
# =============================================================================
advance("DOCUMENTS_CHUNKED")

def chunk_by_sentence(docs):
    """
    Split each document body into individual sentences.
    Splits on . ! or ? followed by whitespace.
    chunk_id format: doc_title_lowercase§chunk_N
    """
    chunks = []
    for doc in docs:
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', doc["body"]) if s.strip()]
        char_pos = 0
        for i, sent in enumerate(sentences):
            start = doc["body"].find(sent, char_pos)
            end   = start + len(sent)
            chunk_id = f"{doc['title'].lower().replace(' ', '_')}§chunk_{i+1}"
            chunks.append({
                "chunk_id":   chunk_id,
                "doc_title":  doc["title"],
                "section":    doc["section"],
                "text":       sent,
                "start_char": start,
                "end_char":   end
            })
            char_pos = end
    return chunks

def chunk_by_paragraph(docs):
    """
    Split each document body into paragraphs (split on blank lines).
    chunk_id format: doc_title_lowercase§para_N
    """
    chunks = []
    for doc in docs:
        paragraphs = [p.strip() for p in re.split(r'\n\n+', doc["body"]) if p.strip()]
        char_pos = 0
        for i, para in enumerate(paragraphs):
            start = doc["body"].find(para, char_pos)
            end   = start + len(para)
            chunk_id = f"{doc['title'].lower().replace(' ', '_')}§para_{i+1}"
            chunks.append({
                "chunk_id":   chunk_id,
                "doc_title":  doc["title"],
                "section":    doc["section"],
                "text":       para,
                "start_char": start,
                "end_char":   end
            })
            char_pos = end
    return chunks

# Primary strategy = sentence chunking
chunks = chunk_by_sentence(documents)
print(f"  Created {len(chunks)} sentence-level chunks")

with open(os.path.join(ARTIFACTS_DIR, "chunks.json"), "w") as f:
    json.dump(chunks, f, indent=2)


# =============================================================================
# STAGE 3: BUILD INDEX
# =============================================================================
# WHY: We need a way to find which chunks are most relevant to a question.
#      TF-IDF (Term Frequency - Inverse Document Frequency):
#        TF  = how often a word appears in a chunk
#        IDF = penalises words that appear in ALL chunks ("the", "is", etc.)
#      ngram_range=(1,2) also considers two-word phrases like "bank withdrawal"
#      Result: a matrix where rows=chunks, cols=words, values=TF-IDF scores
# =============================================================================
advance("INDEX_BUILT")

def build_tfidf_index(chunks):
    """Build TF-IDF matrix from all chunk texts."""
    texts      = [c["text"] for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix     = vectorizer.fit_transform(texts)
    return vectorizer, matrix

vectorizer, tfidf_matrix = build_tfidf_index(chunks)
print(f"  TF-IDF index built: {tfidf_matrix.shape[0]} chunks × {tfidf_matrix.shape[1]} terms")


# =============================================================================
# STAGE 4: RETRIEVAL
# =============================================================================
# WHY: For each question, find the most relevant chunks using cosine similarity.
#      1. Convert question to TF-IDF vector (same word space as chunks)
#      2. Compute cosine similarity between question and every chunk
#      3. Cosine similarity = angle between vectors (1.0 = identical, 0 = nothing in common)
#      4. Return top-K chunks ranked by score
# =============================================================================
advance("RETRIEVAL_COMPLETE")

def retrieve(question, vectorizer, tfidf_matrix, chunks, top_k=TOP_K):
    """Find top_k most relevant chunks for a question."""
    q_vec       = vectorizer.transform([question])
    scores      = cosine_similarity(q_vec, tfidf_matrix)[0]
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for rank, idx in enumerate(top_indices, 1):
        results.append({
            "rank":       rank,
            "chunk_id":   chunks[idx]["chunk_id"],
            "doc_title":  chunks[idx]["doc_title"],
            "score":      float(round(scores[idx], 6)),
            "chunk_text": chunks[idx]["text"]
        })
    return results

with open(QUERIES_FILE, "r") as f:
    queries = json.load(f)

retrieval_results = []
for q in queries:
    top_k_chunks = retrieve(q["question"], vectorizer, tfidf_matrix, chunks)
    retrieval_results.append({
        "query_id": q["query_id"],
        "question": q["question"],
        "top_k":    top_k_chunks
    })
    print(f"  [{q['query_id']}] Top doc: {top_k_chunks[0]['doc_title']} (score {top_k_chunks[0]['score']})")

with open(os.path.join(ARTIFACTS_DIR, "retrieval.json"), "w") as f:
    json.dump(retrieval_results, f, indent=2)


# =============================================================================
# STAGE 5: ANSWER GENERATION (Gemini LLM)
# =============================================================================
# WHY: We have the right chunks — now generate a natural language answer.
#      The LLM must answer ONLY from retrieved chunks (no outside knowledge).
#      Every fact must have a citation. If context is insufficient, say so.
#
# RETRY LOGIC:
#   Free tier has rate limits (~15 requests/minute, ~1500/day).
#   If we hit a 429 error, we wait the suggested time then retry up to 3 times.
#   This handles temporary rate limiting without crashing the pipeline.
#
# LLM LOGGING:
#   Every call is logged to llm_calls.jsonl with timestamp + prompt hash.
# =============================================================================
advance("ANSWERS_GENERATED")

def log_llm_call(stage_name, query_id, prompt, output_artifact):
    """Log one record to llm_calls.jsonl for each LLM call made."""
    record = {
        "stage":           stage_name,
        "query_id":        query_id,
        "timestamp":       datetime.datetime.utcnow().isoformat() + "Z",
        "provider":        "google",
        "model":           MODEL_NAME,
        "prompt_hash":     hashlib.sha256(prompt.encode()).hexdigest()[:16],
        "input_artifacts": [os.path.join(ARTIFACTS_DIR, "retrieval.json")],
        "output_artifact": output_artifact
    }
    with open(LLM_LOG_FILE, "a") as f:
        f.write(json.dumps(record) + "\n")

def generate_answer(query_id, question, top_k_chunks):
    """
    Call Gemini with retrieved chunks as context.
    Uses retry logic to handle rate limiting (429 errors).
    Returns a dict with answer_label, answer, citations, used_chunk_ids.
    """
    # Build context — each chunk labelled with its source for citation
    context_parts = []
    for item in top_k_chunks:
        chunk_num = item["chunk_id"].split("§")[1]
        context_parts.append(f"[{item['doc_title']} §{chunk_num}]\n{item['chunk_text']}")
    context = "\n\n".join(context_parts)

    prompt = f"""You are a strict customer support assistant. Answer ONLY using the context below.

RULES:
1. If the context answers the question: give a concise answer and cite like [Doc Title §chunk_1]
2. If context does NOT answer the question: set answer_label to "insufficient_context"
3. NEVER invent facts or use knowledge outside the provided context
4. Every factual claim needs at least one citation
5. answer_label must be exactly one of: grounded_answer, insufficient_context, conflicting_context

Context:
{context}

Question: {question}

Respond in this EXACT JSON format (no markdown, no code fences, no extra text):
{{
  "answer_label": "grounded_answer",
  "answer": "Your answer here with citation. [Doc Title §chunk_1]",
  "citations": ["[Doc Title §chunk_1]"],
  "used_chunk_ids": ["doc_title§chunk_1"]
}}"""

    output_path = os.path.join(ARTIFACTS_DIR, "answers.json")
    log_llm_call("ANSWERS_GENERATED", query_id, prompt, output_path)

    # Retry up to 3 times — handles temporary rate limiting
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt
            )
            raw = response.text.strip()

            # Strip markdown fences if Gemini adds them
            raw = re.sub(r'^```json\s*', '', raw)
            raw = re.sub(r'\s*```$',     '', raw)

            parsed = json.loads(raw)

            # Validate answer label against controlled vocabulary
            if parsed.get("answer_label") not in ALLOWED_ANSWER_LABELS:
                parsed["answer_label"] = "insufficient_context"

            return parsed

        except Exception as e:
            error_str = str(e)

            if "429" in error_str and attempt < 2:
                # Extract the suggested wait time from the error message
                wait_match = re.search(r'retry in (\d+)', error_str)
                wait_secs  = int(wait_match.group(1)) + 2 if wait_match else 35
                print(f"    Rate limited. Waiting {wait_secs}s then retrying ({attempt+2}/3)...")
                time.sleep(wait_secs)   # wait then loop again
            else:
                # Not a rate limit error, or all 3 attempts used up
                print(f"  Warning: LLM call failed for {query_id}: {e}")
                return {
                    "answer_label":   "insufficient_context",
                    "answer":         "I cannot find this information in the available documents.",
                    "citations":      [],
                    "used_chunk_ids": []
                }

answers = []
for q in queries:
    ret = next(r for r in retrieval_results if r["query_id"] == q["query_id"])
    print(f"  Generating answer for {q['query_id']}...")
    ans = generate_answer(q["query_id"], q["question"], ret["top_k"])
    answers.append({"query_id": q["query_id"], **ans})
    print(f"    Label: {ans['answer_label']} | Citations: {ans.get('citations', [])}")

with open(os.path.join(ARTIFACTS_DIR, "answers.json"), "w") as f:
    json.dump(answers, f, indent=2)


# =============================================================================
# STAGE 6: RETRIEVAL EVALUATION
# =============================================================================
# WHY: Check if retrieval actually found the RIGHT documents.
#      queries.json has "expected_doc_titles" as ground truth.
#      We compare retrieved titles against expected titles.
#
# hit         = expected doc appeared at RANK 1 in top-3
# partial_hit = expected doc appeared in top-3 but NOT at rank 1
# miss        = expected doc did NOT appear in top-3 at all
#
# This is fully deterministic — no LLM involved, just string comparison.
# =============================================================================
advance("EVALUATION_COMPLETE")

def evaluate_retrieval(queries, retrieval_results, top_k=TOP_K):
    """Compare retrieved docs against ground truth for each query."""
    eval_records = []
    hits, partial_hits, misses = 0, 0, 0

    for q in queries:
        ret              = next(r for r in retrieval_results if r["query_id"] == q["query_id"])
        retrieved_titles = [item["doc_title"] for item in ret["top_k"]]
        expected_titles  = q["expected_doc_titles"]

        matched       = any(t in retrieved_titles for t in expected_titles)
        rank_of_match = None
        for item in ret["top_k"]:
            if item["doc_title"] in expected_titles:
                rank_of_match = item["rank"]
                break

        if matched and rank_of_match == 1:
            status = "hit"
            hits += 1
            explanation = f"Expected title found at rank {rank_of_match}"
        elif matched:
            status = "partial_hit"
            partial_hits += 1
            explanation = f"Expected title found at rank {rank_of_match} (not rank 1)"
        else:
            status = "miss"
            misses += 1
            explanation = f"Expected title not found in top {top_k}"

        eval_records.append({
            "query_id":                  q["query_id"],
            "expected_doc_titles":       expected_titles,
            "retrieved_doc_titles_top3": retrieved_titles,
            "retrieval_status":          status,
            "matched_expected_title":    matched,
            "explanation":               explanation
        })

    summary = {
        "top3_hit_rate": round((hits + partial_hits) / len(queries), 2),
        "total_queries": len(queries),
        "hits":          hits,
        "partial_hits":  partial_hits,
        "misses":        misses
    }
    return eval_records, summary

eval_records, eval_summary = evaluate_retrieval(queries, retrieval_results)

with open(os.path.join(ARTIFACTS_DIR, "eval.json"), "w") as f:
    json.dump({"summary": eval_summary, "per_query": eval_records}, f, indent=2)

print(f"  Evaluation: {eval_summary}")


# =============================================================================
# STAGE 7: GROUNDING CHECK
# =============================================================================
# WHY: Verify that every citation in answers.json is legitimate:
#   1. The cited chunk was actually retrieved (not hallucinated by LLM)
#   2. The chunk text has keyword overlap with the answer (supports the claim)
#
# HOW (deterministic heuristic — no LLM):
#   Extract words 4+ characters long from both chunk text and answer.
#   If 2+ words overlap, the citation is considered "supported".
# =============================================================================
advance("VALIDATION_COMPLETE")

def check_grounding(answers, retrieval_results, chunks):
    """Verify citations exist in retrieval and overlap with answer text."""
    grounding_records = []

    chunk_lookup = {c["chunk_id"]: c["text"] for c in chunks}

    retrieved_ids_by_query = {
        ret["query_id"]: {item["chunk_id"] for item in ret["top_k"]}
        for ret in retrieval_results
    }

    for ans in answers:
        qid        = ans["query_id"]
        used_ids   = ans.get("used_chunk_ids", [])
        answer_txt = ans.get("answer", "").lower()
        valid_ids  = retrieved_ids_by_query.get(qid, set())

        citation_checks = []
        all_valid = True

        for cid in used_ids:
            in_retrieval = cid in valid_ids
            chunk_text   = chunk_lookup.get(cid, "")

            # Keyword overlap check
            chunk_words  = set(re.findall(r'\b\w{4,}\b', chunk_text.lower()))
            answer_words = set(re.findall(r'\b\w{4,}\b', answer_txt))
            overlap      = chunk_words & answer_words
            has_support  = len(overlap) >= 2

            if not in_retrieval or not has_support:
                all_valid = False

            citation_checks.append({
                "chunk_id":         cid,
                "in_retrieval":     in_retrieval,
                "keyword_overlap":  list(overlap)[:5],
                "has_text_support": has_support
            })

        grounding_records.append({
            "query_id":            qid,
            "answer_label":        ans.get("answer_label"),
            "all_citations_valid": all_valid,
            "citation_checks":     citation_checks
        })

    return grounding_records

grounding = check_grounding(answers, retrieval_results, chunks)
with open(os.path.join(ARTIFACTS_DIR, "grounding_check.json"), "w") as f:
    json.dump(grounding, f, indent=2)
print(f"  Grounding check saved for {len(grounding)} answers")


# =============================================================================
# STAGE 8: CHUNKING COMPARISON
# =============================================================================
# WHY: The chunking strategy directly affects retrieval quality.
#      We run full retrieval on BOTH strategies and compare hit rates.
#      This helps answer: sentence chunks vs paragraph chunks — which is better?
# =============================================================================
para_chunks                  = chunk_by_paragraph(documents)
para_vectorizer, para_matrix = build_tfidf_index(para_chunks)

para_retrieval = []
for q in queries:
    top_k_para = retrieve(q["question"], para_vectorizer, para_matrix, para_chunks)
    para_retrieval.append({
        "query_id": q["query_id"],
        "question": q["question"],
        "top_k":    top_k_para
    })

_, sent_summary = evaluate_retrieval(queries, retrieval_results)
_, para_summary = evaluate_retrieval(queries, para_retrieval)

chunking_comparison = {
    "sentence_chunking": {
        "description":  "Each sentence is one chunk. Very granular and precise.",
        "total_chunks": len(chunks),
        "eval_summary": sent_summary
    },
    "paragraph_chunking": {
        "description":  "Groups of sentences per paragraph. More context per chunk.",
        "total_chunks": len(para_chunks),
        "eval_summary": para_summary
    },
    "tradeoff": (
        "Sentence chunking is more precise for short factual queries because "
        "each chunk contains exactly one fact, giving clean TF-IDF scores. "
        "Paragraph chunking preserves more context but relevance scores get "
        "diluted when a paragraph mixes relevant and irrelevant sentences."
    )
}

with open(os.path.join(ARTIFACTS_DIR, "chunking_comparison.json"), "w") as f:
    json.dump(chunking_comparison, f, indent=2)
print(f"  Chunking comparison saved (sentence: {len(chunks)} chunks, paragraph: {len(para_chunks)} chunks)")


# =============================================================================
# DONE
# =============================================================================
advance("RESULTS_FINALISED")
print("\n✅ Pipeline complete. All artifacts saved to artifacts/")
print(f"   Hit rate: {eval_summary['top3_hit_rate']*100:.0f}%  "
      f"({eval_summary['hits']} hits, "
      f"{eval_summary['partial_hits']} partial, "
      f"{eval_summary['misses']} misses)")
print("\nRun  python validate.py  to verify all artifacts.\n")