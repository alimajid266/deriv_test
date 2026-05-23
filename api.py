"""
Stretch goal: minimal Flask API
Usage: python api.py
POST http://localhost:5000/answer  with body {"question": "..."}
"""

from flask import Flask, request, jsonify
from google import genai
import json, os, re, glob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

GEMINI_API_KEY = "AIzaSyDUtHFhWZJobi8fnhwN_ICJvx69YnTUKNI"   # <-- Replace
KB_DIR = "kb"
TOP_K  = 3

app    = Flask(__name__)
client = genai.Client(api_key=GEMINI_API_KEY)

def load_and_index():
    chunks = []
    for filepath in sorted(glob.glob(os.path.join(KB_DIR, "*.txt"))):
        with open(filepath) as f:
            raw = f.read()
        title, section, body_lines = "", "", []
        for line in raw.strip().splitlines():
            if line.startswith("Title:"):    title = line[6:].strip()
            elif line.startswith("Section:"): section = line[8:].strip()
            elif line.strip():               body_lines.append(line.strip())
        body = "\n".join(body_lines)
        for i, sent in enumerate(re.split(r'(?<=[.!?])\s+', body)):
            if sent.strip():
                chunks.append({
                    "chunk_id":  f"{title.lower().replace(' ','_')}§chunk_{i+1}",
                    "doc_title": title,
                    "text":      sent.strip()
                })
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix     = vectorizer.fit_transform([c["text"] for c in chunks])
    return chunks, vectorizer, matrix

chunks, vectorizer, matrix = load_and_index()
print(f"API ready — {len(chunks)} chunks indexed.")

@app.route("/answer", methods=["POST"])
def answer():
    question = request.json.get("question", "")
    if not question:
        return jsonify({"error": "question is required"}), 400

    q_vec   = vectorizer.transform([question])
    scores  = cosine_similarity(q_vec, matrix)[0]
    top_idx = np.argsort(scores)[::-1][:TOP_K]
    top_chunks = [chunks[i] for i in top_idx]

    context = "\n\n".join(
        f"[{c['doc_title']} §{c['chunk_id'].split('§')[1]}]\n{c['text']}"
        for c in top_chunks
    )

    prompt = f"""Answer ONLY from the context. Cite every fact like [Doc Title §chunk_N].
If context is insufficient, say so.
Respond in JSON only: {{"answer_label":"...","answer":"...","citations":["..."]}}

Context:
{context}

Question: {question}"""

    try:
        response = client.models.generate_content(model="gemini-2.0-flash", contents=prompt)
        raw  = re.sub(r'^```json\s*|\s*```$', '', response.text.strip())
        data = json.loads(raw)
    except Exception:
        data = {"answer_label": "insufficient_context", "answer": "Could not process.", "citations": []}

    return jsonify(data)

if __name__ == "__main__":
    app.run(debug=True, port=5000)