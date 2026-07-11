# Indian Legal Assistant

Fine-tuned Qwen2.5-1.5B (LoRA) + RAG over Indian legal passages, served via Streamlit.

⚠️ **For informational purposes only. Not a substitute for professional legal advice.**

🔗 **Live demo:** [indian-legal-ssistant-edevktrcd3x7kfqqdghq2p.streamlit.app](https://indian-legal-ssistant-edevktrcd3x7kfqqdghq2p.streamlit.app/)

## Overview

This app answers questions about Indian law by combining:
- A LoRA-fine-tuned Qwen2.5-1.5B model (quantized to GGUF Q3_K_M for lightweight CPU inference)
- A retrieval-augmented generation (RAG) layer over a cleaned corpus of Indian legal passages, indexed with FAISS (cosine similarity)

The model only answers using law retrieved from the knowledge base. If nothing relevant is found for a question, it says so instead of guessing.

## Architecture

```
User question
   │
   ▼
fastembed (BAAI/bge-small-en-v1.5) → normalized query embedding
   │
   ▼
FAISS IndexFlatIP (cosine similarity search, top-k=4)
   │
   ▼
Relevance filter (cosine ≥ 0.35) + contamination keyword filter
   │
   ▼
Token-budget-aware prompt assembly (system + retrieved law + trimmed history)
   │
   ▼
llama-cpp-python (Qwen2.5-1.5B LoRA, Q3_K_M GGUF, n_ctx=2048)
   │
   ▼
Answer + cited source passages shown in UI
```

## Repository contents

| File | Purpose |
|---|---|
| `indian_legal_assistant_v7.ipynb` | Colab notebook: dataset cleaning, LoRA fine-tuning, RAG index build, sanity checks, GGUF export, upload to HF Hub |
| `app.py` | Streamlit app — loads the model + RAG index from HF Hub and serves the chat UI |
| `requirements.txt` | Pinned dependencies for Streamlit Community Cloud |

## Model & data assets

Hosted on Hugging Face Hub: [`Ashura7/indian-legal-assistant`](https://huggingface.co/Ashura7/indian-legal-assistant)
- `indian-legal-q3km.gguf` — quantized fine-tuned model
- `rag/legal_index.faiss` — FAISS cosine-similarity index
- `rag/corpus.pkl` — retrievable legal passages

**This repo must be public**, or the Streamlit app needs an `HF_TOKEN` secret configured to authenticate — otherwise loading fails with `GatedRepoError: 401`.

## Running locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploying

1. Run `indian_legal_assistant_v7.ipynb` in Colab top to bottom (GPU runtime). This trains the LoRA adapter, builds the RAG index, runs the pre-deploy sanity check, exports the GGUF model, and uploads everything to your HF repo.
2. Push `app.py` and `requirements.txt` to a GitHub repo.
3. Deploy on [Streamlit Community Cloud](https://share.streamlit.io), pointing at `app.py`.

## Design constraints

- Sized to run within Streamlit Community Cloud's free tier (~1GB RAM): Q3_K_M quantization, ONNX-based `fastembed` (no torch in the app), flat FAISS index.
- Retrieval uses a real cosine-similarity threshold — if no passage clears the bar, the app tells the user rather than fabricating an answer.
- A contamination keyword filter is applied both when building the corpus (notebook) and at query time (`app.py`) as a safety net against off-topic/non-Indian-law content leaking into answers.
- Prompt construction is token-budget-aware (measured via the model's own tokenizer) to avoid context-window overflow as conversation history grows.

## Known limitations

- 1.5B parameter model, 1 epoch of LoRA fine-tuning on ~5k samples — factual accuracy on edge cases is limited. Always verify legal specifics (fees, deadlines, section numbers) against a primary source or a lawyer.
- RAG corpus is derived from a single public dataset (`viber1/indian-law-dataset`) and may not cover all areas of Indian law.
- Not reviewed by a legal professional. Do not rely on this for actual legal decisions.
