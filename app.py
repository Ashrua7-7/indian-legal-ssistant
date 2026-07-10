import pickle
import numpy as np
import faiss
import streamlit as st
from llama_cpp import Llama
from fastembed import TextEmbedding
from huggingface_hub import hf_hub_download

REPO_ID = "Ashura7/indian-legal-assistant"
GGUF_FILENAME = "indian-legal-q3km.gguf"

N_CTX = 2048          # was 768 -> caused "Requested tokens exceed context window"
MAX_NEW_TOKENS = 300
SIM_THRESHOLD = 0.35  # cosine similarity floor; below this a passage is NOT relevant
TOP_K = 4
SAFETY_MARGIN_TOKENS = 40   # buffer for special tokens / rounding

# Any passage containing these is corpus contamination (non-Indian-law leakage
# from the source dataset) and must never be retrieved or shown to the user.
CONTAMINATION_TERMS = [
    "irs", "internal revenue", "united states", "u.s. ", "miranda rights",
    "federal court", "state of california", "amendment to the u.s",
]

SYSTEM_PROMPT_RAG = (
    "You are a helpful Indian legal assistant. Answer clearly and concisely using "
    "ONLY the relevant law provided below. Cite section/article numbers where the "
    "context gives them. Do not use outside knowledge and do not guess.\n"
    "If the context below does not actually answer the question, say plainly that "
    "you don't have reliable information on this and recommend consulting a "
    "qualified lawyer -- do not fabricate an answer.\n\n"
    "Relevant Law:\n{context}"
)

NO_CONTEXT_MSG = "(No sufficiently relevant passage was found in the knowledge base for this question.)"


@st.cache_resource
def load_resources():
    gguf_path = hf_hub_download(repo_id=REPO_ID, filename=GGUF_FILENAME)
    llm = Llama(model_path=gguf_path, n_ctx=N_CTX, verbose=False)
    embedder = TextEmbedding("BAAI/bge-small-en-v1.5")
    index_path = hf_hub_download(repo_id=REPO_ID, filename="rag/legal_index.faiss")
    corpus_path = hf_hub_download(repo_id=REPO_ID, filename="rag/corpus.pkl")
    index = faiss.read_index(index_path)
    with open(corpus_path, "rb") as f:
        corpus = pickle.load(f)
    return llm, embedder, index, corpus


def is_contaminated(text: str) -> bool:
    low = text.lower()
    return any(term in low for term in CONTAMINATION_TERMS)


def retrieve(embedder, index, corpus, query, k=TOP_K, sim_threshold=SIM_THRESHOLD):
    """Cosine-similarity retrieval (index must be built on normalized vectors
    with IndexFlatIP -- see the updated notebook's RAG-index cell). Returns
    only passages that clear a real relevance bar; returns [] if nothing does,
    rather than forcing in an irrelevant chunk.
    """
    query_vec = np.array(list(embedder.embed([query]))).astype("float32")
    query_vec /= (np.linalg.norm(query_vec, axis=1, keepdims=True) + 1e-8)
    D, I = index.search(query_vec, k)  # D = cosine similarity (higher is better)

    passages = []
    for sim, idx in zip(D[0], I[0]):
        if idx < 0:
            continue
        if sim < sim_threshold:
            continue
        text = corpus[idx]
        if is_contaminated(text):
            continue
        passages.append((text, float(sim)))
    return passages


def count_tokens(llm, text: str) -> int:
    return len(llm.tokenize(text.encode("utf-8"), add_bos=False))


def fit_within_budget(llm, items, budget_tokens):
    """Greedily keep items (highest-priority first) while staying under budget."""
    kept, used = [], 0
    for item in items:
        t = count_tokens(llm, item)
        if used + t > budget_tokens:
            continue  # skip this one but keep checking smaller/remaining items
        kept.append(item)
        used += t
    return kept


def build_prompt(llm, user_msg, passages, history):
    """Token-budget-aware prompt assembly. Fixes the overflow bug by measuring
    actual tokens (via the model's own tokenizer) instead of assuming a fixed
    number of history turns will always fit.
    """
    context_texts = [p for p, _ in passages] if passages else []
    context_str = "\n".join(f"- {p}" for p in context_texts) if context_texts else NO_CONTEXT_MSG

    header = f"<|im_start|>system\n{SYSTEM_PROMPT_RAG.format(context=context_str)}<|im_end|>\n"
    footer = f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n"

    fixed_cost = count_tokens(llm, header) + count_tokens(llm, footer)
    remaining_budget = N_CTX - MAX_NEW_TOKENS - fixed_cost - SAFETY_MARGIN_TOKENS

    if remaining_budget < 0:
        # Context alone (even with no history) doesn't fit -- trim passages first.
        while context_texts and remaining_budget < 0:
            context_texts.pop()
            context_str = "\n".join(f"- {p}" for p in context_texts) if context_texts else NO_CONTEXT_MSG
            header = f"<|im_start|>system\n{SYSTEM_PROMPT_RAG.format(context=context_str)}<|im_end|>\n"
            fixed_cost = count_tokens(llm, header) + count_tokens(llm, footer)
            remaining_budget = N_CTX - MAX_NEW_TOKENS - fixed_cost - SAFETY_MARGIN_TOKENS

    # Whatever budget is left goes to chat history, most recent turns first.
    history_lines = [
        f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in reversed(history)
    ]
    kept_history = fit_within_budget(llm, history_lines, max(remaining_budget, 0))
    convo = "".join(reversed(kept_history))

    return header + convo + footer


st.set_page_config(page_title="Indian Legal Assistant", page_icon="🏛️")
llm, embedder, index, LEGAL_CORPUS = load_resources()

st.title("🏛️ Indian Legal Assistant")
st.caption("Fine-tuned Qwen2.5-1.5B (LoRA) + RAG over Indian legal passages")
st.warning("⚠️ For informational purposes only. Not a substitute for professional legal advice.")

with st.sidebar:
    st.subheader("Try asking about:")
    for ex in [
        "How do I file an RTI application?",
        "How can I get bail?",
        "What is Article 21 of the Constitution?",
        "Where do I file a consumer complaint?",
        "How do I report a cyber crime?",
    ]:
        st.markdown(f"- {ex}")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("📖 Sources used"):
                for text, sim in msg["sources"]:
                    st.markdown(f"- ({sim:.2f}) {text[:200]}...")

if prompt := st.chat_input("Ask a legal question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    passages = retrieve(embedder, index, LEGAL_CORPUS, prompt)
    full_prompt = build_prompt(llm, prompt, passages, st.session_state.messages[:-1])

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                out = llm(
                    full_prompt,
                    max_tokens=MAX_NEW_TOKENS,
                    temperature=0.3,       # lower temp: less room to improvise beyond the context
                    repeat_penalty=1.1,
                    stop=["<|im_end|>"],
                )
                answer = out["choices"][0]["text"].strip()
            except ValueError:
                # Last-resort fallback if something still overflows: no context, no history.
                minimal_prompt = build_prompt(llm, prompt, [], [])
                out = llm(minimal_prompt, max_tokens=MAX_NEW_TOKENS, temperature=0.3,
                          repeat_penalty=1.1, stop=["<|im_end|>"])
                answer = out["choices"][0]["text"].strip()

            if not passages:
                answer += "\n\n*Note: I couldn't find a clearly relevant law in my knowledge base for this question, so treat this answer with extra caution and consult a lawyer.*"

            st.write(answer)
            if passages:
                with st.expander("📖 Sources used"):
                    for text, sim in passages:
                        st.markdown(f"- ({sim:.2f}) {text[:200]}...")

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": passages})
