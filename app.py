import pickle, numpy as np, faiss, streamlit as st
from llama_cpp import Llama
from fastembed import TextEmbedding
from huggingface_hub import hf_hub_download

REPO_ID = "Ashura7/indian-legal-assistant"
GGUF_FILENAME = "indian-legal-q3km.gguf"   # matches Cell 6's Q3_K_M export

SYSTEM_PROMPT_RAG = (
    "You are a helpful Indian legal assistant. Answer clearly and concisely using "
    "the relevant law below. Cite section/article numbers where applicable. "
    "If the law provided doesn't cover the question, say so honestly rather than guessing.\n\n"
    "Relevant Law:\n{context}"
)

MAX_HISTORY_TURNS = 2   # keep prompt short enough for n_ctx=512


@st.cache_resource
def load_resources():
    gguf_path = hf_hub_download(repo_id=REPO_ID, filename=GGUF_FILENAME)
    llm = Llama(model_path=gguf_path, n_ctx=768, verbose=False)
    embedder = TextEmbedding("BAAI/bge-small-en-v1.5")
    index_path = hf_hub_download(repo_id=REPO_ID, filename="rag/legal_index.faiss")
    corpus_path = hf_hub_download(repo_id=REPO_ID, filename="rag/corpus.pkl")
    index = faiss.read_index(index_path)
    with open(corpus_path, "rb") as f:
        corpus = pickle.load(f)
    return llm, embedder, index, corpus


def retrieve(embedder, index, corpus, query, k=4):
    query_vec = np.array(list(embedder.embed([query]))).astype("float32")
    D, I = index.search(query_vec, k)
    dists, idxs = D[0], I[0]
    cutoff = np.percentile(dists, 75) * 1.5
    kept = [(i, d) for i, d in zip(idxs, dists) if d <= cutoff]
    if not kept:  # never return empty context
        kept = [(idxs[0], dists[0])]
    passages = [corpus[i] for i, _ in kept]
    return passages


def build_prompt(user_msg, context, history):
    convo = ""
    for m in history[-(MAX_HISTORY_TURNS * 2):]:
        convo += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT_RAG.format(context=context)}<|im_end|>\n"
        f"{convo}"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n"
    )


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
                for s in msg["sources"]:
                    st.markdown(f"- {s[:200]}...")

if prompt := st.chat_input("Ask a legal question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    passages = retrieve(embedder, index, LEGAL_CORPUS, prompt)
    context = "\n".join(f"- {p}" for p in passages)
    full_prompt = build_prompt(prompt, context, st.session_state.messages[:-1])

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            out = llm(full_prompt, max_tokens=300, temperature=0.7, repeat_penalty=1.1, stop=["<|im_end|>"])
            answer = out["choices"][0]["text"].strip()
            st.write(answer)
            with st.expander("📖 Sources used"):
                for p in passages:
                    st.markdown(f"- {p[:200]}...")

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": passages})
