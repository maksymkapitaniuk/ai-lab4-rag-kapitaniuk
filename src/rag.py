# src/rag.py
import csv, time
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama
from rank_bm25 import BM25Okapi
from index import get_embeddings, load_chunks, load_store
from eval_retrieval import load_questions, tokenize, bm25_ranking, rrf, K_MAX
from config import (LLM_MODEL, OLLAMA_URL, LLM_NUM_CTX, LLM_NUM_GPU, TOP_K, THRESHOLD,
                    SEED, RAG_CONFIG, RETR_METHOD)

# Документ і запитання англійською, тому відповідь і фраза відмови теж англійською:
# мала модель (3B) гірше дотримується інструкції, якщо мова промпту і контексту різна.
REFUSAL = "NOT IN THE DOCUMENT"
SYSTEM = ("You are an assistant that answers ONLY on the basis of the provided context "
          "from the textbook 'Introduction to Computer Science'. Answer briefly in English. "
          "After every statement cite the source in the format [p. N], where N is the page "
          "number given in the context. Do not use your own knowledge. "
          f"If the context does not contain the answer, reply exactly: {REFUSAL}")
rag_prompt = ChatPromptTemplate.from_messages(
    [("system", SYSTEM), ("human", "Context:\n{context}\n\nQuestion: {question}")])
plain_prompt = ChatPromptTemplate.from_messages([("human", "{question}")])

llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_URL, temperature=0, seed=SEED,
                 num_ctx=LLM_NUM_CTX, num_gpu=LLM_NUM_GPU)
rag_chain = rag_prompt | llm | StrOutputParser()      # LCEL: prompt -> LLM -> текст
plain_chain = plain_prompt | llm | StrOutputParser()  # базова лінія без RAG


class Retriever:
    """Пошук top-k чанків методом dense, hybrid (dense + BM25, RRF) або mmr."""

    def __init__(self, name, emb):
        self.store = load_store(name, emb)
        self.emb = emb
        chunks = load_chunks(name)
        self.ids = [c["chunk_id"] for c in chunks]
        self.by_id = {c["chunk_id"]: c for c in chunks}
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

    def search(self, question, k, method, fetch_k=20, lambda_mult=0.5):
        """Повертає (список чанків [{chunk_id, page, text}], схожість dense top-1)."""
        vec = self.emb.embed_query(question)
        dense = self.store.similarity_search_with_score_by_vector(vec, k=K_MAX)
        top1 = dense[0][1] if dense else 0.0
        if method == "dense":
            ids = [d.metadata["chunk_id"] for d, _ in dense[:k]]
        elif method == "hybrid":
            lex = bm25_ranking(self.bm25, self.ids, question)
            ids = rrf([d.metadata["chunk_id"] for d, _ in dense], lex)[:k]
        elif method == "mmr":
            docs = self.store.max_marginal_relevance_search_by_vector(
                vec, k=k, fetch_k=fetch_k, lambda_mult=lambda_mult)
            ids = [d.metadata["chunk_id"] for d in docs]
        else:
            raise ValueError(method)
        return [self.by_id[i] for i in ids], top1


def format_docs(chunks):
    return "\n\n".join(f"[p. {c['page']}] {c['text']}" for c in chunks)


def ask(question, retriever, k=TOP_K, threshold=THRESHOLD, method=RETR_METHOD, **kw):
    t0 = time.perf_counter()
    chunks, top1 = retriever.search(question, k, method, **kw)
    t1 = time.perf_counter()
    if not chunks or top1 < threshold:   # нічого достатньо схожого не знайдено
        return REFUSAL, [], t1 - t0, 0.0, top1
    text = rag_chain.invoke({"context": format_docs(chunks), "question": question})
    pages = [c["page"] for c in chunks]
    return text, pages, t1 - t0, time.perf_counter() - t1, top1


if __name__ == "__main__":
    retriever = Retriever(RAG_CONFIG, get_embeddings())   # краща конфігурація за кроком 6
    with open("eval/answers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["qid", "mode", "answer", "pages", "top1", "t_retr", "t_gen",
                    "label", "citation_ok"])
        for q in load_questions():
            text, pages, t_r, t_g, top1 = ask(q["question"], retriever)
            w.writerow([q["qid"], "rag", text, ";".join(map(str, pages)), f"{top1:.3f}",
                        f"{t_r:.3f}", f"{t_g:.3f}", "", ""])
            t0 = time.perf_counter()
            text_llm = plain_chain.invoke({"question": q["question"]})
            t_gen = time.perf_counter() - t0
            w.writerow([q["qid"], "llm", text_llm, "", "", "0", f"{t_gen:.3f}", "", ""])
            f.flush()
            print(f"{q['qid']}: top1={top1:.3f} rag {t_r:.2f}+{t_g:.1f} с | llm {t_gen:.1f} с")
