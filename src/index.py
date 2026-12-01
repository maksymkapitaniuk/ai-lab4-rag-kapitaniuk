# src/index.py
import csv, json, os, time
import matplotlib.pyplot as plt
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from config import EMB_MODEL, CHUNKS, QUERY_PREFIX, PASSAGE_PREFIX


def get_embeddings():
    enc = {"normalize_embeddings": True}
    return HuggingFaceEmbeddings(
        model_name=EMB_MODEL,
        encode_kwargs=dict(enc, prompt=PASSAGE_PREFIX) if PASSAGE_PREFIX else enc,
        query_encode_kwargs=dict(enc, prompt=QUERY_PREFIX) if QUERY_PREFIX else enc)


def load_chunks(name):
    return json.load(open(f"data/chunks_{name}.json", encoding="utf-8"))


def load_store(name, emb):
    return InMemoryVectorStore.load(f"index/{name}.json", emb)


def to_docs(chunks):
    return [Document(page_content=c["text"],
                     metadata={"chunk_id": c["chunk_id"], "page": c["page"]})
            for c in chunks]


if __name__ == "__main__":
    emb = get_embeddings()
    emb.embed_query("warm-up")  # перше звернення вантажить модель; не входить у час індексації
    rows = []
    for name in CHUNKS:
        docs = to_docs(load_chunks(name))
        t0 = time.perf_counter()
        store = InMemoryVectorStore.from_documents(docs, emb)   # ембединги + запис у сховище
        t1 = time.perf_counter()
        store.dump(f"index/{name}.json")
        t2 = time.perf_counter()
        load_store(name, emb)
        t3 = time.perf_counter()
        q0 = time.perf_counter()
        store.similarity_search_with_score("What is a binary search tree?", k=10)
        q1 = time.perf_counter()
        size_mb = os.path.getsize(f"index/{name}.json") / 2**20
        rows.append([name, len(docs), f"{t1 - t0:.1f}", f"{t2 - t1:.1f}", f"{t3 - t2:.1f}",
                     f"{len(docs) / (t1 - t0):.1f}", f"{size_mb:.1f}", f"{(q1 - q0) * 1000:.1f}"])
        print(f"{name}: {len(docs)} чанків, ембединги {t1 - t0:.1f} с "
              f"({len(docs) / (t1 - t0):.1f} чанк/с), dump {t2 - t1:.1f} с, load {t3 - t2:.1f} с, "
              f"файл {size_mb:.1f} МБ, пошук top-10 {(q1 - q0) * 1000:.1f} мс")

    # Особливість варіанта 3 (великий обсяг): як час індексації зростає з обсягом документа.
    # Індексуємо перші 10, 25, 50 % чанків конфігурації A (100 % виміряно вище).
    chunks_a = load_chunks("A")
    scale = []
    for frac in (0.10, 0.25, 0.50):
        part = to_docs(chunks_a[:int(len(chunks_a) * frac)])
        t0 = time.perf_counter()
        InMemoryVectorStore.from_documents(part, emb)
        scale.append((len(part), time.perf_counter() - t0))
        print(f"A {frac:.0%}: {len(part)} чанків, {scale[-1][1]:.1f} с")
    scale.append((int(rows[0][1]), float(rows[0][2])))

    with open("eval/indexing_time.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["config", "chunks", "t_embed_s", "t_dump_s", "t_load_s",
                    "chunks_per_s", "index_mb", "t_search_ms"])
        w.writerows(rows)
        for n, t in scale[:-1]:
            w.writerow([f"A[:{n}]", n, f"{t:.1f}", "", "", f"{n / t:.1f}", "", ""])

    plt.figure(figsize=(6, 4))
    plt.plot([n for n, _ in scale], [t for _, t in scale], marker="o", label="A (256/32), частини документа")
    plt.scatter([int(rows[1][1])], [float(rows[1][2])], color="C1", zorder=3, label="B (512/64), весь документ")
    plt.xlabel("Кількість чанків"); plt.ylabel("Час індексації, с")
    plt.grid(alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig("reports/figures/08_indexing_time.png", dpi=150)
