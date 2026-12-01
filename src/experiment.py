# src/experiment.py
# Додатковий експеримент варіанта 3. Е1: MMR проти звичайного dense-пошуку.
#   python src/experiment.py retrieval  -> eval/e1_retrieval.csv, графік 09
#   python src/experiment.py generate   -> eval/answers_mmr.csv (відповіді RAG з MMR-пошуком)
#   python src/experiment.py report     -> eval/e1_answers.csv, графік 10 (після ручної розмітки
#                                          eval/answers_mmr_labeled.csv)
import csv, sys, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from index import get_embeddings
from eval_retrieval import load_questions, hit_at_k, reciprocal_rank
from config import RAG_CONFIG, TOP_K, THRESHOLD

K = 5            # як у підказці таблиці 6.2: k = 5, fetch_k = 20, lambda_mult = 0.5
FETCH_K = 20
LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]   # 1.0 = чиста релевантність (майже dense), 0.0 = чиста різноманітність


def retrieval_experiment():
    from rag import Retriever
    qs = load_questions()
    answerable = [q for q in qs if q["gold"]]
    rows = []
    curves = {}
    for config in ("A", "B"):
        ret = Retriever(config, get_embeddings())
        runs = [("dense", {})] + [(f"mmr λ={lam}", {"lambda_mult": lam}) for lam in LAMBDAS]
        for label, kw in runs:
            method = "dense" if label == "dense" else "mmr"
            pages, times = {}, []
            for q in qs:
                t0 = time.perf_counter()
                chunks, _ = ret.search(q["question"], K, method, fetch_k=FETCH_K, **kw)
                times.append(time.perf_counter() - t0)
                pages[q["qid"]] = [c["page"] for c in chunks]
            hits = [np.mean([hit_at_k(pages[q["qid"]], q["gold"], k) for q in answerable])
                    for k in range(1, K + 1)]
            mrr = np.mean([reciprocal_rank(pages[q["qid"]], q["gold"]) for q in answerable])
            distinct = np.mean([len(set(p)) for p in pages.values()])
            rel_in_top5 = np.mean([sum(p in q["gold"] for p in pages[q["qid"]]) for q in answerable])
            rows.append([config, label, f"{hits[0]:.2f}", f"{hits[2]:.2f}", f"{hits[4]:.2f}",
                         f"{mrr:.2f}", f"{distinct:.2f}", f"{rel_in_top5:.2f}",
                         f"{np.median(times) * 1000:.0f}"])
            curves[(config, label)] = hits
            print(" | ".join(rows[-1]))
    with open("eval/e1_retrieval.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["config", "method", "Hit@1", "Hit@3", "Hit@5", "MRR@5",
                    "distinct_pages_top5", "relevant_in_top5", "t_search_ms_median"])
        w.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for config, ls in (("A", "-"), ("B", "--")):
        for label in ("dense", "mmr λ=0.5"):
            axes[0].plot(range(1, K + 1), curves[(config, label)], marker="o", ls=ls,
                         label=f"{config}-{label}")
    axes[0].set_xlabel("k"); axes[0].set_ylabel("Hit@k"); axes[0].set_ylim(0, 1.05)
    axes[0].set_xticks(range(1, K + 1)); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8)
    axes[0].set_title("Hit@k: dense проти MMR (fetch_k=20, λ=0,5)")
    for config, ls in (("A", "-"), ("B", "--")):
        sub = [r for r in rows if r[0] == config and r[1].startswith("mmr")]
        lam = [float(r[1].split("=")[1]) for r in sub]
        axes[1].plot(lam, [float(r[4]) for r in sub], marker="o", ls=ls, color="C0",
                     label=f"{config}: Hit@5")
        axes[1].plot(lam, [float(r[6]) / K for r in sub], marker="s", ls=ls, color="C1",
                     label=f"{config}: різних сторінок у top-5 / 5")
    axes[1].set_xlabel("lambda_mult (MMR)"); axes[1].set_ylim(0, 1.05); axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8); axes[1].set_title("Компроміс релевантність / різноманітність")
    plt.tight_layout(); plt.savefig("reports/figures/09_mmr_retrieval.png", dpi=150)


def generate():
    from rag import Retriever, ask
    ret = Retriever(RAG_CONFIG, get_embeddings())
    with open("eval/answers_mmr.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["qid", "mode", "answer", "pages", "top1", "t_retr", "t_gen",
                    "label", "citation_ok"])
        for q in load_questions():
            text, pages, t_r, t_g, top1 = ask(q["question"], ret, k=TOP_K, threshold=THRESHOLD,
                                              method="mmr", fetch_k=FETCH_K, lambda_mult=0.5)
            w.writerow([q["qid"], "rag_mmr", text, ";".join(map(str, pages)), f"{top1:.3f}",
                        f"{t_r:.3f}", f"{t_g:.3f}", "", ""])
            f.flush()
            print(f"{q['qid']}: {t_r:.2f}+{t_g:.1f} с")


def report():
    from eval_answers import answer_metrics, LABELS, COLORS
    q = pd.read_csv("eval/questions.csv", dtype=str).fillna("")
    df = pd.concat([pd.read_csv("eval/answers_labeled.csv"),
                    pd.read_csv("eval/answers_mmr_labeled.csv")])
    df = df[df["mode"].isin(["rag", "rag_mmr"])]
    df = df.merge(q[["qid", "pages"]].rename(columns={"pages": "gold"}), on="qid")
    assert df["label"].isin(LABELS).all(), "Розмітьте вручну всі відповіді"
    m = answer_metrics(df)
    # кількість різних сторінок у контексті LLM
    m["distinct_pages_ctx"] = [round(df[df["mode"] == mode]["pages"].dropna().astype(str)
                                     .map(lambda s: len(set(s.split(";")))).mean(), 2)
                               for mode in m["mode"]]
    print(m.to_string(index=False))
    m.to_csv("eval/e1_answers.csv", index=False)
    tab = pd.crosstab(df["mode"], df["label"], normalize="index").reindex(columns=LABELS, fill_value=0)
    tab.plot.barh(stacked=True, figsize=(8, 2.6), color=COLORS)
    plt.xlabel("Частка відповідей"); plt.legend(ncol=3, fontsize=8, loc="upper center",
                                                 bbox_to_anchor=(0.5, -0.3))
    plt.tight_layout(); plt.savefig("reports/figures/10_mmr_answer_labels.png", dpi=150)


if __name__ == "__main__":
    {"retrieval": retrieval_experiment, "generate": generate, "report": report}[sys.argv[1]]()
