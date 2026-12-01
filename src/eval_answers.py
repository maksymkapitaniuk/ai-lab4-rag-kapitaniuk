# src/eval_answers.py
import pandas as pd
import matplotlib.pyplot as plt

LABELS = ["correct", "partial", "wrong", "hallucination",
          "refusal_ok", "refusal_wrong"]
COLORS = ["#2e7d32", "#9ccc65", "#ffb300", "#d32f2f", "#1976d2", "#90a4ae"]


def answer_metrics(df):
    """Метрики відповідей для кожного режиму (rag, llm, ...). df містить label, mode, gold."""
    rows = []
    for mode, g in df.groupby("mode", sort=False):
        ans, unans = g[g["gold"] != ""], g[g["gold"] == ""]
        correct = ((ans["label"] == "correct")
                   + 0.5 * (ans["label"] == "partial")).mean()
        halluc = (g["label"] == "hallucination").mean()
        refusal = (unans["label"] == "refusal_ok").mean()
        false_ref = (ans["label"] == "refusal_wrong").sum()
        cit = g["citation_ok"].dropna()
        rows.append({"mode": mode, "correctness": round(correct, 2),
                     "hallucination_rate": round(halluc, 2),
                     "correct_refusals": round(refusal, 2),
                     "false_refusals": int(false_ref),
                     "citation_acc": round(cit.mean(), 2) if len(cit) else None,
                     "t_retr_median_s": round(g["t_retr"].median(), 3),
                     "t_gen_median_s": round(g["t_gen"].median(), 2)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = pd.read_csv("eval/answers_labeled.csv")
    q = pd.read_csv("eval/questions.csv", dtype=str).fillna("")
    df = df.merge(q[["qid", "pages"]].rename(columns={"pages": "gold"}), on="qid")
    assert df["label"].isin(LABELS).all(), "Розмітьте вручну всі відповіді"

    m = answer_metrics(df)
    print(m.to_string(index=False))
    m.to_csv("eval/answer_metrics.csv", index=False)

    tab = pd.crosstab(df["mode"], df["label"], normalize="index")
    tab = tab.reindex(columns=LABELS, fill_value=0)
    tab.plot.barh(stacked=True, figsize=(8, 3), color=COLORS)
    plt.xlabel("Частка відповідей"); plt.legend(ncol=3, fontsize=8, loc="upper center",
                                                 bbox_to_anchor=(0.5, -0.25))
    plt.tight_layout(); plt.savefig("reports/figures/05_answer_labels.png", dpi=150)
    plt.close()

    r = df[(df["mode"] == "rag") & (df["t_gen"] > 0)]   # без відмов за порогом (t_gen = 0)
    rr = df[df["mode"] == "rag"]
    print(f"Частка часу на генерацію (rag): "
          f"{r['t_gen'].sum() / (rr['t_retr'].sum() + rr['t_gen'].sum()):.3f}")
    plt.boxplot([rr["t_retr"], r["t_gen"]], tick_labels=["пошук", "генерація"])
    plt.ylabel("Час, с"); plt.yscale("log"); plt.grid(alpha=0.3, axis="y")
    plt.savefig("reports/figures/06_latency.png", dpi=150)
