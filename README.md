# Лабораторна робота №4. RAG на базі LLM

**Дисципліна:** Технології ШІ в інженерії даних
**Виконав:** Капітанюк Максим Андрійович, група ПЗ-47
**Варіант:** 3

| Параметр | Значення |
|---|---|
| Документ | *Introduction to Computer Science* (OpenStax), <https://openstax.org/details/books/introduction-computer-science> — PDF: [Introduction_To_Computer_Science_-_WEB.pdf](https://assets.openstax.org/oscms-prodcms/media/documents/Introduction_To_Computer_Science_-_WEB.pdf), 939 сторінок, збережено як `data/document.pdf` |
| Модель ембедингів | `BAAI/bge-small-en-v1.5` (d = 384, max_seq_length = 512) |
| Чанки A; B | 256/32; 512/64 (токени токенізатора bge-small) |
| Додатковий експеримент | Е1: MMR проти звичайного dense-пошуку |
| Особливість документа | Великий обсяг: виміряти час індексації |
| LLM | `qwen2.5:3b` (Ollama, temperature = 0, seed = 3) |

Документ використано **повністю (939 сторінок)**, без обрізання до 120–200 сторінок: особливість варіанта —
великий обсяг і вимірювання часу індексації.

## Запуск

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
ollama pull qwen2.5:3b
python src/ingest.py          # крок 2: data/pages.json, графік 01
python src/chunking.py        # крок 3: data/chunks_A.json, data/chunks_B.json, графік 02
python src/index.py           # крок 4: index/A.json, index/B.json, час індексації
python src/eval_retrieval.py  # крок 6: eval/retrieval_metrics.csv, графіки 03, 04
python src/rag.py             # крок 7: eval/answers.csv
python src/eval_answers.py    # крок 8: метрики відповідей, графіки 05, 06
python src/experiment.py      # крок 8: експеримент Е1 (MMR)
python src/git_timeline.py    # крок 10: історія комітів, графік 07
```

Примітка про середовище: на ноутбуці (RTX 3050 4 ГБ, 16 ГБ RAM) LLM запускається окремим екземпляром Ollama
з моделями на диску D: (`OLLAMA_HOST=127.0.0.1:11435`, `OLLAMA_MODELS=D:\cache\ollama`) і генерує на CPU
(`num_gpu = 0`), бо KV-кеш не вміщується у VRAM. Ембединги також обчислюються на CPU.

## Обрані параметри

Будуть заповнені на кроці 6.
