# src/config.py
# Параметри варіанта 3 (таблиця 6.1 методичних вказівок)
VARIANT = 3
DOC_PATH = "data/document.pdf"   # Introduction to Computer Science (OpenStax), 939 стор.
EMB_MODEL = "BAAI/bge-small-en-v1.5"   # d = 384, max_seq_length = 512
QUERY_PREFIX, PASSAGE_PREFIX = "", ""  # bge-small-en-v1.5 використовується без префіксів
CHUNKS = {"A": (256, 32), "B": (512, 64)}  # (chunk_size, chunk_overlap) у токенах

LLM_MODEL = "qwen2.5:3b"         # модель Ollama
OLLAMA_URL = "http://127.0.0.1:11435"  # окремий екземпляр Ollama (моделі на диску D:)
LLM_NUM_CTX = 4096               # контекстне вікно LLM, токенів
LLM_NUM_GPU = 0                  # 0 = генерація на CPU (4 ГБ VRAM не вистачає для KV-кешу)

TOP_K = 4            # кількість чанків у контексті; уточнюється на кроці 6
THRESHOLD = 0.0      # поріг відмови; уточнюється на кроці 6
SEED = VARIANT
