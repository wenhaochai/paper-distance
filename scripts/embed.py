"""Embed each gold summary with Qwen3-Embedding-8B (CPU). Writes data/emb_qwen3_8b.npz (ids, emb L2-normalized)."""
ROOT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import sys, numpy as np, torch
sys.path.insert(0, ROOT + "/scripts")
import papers
from sentence_transformers import SentenceTransformer
torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 16)
P = papers.load()
texts = [papers.flat(p["summary"]) for p in P]
m = SentenceTransformer("Qwen/Qwen3-Embedding-8B", device=("cuda" if torch.cuda.is_available() else "cpu"), model_kwargs={"torch_dtype": torch.bfloat16})
m.max_seq_length = 4096
E = m.encode(texts, batch_size=4, normalize_embeddings=True, show_progress_bar=True)
np.savez(ROOT + "/data/emb_qwen3_8b.npz", ids=np.array([p["id"] for p in P]), emb=E.astype(np.float32))
print("done", E.shape)
