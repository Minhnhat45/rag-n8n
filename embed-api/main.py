import os
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from pyvi.ViTokenizer import tokenize

MODEL_NAME = os.getenv("MODEL_NAME", "dangvantuan/vietnamese-embedding")

app = FastAPI(title="Vietnamese Embedding API")

# Load once at startup
model = SentenceTransformer(MODEL_NAME)

class EmbedRequest(BaseModel):
    texts: list[str]
    normalize: bool = True
    use_pyvi: bool = True

@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME}

@app.post("/embed")
def embed(req: EmbedRequest):
    texts = req.texts
    if req.use_pyvi:
        texts = [tokenize(t) for t in texts]

    vectors = model.encode(
        texts,
        normalize_embeddings=req.normalize,
        batch_size=32,
        show_progress_bar=False,
    )
    return {"dimension": int(vectors.shape[1]), "embeddings": vectors.tolist()}

