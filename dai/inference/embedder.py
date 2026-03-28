
import mlx.core as mx
from mlx_embeddings.utils import load as load_embedding_model

from dai.config import EMBEDDING_MODEL


class Embedder:
    def __init__(self):
        self.model = None
        self.tokenizer = None

    def load_model(self):
        self.model, tokenizer_wrapper = load_embedding_model(EMBEDDING_MODEL)

        self.tokenizer = tokenizer_wrapper._tokenizer

    def embed(self, texts: list[str]) -> list[list[float]]:
        inputs = self.tokenizer(
            texts,
            return_tensors="np",
            padding=True,
            truncation=True,
            max_length=512,
        )
        input_ids = mx.array(inputs["input_ids"])
        attention_mask = mx.array(inputs["attention_mask"])
        outputs = self.model(input_ids, attention_mask=attention_mask)

        vecs = outputs.text_embeds
        mx.eval(vecs)
        return vecs.tolist()
