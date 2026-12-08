"""Stage 1 Vocabulary Indexing: closed dictionary, integer IDs, and one-hot encoding."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np


PAD_TOKEN = "<PAD>"
START_TOKEN = "<START>"
END_TOKEN = "<END>"
UNK_TOKEN = "<UNK>"

SPECIAL_TOKENS = [PAD_TOKEN, START_TOKEN, END_TOKEN, UNK_TOKEN]


class Vocabulary:
    """Closed dictionary mapping words <-> integer IDs <-> one-hot vectors."""

    def __init__(self, words: list[str] | None = None) -> None:
        self.token_to_id: dict[str, int] = {}
        self.id_to_token: list[str] = []

        for tok in SPECIAL_TOKENS:
            self._add_token(tok)
        if words:
            for w in words:
                self._add_token(w)

    def _add_token(self, token: str) -> int:
        if token not in self.token_to_id:
            idx = len(self.id_to_token)
            self.token_to_id[token] = idx
            self.id_to_token.append(token)
        return self.token_to_id[token]

    def add_words_from_caption(self, caption: str) -> bool:
        """Add any unseen words from a custom caption; returns True if vocabulary grew."""
        before = len(self.id_to_token)
        for tok in self.tokenize(caption):
            if tok not in SPECIAL_TOKENS:
                self._add_token(tok)
        return len(self.id_to_token) > before

    @property
    def pad_id(self) -> int:
        return self.token_to_id[PAD_TOKEN]

    @property
    def start_id(self) -> int:
        return self.token_to_id[START_TOKEN]

    @property
    def end_id(self) -> int:
        return self.token_to_id[END_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[UNK_TOKEN]

    def __len__(self) -> int:
        return len(self.id_to_token)

    @classmethod
    def build_from_captions(cls, captions: list[str]) -> "Vocabulary":
        unique_words = sorted(
            {
                tok.strip().lower()
                for cap in captions
                for tok in cap.split()
                if tok.strip() and tok.strip() not in SPECIAL_TOKENS
            }
        )
        return cls(unique_words)

    def tokenize(self, caption: str) -> list[str]:
        return [w.strip().lower() for w in caption.split() if w.strip()]

    def encode_caption(self, caption: str, max_len: int = 14) -> tuple[np.ndarray, np.ndarray]:
        """Convert caption string into teacher-forced (input_ids, target_ids) arrays.

        input_ids:  [<START>, w1, w2, ..., wn, <PAD>, ...]
        target_ids: [w1,      w2, ..., wn, <END>, <PAD>, ...]
        """
        words = self.tokenize(caption)[: max_len - 1]
        word_ids = [self.token_to_id.get(w, self.unk_id) for w in words]

        inp = [self.start_id] + word_ids
        tgt = word_ids + [self.end_id]

        while len(inp) < max_len:
            inp.append(self.pad_id)
            tgt.append(self.pad_id)

        return np.array(inp[:max_len], dtype=np.int64), np.array(tgt[:max_len], dtype=np.int64)

    def to_one_hot(self, token_ids: np.ndarray) -> np.ndarray:
        """Convert 1D integer token IDs to 2D one-hot encoded matrix (T, vocab_size)."""
        one_hot = np.zeros((len(token_ids), len(self)), dtype=np.float64)
        one_hot[np.arange(len(token_ids)), token_ids] = 1.0
        return one_hot

    def decode_ids(self, token_ids: list[int] | np.ndarray, skip_special: bool = True) -> str:
        tokens: list[str] = []
        for idx in token_ids:
            idx_int = int(idx)
            if idx_int == self.end_id:
                break
            if idx_int == self.pad_id:
                continue
            tok = self.id_to_token[idx_int] if 0 <= idx_int < len(self.id_to_token) else UNK_TOKEN
            if skip_special and tok in (PAD_TOKEN, START_TOKEN, END_TOKEN):
                continue
            tokens.append(tok)
        return " ".join(tokens)

    def to_dict(self) -> dict[str, list[str]]:
        return {"id_to_token": list(self.id_to_token)}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        vocab = cls([])
        vocab.id_to_token = list(data["id_to_token"])
        vocab.token_to_id = {tok: i for i, tok in enumerate(vocab.id_to_token)}
        return vocab
