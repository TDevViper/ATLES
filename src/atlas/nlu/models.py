"""Module 2 NLU models: Rule parser, TF-IDF baselines, and compact PyTorch Transformer."""

from __future__ import annotations

import copy
import re
from collections import Counter
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from atlas.nlu.schema import ID_TO_INTENT, INTENT_TO_ID, NUM_INTENTS


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class KeywordRuleBaseline:
    """Author-written rules, vocabulary overlaps eval, not a fair baseline (non-headline)."""

    def predict_intent(self, text: str) -> str:
        t = text.lower()
        has_goal = any(
            w in t
            for w in (
                "goal",
                "exit",
                "finish",
                "target",
                "end",
                "destination",
                "flag",
                "portal",
                "tile",
                "extraction",
            )
        )
        has_key = any(w in t for w in ("key", "token", "pickup", "card", "unlocking"))
        has_door = any(w in t for w in ("door", "gate", "barrier", "hatch", "lock", "entryway"))
        ignore_trap = any(
            p in t
            for p in (
                "ignore",
                "disregard",
                "even if",
                "do not avoid",
                "dont avoid",
                "walk straight through",
                "allow stepping",
                "dont care",
                "never mind",
            )
        )
        is_fast = any(
            w in t
            for w in (
                "quick",
                "fast",
                "hurry",
                "rush",
                "fewest",
                "sprint",
                "minimal",
                "speed",
                "prompt",
                "asap",
                "urgent",
                "swift",
                "rapid",
            )
        )
        if not has_goal and not has_key and not has_door:
            return "out_of_scope"
        if has_key and has_door:
            return "key_door_goal_safe"
        if has_key:
            return "key_then_goal_fast" if is_fast else "key_then_goal_safe"
        if ignore_trap:
            return "reach_goal_ignore_traps"
        return "reach_goal_fast" if is_fast else "reach_goal_safe"

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), NUM_INTENTS), dtype=np.float32)
        for i, txt in enumerate(texts):
            out[i, INTENT_TO_ID[self.predict_intent(txt)]] = 1.0
        return out

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        return self.predict_proba(texts).argmax(axis=1).astype(np.int64)


class TfidfLogRegBaseline:
    """Baseline 1 (word n-grams) / Baseline 2 (char_wb n-grams): TF-IDF + LogisticRegression."""

    def __init__(
        self,
        *,
        analyzer: str = "word",
        ngram_range: tuple[int, int] = (1, 2),
        C: float = 3.0,
        seed: int = 0,
    ) -> None:
        self.pipe = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range, lowercase=True),
                ),
                ("clf", LogisticRegression(C=C, max_iter=500, random_state=seed)),
            ]
        )

    def fit(self, texts: Sequence[str], labels: np.ndarray) -> TfidfLogRegBaseline:
        self.pipe.fit(list(texts), labels)
        return self

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        probs = self.pipe.predict_proba(list(texts))
        clf = self.pipe.named_steps["clf"]
        out = np.zeros((len(texts), NUM_INTENTS), dtype=np.float32)
        for col, cls_id in enumerate(clf.classes_):
            out[:, int(cls_id)] = probs[:, col].astype(np.float32)
        return out

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        return self.predict_proba(texts).argmax(axis=1).astype(np.int64)


class SimpleVocab:
    """Word vocabulary fitted strictly on training texts."""

    def __init__(self, min_freq: int = 1, max_len: int = 24) -> None:
        self.min_freq = min_freq
        self.max_len = max_len
        self.stoi: dict[str, int] = {"<pad>": 0, "<unk>": 1}

    def fit(self, texts: Sequence[str]) -> SimpleVocab:
        cnt: Counter[str] = Counter()
        for t in texts:
            cnt.update(tokenize(t))
        for tok, freq in sorted(cnt.items()):
            if freq >= self.min_freq and tok not in self.stoi:
                self.stoi[tok] = len(self.stoi)
        return self

    def encode(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        toks = tokenize(text)[: self.max_len]
        ids = np.zeros(self.max_len, dtype=np.int64)
        pad_mask = np.ones(self.max_len, dtype=bool)
        for i, tok in enumerate(toks):
            ids[i] = self.stoi.get(tok, 1)
            pad_mask[i] = False
        if not toks:
            pad_mask[0] = False
        return ids, pad_mask

    def encode_batch(self, texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        ids_list, mask_list = zip(*(self.encode(t) for t in texts), strict=True)
        return np.stack(ids_list, axis=0), np.stack(mask_list, axis=0)


class TinyScratchTransformer(nn.Module):
    """tiny_scratch_transformer: from-scratch encoder (~79K params, NOT pretrained DistilBERT)."""

    def __init__(
        self,
        vocab_size: int,
        *,
        num_intents: int = NUM_INTENTS,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_ff: int = 128,
        max_len: int = 24,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, num_intents))

    def forward(self, ids: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        b, t = ids.shape
        pos = torch.arange(t, device=ids.device).unsqueeze(0).expand(b, t)
        h = self.tok_emb(ids) + self.pos_emb(pos)
        h = self.encoder(h, src_key_padding_mask=key_padding_mask)
        # Masked mean pooling over non-padding tokens
        valid = (~key_padding_mask).unsqueeze(-1).float()
        pooled = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        return self.head(self.norm(pooled))


def train_tiny_scratch_transformer(
    train_texts: Sequence[str],
    train_labels: np.ndarray,
    val_texts: Sequence[str],
    val_labels: np.ndarray,
    *,
    seed: int = 0,
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 2e-3,
    device: str = "cpu",
) -> tuple[TinyScratchTransformer, SimpleVocab, dict]:
    """Train tiny_scratch_transformer from scratch; select checkpoint by val accuracy/loss."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    vocab = SimpleVocab(min_freq=1, max_len=24).fit(train_texts)
    tr_ids, tr_mask = vocab.encode_batch(train_texts)
    va_ids, va_mask = vocab.encode_batch(val_texts)

    model = TinyScratchTransformer(len(vocab.stoi)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-4)
    crit = nn.CrossEntropyLoss()

    va_ids_t = torch.as_tensor(va_ids, device=device)
    va_mask_t = torch.as_tensor(va_mask, device=device)
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_ep = 0
    best_state = copy.deepcopy(model.state_dict())

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(tr_ids))
        for i in range(0, len(tr_ids), batch_size):
            idx = perm[i : i + batch_size]
            xb = torch.as_tensor(tr_ids[idx], device=device)
            mb = torch.as_tensor(tr_mask[idx], device=device)
            yb = torch.as_tensor(train_labels[idx], dtype=torch.long, device=device)
            logits = model(xb, mb)
            loss = crit(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vl = model(va_ids_t, va_mask_t)
            vloss = float(
                crit(vl, torch.as_tensor(val_labels, dtype=torch.long, device=device)).item()
            )
            vpreds = vl.argmax(dim=-1).cpu().numpy()
            vacc = float((vpreds == val_labels).mean())
        if (vacc > best_val_acc + 1e-12) or (
            abs(vacc - best_val_acc) <= 1e-12 and vloss < best_val_loss
        ):
            best_val_acc = vacc
            best_val_loss = vloss
            best_ep = ep
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return (
        model,
        vocab,
        {
            "seed": seed,
            "vocab_size": len(vocab.stoi),
            "n_params": sum(p.numel() for p in model.parameters()),
            "best_epoch": best_ep,
            "best_val_acc": best_val_acc,
            "best_val_loss": best_val_loss,
        },
    )


def predict_scratch_transformer_proba(
    model: TinyScratchTransformer,
    vocab: SimpleVocab,
    texts: Sequence[str],
    *,
    device: str = "cpu",
) -> np.ndarray:
    ids, mask = vocab.encode_batch(texts)
    model.eval()
    with torch.no_grad():
        logits = model(torch.as_tensor(ids, device=device), torch.as_tensor(mask, device=device))
        return torch.softmax(logits, dim=-1).cpu().numpy()


def decode_intent(idx: int) -> str:
    return ID_TO_INTENT[int(idx)]
