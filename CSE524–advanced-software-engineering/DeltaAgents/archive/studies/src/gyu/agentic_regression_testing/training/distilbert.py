"""Frozen pretrained encoder and learned masked classification head."""

import json
from pathlib import Path

import torch
from torch import nn
from transformers import AutoTokenizer, DistilBertModel

from pipeline.decision_student import ACTIONS, FEATURE_VERSION, case_text, features


BASE_MODEL = "distilbert/distilbert-base-uncased"
BASE_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
MAX_LENGTH = 96


class Encoder:
    def __init__(self, base, threads):
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        self.tokenizer = AutoTokenizer.from_pretrained(base, revision=BASE_REVISION, local_files_only=True)
        self.model = DistilBertModel.from_pretrained(base, revision=BASE_REVISION, local_files_only=True)
        self.model.eval()

    @torch.no_grad()
    def encode(self, rows, batch_size=32):
        batches = []
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            inputs = self.tokenizer([case_text(row) for row in batch], padding=True, truncation=True,
                                    max_length=MAX_LENGTH, return_tensors="pt")
            hidden = self.model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            structured = torch.tensor([features(row["evidence"], row["operator"]) for row in batch])
            batches.append(torch.cat((pooled, structured * 4), dim=1))
        return torch.cat(batches)


def allowed_mask(rows):
    return torch.tensor([[action in row["evidence"]["allowed"] for action in ACTIONS] for row in rows])


def inference(head, encoded, rows):
    with torch.no_grad():
        return head(encoded).masked_fill(~allowed_mask(rows), -torch.inf).argmax(dim=-1).tolist()


def load_head(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data["feature_version"] != FEATURE_VERSION or data["actions"] != list(ACTIONS) or data["base_model"] != BASE_MODEL:
        raise ValueError("Incompatible DistilBERT decision checkpoint")
    head = nn.Linear(len(data["weight"][0]), len(ACTIONS))
    head.load_state_dict({key: torch.tensor(data[key]) for key in ("weight", "bias")})
    head.eval()
    return head
