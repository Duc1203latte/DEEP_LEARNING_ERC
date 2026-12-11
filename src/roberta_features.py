"""B2 utterance vectors: the fine-tuned RoBERTa that runs BEFORE SECNet (never inside it).

UttClassifier            roberta-base -> <s> vector (768) -> dropout -> Linear(768, 7); trained by scripts/finetune_roberta.py
encode(tok, texts, ...)  tokenizer batch on a device
RobertaFeaturizer        loads outputs/roberta_ft/fold{k}.pt and turns cleaned utterance texts into the vectors SECNet
                         reads as batch["text_feat"]: (n, 768), the mean over the loaded fold models, the same reduction
                         as data.text_fold_agg: mean used for dev/test (src.dataset.reduce_text_feature).
"""
from pathlib import Path

import torch
from torch import nn


class UttClassifier(nn.Module):
    """roberta-base -> <s> vector (768) -> dropout -> Linear(768, 7)."""

    def __init__(self, name, num_classes, dropout, pretrained=True):
        super().__init__()
        from transformers import AutoConfig, AutoModel

        if pretrained:
            self.encoder = AutoModel.from_pretrained(name, add_pooling_layer=False)
        else:   # weights come from a fold checkpoint: build the architecture only
            self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(name), add_pooling_layer=False)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(self.encoder.config.hidden_size, num_classes)

    def features(self, enc):
        return self.encoder(**enc).last_hidden_state[:, 0]          # (B, 768) <s> token

    def forward(self, enc):
        return self.head(self.dropout(self.features(enc)))


def encode(tok, texts, max_length, device):
    enc = tok(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    return {k: v.to(device) for k, v in enc.items()}


class RobertaFeaturizer:
    """texts (already clean_text-ed, like the text_clean column) -> (n, 768) float32 utterance vectors.

    folds: which fold checkpoints to average (default all found in ckpt_dir). Fold models are loaded one at a time,
    so GPU memory stays at one RoBERTa (~250 MB in fp16) plus activations.
    """

    def __init__(self, ckpt_dir, name="roberta-base", max_length=96, folds=None, device="cpu", batch_size=64):
        from transformers import AutoTokenizer

        self.ckpt_dir, self.name, self.max_length = Path(ckpt_dir), name, max_length
        self.device, self.batch_size = torch.device(device), batch_size
        found = sorted(int(p.stem[4:]) for p in self.ckpt_dir.glob("fold[0-9]*.pt") if p.stem[4:].isdigit())
        self.folds = list(folds) if folds is not None else found
        missing = [k for k in self.folds if k not in found]
        if not self.folds or missing:
            raise FileNotFoundError(f"RoBERTa fold checkpoint(s) {missing or 'any'} not in {self.ckpt_dir}; "
                                    "run scripts/finetune_roberta.py or copy outputs/roberta_ft/ from the team Drive")
        self.tok = AutoTokenizer.from_pretrained(name)
        self._model = None
        self._states = {}          # fold -> fp16 state dict kept in RAM (~250 MB each), read from disk once

    def _load(self, k):
        if self._model is None:
            self._model = UttClassifier(self.name, 7, 0.0, pretrained=False).to(self.device).eval()
        if k not in self._states:
            self._states[k] = torch.load(self.ckpt_dir / f"fold{k}.pt", map_location="cpu", weights_only=True)
        self._model.load_state_dict(self._states[k])      # copies fp16 -> the model's fp32 parameters
        return self._model

    def warm_up(self):
        """Read every fold checkpoint now (the app calls this at start so the first video is not slower)."""
        for k in self.folds:
            self._load(k)
        return self

    @torch.no_grad()
    def __call__(self, texts):
        if not texts:
            return torch.zeros(0, 768)
        per_fold = []
        amp = self.device.type == "cuda"     # fold vectors were written under fp16 autocast, then stored as fp16
        for k in self.folds:
            model = self._load(k)
            out = []
            for i in range(0, len(texts), self.batch_size):
                enc = encode(self.tok, texts[i:i + self.batch_size], self.max_length, self.device)
                with torch.autocast(self.device.type, dtype=torch.float16, enabled=amp):
                    out.append(model.features(enc).half().cpu())
            per_fold.append(torch.cat(out))
        return torch.stack(per_fold).float().mean(0).half().float()     # (n, 768), as reduce_text_feature("mean")
