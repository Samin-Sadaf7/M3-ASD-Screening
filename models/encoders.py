import torch
from torch import nn

class VideoEncoder(nn.Module):
    """Temporal encoder for pre-extracted frame-level AU/gaze/pose features."""
    def __init__(self, input_dim, hidden):
        super().__init__()
        self.frame = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(),
                                   nn.LayerNorm(hidden), nn.Dropout(.1))
        self.temporal = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
        self.out = nn.Linear(hidden * 2, hidden)
    def forward(self, x):
        z = self.frame(x)
        z, _ = self.temporal(z)
        return self.out(z.mean(dim=1))

class TabularEncoder(nn.Module):
    def __init__(self, input_dim, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(),
                                 nn.LayerNorm(hidden), nn.Dropout(.1),
                                 nn.Linear(hidden, hidden))
    def forward(self, x): return self.net(x)

class HashTextEncoder(nn.Module):
    """Dependency-light text encoder; replace with a pretrained encoder for research."""
    def __init__(self, vocab_size, hidden, max_len=48):
        super().__init__()
        self.vocab_size, self.max_len = vocab_size, max_len
        self.embedding = nn.Embedding(vocab_size, hidden, padding_idx=0)
        self.norm = nn.LayerNorm(hidden)
    def tokenize(self, texts, device):
        import re
        ids = torch.zeros((len(texts), self.max_len), dtype=torch.long, device=device)
        for i, text in enumerate(texts):
            toks = re.findall(r"[a-zA-Z0-9]+", str(text).lower())[:self.max_len]
            vals = [1 + (sum((j+1)*ord(ch) for j, ch in enumerate(tok)) % (self.vocab_size-1)) for tok in toks]
            if vals: ids[i, :len(vals)] = torch.tensor(vals, device=device)
        return ids
    def forward(self, texts, device):
        ids = self.tokenize(texts, device)
        emb = self.embedding(ids)
        mask = (ids != 0).unsqueeze(-1)
        pooled = (emb * mask).sum(1) / mask.sum(1).clamp_min(1)
        return self.norm(pooled)
