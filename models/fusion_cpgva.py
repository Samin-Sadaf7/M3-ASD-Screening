import torch
from torch import nn

class ClinicalPromptGuidedFusion(nn.Module):
    """
    Lightweight CPGVA-inspired block.
    Text embedding generates a prompt vector that conditions video features.
    The prompt is applied as a learned feature-wise bias/gate; this is a practical
    baseline, not literal injection into a pretrained transformer's Q/K matrices.
    """
    def __init__(self, hidden, dropout=.2):
        super().__init__()
        self.prompt = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh())
        self.video_gate = nn.Linear(hidden * 2, hidden)
        self.tab_gate = nn.Linear(hidden * 2, hidden)
        self.cross = nn.MultiheadAttention(hidden, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(hidden)
        self.classifier = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.ReLU(),
                                        nn.Dropout(dropout), nn.Linear(hidden, 2))
    def forward(self, video, tab, text):
        prompt = self.prompt(text)
        v = video * torch.sigmoid(prompt) + prompt
        # Cross-modal token interaction: video query attends to tabular and text tokens.
        q = v.unsqueeze(1)
        kv = torch.stack([tab, text], dim=1)
        attended, _ = self.cross(q, kv, kv, need_weights=False)
        attended = self.norm(attended.squeeze(1) + v)
        pair = torch.cat([attended, tab], dim=-1)
        gv = torch.sigmoid(self.video_gate(pair))
        gt = torch.sigmoid(self.tab_gate(torch.cat([tab, attended], dim=-1)))
        fused = torch.cat([gv * attended, gt * tab, prompt], dim=-1)
        return self.classifier(fused), {"prompt": prompt, "video_gate": gv, "tab_gate": gt}
