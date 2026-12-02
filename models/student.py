import torch
from torch import nn
from .encoders import VideoEncoder, TabularEncoder, HashTextEncoder
from .fusion_cpgva import ClinicalPromptGuidedFusion

class M3ASD(nn.Module):
    def __init__(self, video_dim=50, tabular_dim=12, hidden=128,
                 vocab_size=4096, max_text_length=48, dropout=.2):
        super().__init__()
        self.video_encoder = VideoEncoder(video_dim, hidden)
        self.tabular_encoder = TabularEncoder(tabular_dim, hidden)
        self.text_encoder = HashTextEncoder(vocab_size, hidden, max_text_length)
        self.fusion = ClinicalPromptGuidedFusion(hidden, dropout)
    def forward(self, video, tabular, notes):
        device = video.device
        v = self.video_encoder(video)
        t = self.tabular_encoder(tabular)
        x = self.text_encoder(notes, device)
        return self.fusion(v, t, x)

class TeacherModel(M3ASD):
    """Larger local teacher architecture; train separately before exporting logits."""
    def __init__(self, **kwargs):
        kwargs["hidden"] = kwargs.get("hidden", 128) * 2
        super().__init__(**kwargs)
