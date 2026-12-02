import torch
from models.student import M3ASD

def test_forward():
    model=M3ASD(video_dim=50,tabular_dim=12,hidden=32)
    video=torch.randn(4,32,50); tab=torch.randn(4,12)
    logits,aux=model(video,tab,["sample note"]*4)
    assert logits.shape==(4,2)
    assert "prompt" in aux
