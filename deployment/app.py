"""Local Gradio demo. Research prototype only; not a diagnostic tool."""
from pathlib import Path
import numpy as np
import torch
import gradio as gr
from models.student import M3ASD

CKPT=Path("outputs/student.pt")
model=None; config=None
if CKPT.exists():
    ck=torch.load(CKPT,map_location="cpu",weights_only=False); config=ck["config"]
    model=M3ASD(video_dim=ck["video_dim"],tabular_dim=ck["tabular_dim"],
        hidden=config["hidden_dim"],vocab_size=config["vocab_size"],
        max_text_length=config["max_text_length"],dropout=config["dropout"])
    model.load_state_dict(ck["model"]); model.eval()

def predict(video_file, tabular_csv):
    if model is None: return "No trained checkpoint found. Train the model first."
    if video_file is None or tabular_csv is None: return "Upload a feature .npy file and a tabular .npy file."
    v=np.load(video_file).astype("float32"); t=np.load(tabular_csv).astype("float32")
    if v.ndim==2: v=v[None,...]
    if t.ndim==1: t=t[None,...]
    if len(v)!=1 or len(t)!=1: return "Upload one subject's feature arrays per prediction."
    with torch.no_grad():
        logits,_=model(torch.from_numpy(v),torch.from_numpy(t),["User-supplied feature summary"])
        p=torch.softmax(logits,1)[0,1].item()
    return (f"Model score (experimental, unvalidated): {p:.3f}\n\n"
            "This is not a diagnosis or a clinically validated risk estimate. "
            "Do not use it to make decisions about a person.")

with gr.Blocks() as demo:
    gr.Markdown("# M3-ASD Research Prototype\n**Not a diagnostic tool. Synthetic and proxy-aligned data are not clinical evidence.**")
    gr.Markdown("Upload pre-extracted feature arrays only. Video input is not processed by this demo.")
    vf=gr.File(label="Video feature array (.npy)")
    tf=gr.File(label="Tabular feature array (.npy)")
    out=gr.Textbox(label="Experimental output")
    gr.Button("Run research model").click(predict,[vf,tf],out)
if __name__=="__main__": demo.launch()
