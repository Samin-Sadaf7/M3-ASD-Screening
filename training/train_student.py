import argparse, random
from pathlib import Path
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score
from .data import M3Dataset
from models.student import M3ASD
from models.distillation import distillation_loss

def collate(batch):
    v,t,n,y = zip(*batch)
    return torch.stack(v), torch.stack(t), list(n), torch.stack(y)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="configs/config.yaml")
    p.add_argument("--data",default="data/demo")
    p.add_argument("--epochs",type=int,default=None)
    p.add_argument("--output",default="outputs/student.pt")
    a=p.parse_args()
    cfg=yaml.safe_load(open(a.config))
    seed=cfg["seed"]; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root=Path(a.data); splits=np.load(root/"splits.npz")
    train=M3Dataset(root,splits["train"]); val=M3Dataset(root,splits["val"])
    tr=DataLoader(train,batch_size=cfg["batch_size"],shuffle=True,collate_fn=collate)
    va=DataLoader(val,batch_size=cfg["batch_size"],shuffle=False,collate_fn=collate)
    video=np.load(root/"video_features.npy"); tab=np.load(root/"tabular_features.npy")
    model=M3ASD(video_dim=video.shape[2],tabular_dim=tab.shape[1],
        hidden=cfg["hidden_dim"],vocab_size=cfg["vocab_size"],
        max_text_length=cfg["max_text_length"],dropout=cfg["dropout"]).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["learning_rate"],weight_decay=cfg["weight_decay"])
    epochs=a.epochs or cfg["epochs"]; best=-1
    for epoch in range(1,epochs+1):
        model.train(); losses=[]
        for v,t,n,y in tr:
            v,t,y=v.to(device),t.to(device),y.to(device)
            logits,aux=model(v,t,n); loss=torch.nn.functional.cross_entropy(logits,y)
            # Optional precomputed teacher logits aligned to original row indices.
            if (root/"teacher_logits.npy").exists():
                # Training split indices are tracked by dataset; logits loaded for batch rows
                # are intentionally omitted from automatic matching to avoid silent misalignment.
                pass
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step(); losses.append(loss.item())
        model.eval(); ys=[]; ps=[]
        with torch.no_grad():
            for v,t,n,y in va:
                logits,_=model(v.to(device),t.to(device),n)
                ps.extend(logits.argmax(1).cpu().tolist()); ys.extend(y.tolist())
        f1=f1_score(ys,ps,average="macro",zero_division=0)
        acc=accuracy_score(ys,ps)
        print(f"epoch {epoch:03d} loss={np.mean(losses):.4f} val_acc={acc:.4f} val_macro_f1={f1:.4f}")
        if f1>best:
            best=f1; Path(a.output).parent.mkdir(parents=True,exist_ok=True)
            torch.save({"model":model.state_dict(),"config":cfg,
                        "video_dim":video.shape[2],"tabular_dim":tab.shape[1],
                        "best_val_macro_f1":best},a.output)
    print(f"Best validation macro-F1={best:.4f}; saved {a.output}")
if __name__=="__main__": main()
