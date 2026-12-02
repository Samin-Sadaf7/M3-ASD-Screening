import argparse
from pathlib import Path
import numpy as np, torch, yaml
from torch.utils.data import DataLoader
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                             accuracy_score, f1_score, recall_score)
from .data import M3Dataset
from .train_student import collate
from models.student import M3ASD

def main():
    p=argparse.ArgumentParser(); p.add_argument("--data",default="data/demo")
    p.add_argument("--checkpoint",default="outputs/student.pt"); a=p.parse_args()
    ck=torch.load(a.checkpoint,map_location="cpu",weights_only=False); cfg=ck["config"]
    root=Path(a.data); split=np.load(root/"splits.npz")
    ds=M3Dataset(root,split["test"]); dl=DataLoader(ds,batch_size=cfg["batch_size"],collate_fn=collate)
    model=M3ASD(video_dim=ck["video_dim"],tabular_dim=ck["tabular_dim"],
        hidden=cfg["hidden_dim"],vocab_size=cfg["vocab_size"],
        max_text_length=cfg["max_text_length"],dropout=cfg["dropout"])
    model.load_state_dict(ck["model"]); model.eval()
    ys=[]; pred=[]; probs=[]
    with torch.no_grad():
        for v,t,n,y in dl:
            logits,_=model(v,t,n); ys.extend(y.tolist()); pred.extend(logits.argmax(1).tolist())
            probs.extend(torch.softmax(logits,1)[:,1].tolist())
    cm=confusion_matrix(ys,pred,labels=[0,1]); tn,fp,fn,tp=cm.ravel()
    print("Accuracy:",accuracy_score(ys,pred))
    print("Macro F1:",f1_score(ys,pred,average="macro",zero_division=0))
    print("Sensitivity:",tp/max(tp+fn,1),"Specificity:",tn/max(tn+fp,1))
    try: print("ROC-AUC:",roc_auc_score(ys,probs))
    except ValueError: print("ROC-AUC: undefined (test set contains one class)")
    print("Confusion matrix [ [TN, FP], [FN, TP] ]:\n",cm)
    print(classification_report(ys,pred,zero_division=0))
    print("Reminder: synthetic demo metrics are not research or clinical evidence.")
if __name__=="__main__": main()
