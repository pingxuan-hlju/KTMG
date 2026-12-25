import argparse
import random
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn import metrics
from dataset1 import MultiView3DDataSet_cmsa
from models.M3tmb import M3tmb

CONFIG = {"SDEC":(64,11,27),"SDEF":(74,7,32)}

def evaluate(model,loader,device):
    model.eval()
    labels,preds,scores = [],[],[]
    with torch.no_grad():
        for x,y,c,n in loader:
            logits = model(x.to(device),c.to(device),n.to(device))
            labels.extend(y.tolist())
            preds.extend(logits.argmax(1).cpu().tolist())
            scores.extend(logits.softmax(1)[:,1].cpu().tolist())
    if len(set(labels))!=2:
        raise ValueError("Both classes are required for AUC")
    tn,fp,fn,tp = metrics.confusion_matrix(labels,preds,labels=[0,1]).ravel()
    return dict(accuracy=float(metrics.accuracy_score(labels,preds)),
                auc=float(metrics.roc_auc_score(labels,scores)),
                f1=float(metrics.f1_score(labels,preds,zero_division=0)),
                sensitivity=float(tp/(tp+fn)),specificity=float(tn/(tn+fp)))

def augment_volume(x):
    import math
    import torch.nn.functional as F
    b,c,d,h,w = x.shape
    result = []
    for volume in x:
        v = volume.permute(1,0,2,3)
        angle = (torch.rand((),device=x.device)*2-1)*10*math.pi/180
        cs,sn = angle.cos(),angle.sin()
        zero = torch.zeros_like(cs)
        theta = torch.stack((cs,-sn,zero,sn,cs,zero)).reshape(1,2,3).expand(d,-1,-1)
        v = F.grid_sample(v,F.affine_grid(theta,v.shape,align_corners=False),
                          align_corners=False,padding_mode="border")
        if torch.rand(())<0.5:
            k = v.new_tensor([1,2,1])
            k = (k[:,None]*k[None,:]/16).expand(c,1,3,3)
            v = F.conv2d(F.pad(v,(1,1,1,1),mode="replicate"),k,groups=c)
        v = (v*(0.9+0.2*torch.rand((),device=x.device))+0.02*torch.randn_like(v)).clamp(0,1)
        result.append(v.permute(1,0,2,3))
    return torch.stack(result)

def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    c,n,d = CONFIG[args.dataset]
    cat,num = pd.read_csv(args.onehot_csv),pd.read_csv(args.num_csv)
    sets = [MultiView3DDataSet_cmsa(args.data_dir,cat,num,s,size=args.im_size,
              depth=d,cat_dim=c,num_dim=n,positive_class=args.positive_class) for s in ("train","val","test")]
    for i in range(3):
        for j in range(i):
            if sets[i].ids & sets[j].ids:
                raise ValueError("Visual index overlap across splits")
    loaders = [DataLoader(ds,batch_size=args.batch_size,shuffle=i==0,num_workers=args.workers)
               for i,ds in enumerate(sets)]
    model = M3tmb(cat_dim=c,num_dim=n).to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer,step_size=25,gamma=0.5)
    criterion = nn.CrossEntropyLoss()
    out = Path(args.outf)
    out.mkdir(parents=True,exist_ok=True)
    best = -1
    for epoch in range(args.epochs):
        model.train()
        total = 0.
        for x,y,cat,num in loaders[0]:
            x,y,cat,num = (v.to(device) for v in (x,y,cat,num))
            if not args.no_augment:
                x = augment_volume(x)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x,cat,num),y)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            loss.backward()
            optimizer.step()
            total += loss.item()*len(y)
        val = evaluate(model,loaders[1],device)
        print(json.dumps(dict(epoch=epoch+1,loss=total/len(sets[0]),val=val)),flush=True)
        if val["auc"]>best:
            best = val["auc"]
            torch.save(model.state_dict(),out/"net.pth")
        scheduler.step()
    model.load_state_dict(torch.load(out/"net.pth",map_location=device,weights_only=True))
    test = evaluate(model,loaders[2],device)
    (out/"test_metrics.json").write_text(json.dumps(test,indent=2))
    print(test)
    return test

def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",choices=CONFIG,default="SDEC")
    p.add_argument("--data_dir",required=True)
    p.add_argument("--onehot_csv",required=True)
    p.add_argument("--num_csv",required=True)
    p.add_argument("--positive_class",required=True)
    p.add_argument("--batch_size",type=int,default=2)
    p.add_argument("--epochs",type=int,default=200)
    p.add_argument("--lr",type=float,default=0.001)
    p.add_argument("--im_size",type=int,default=224)
    p.add_argument("--outf",default="logs")
    p.add_argument("--workers",type=int,default=0)
    p.add_argument("--seed",type=int,default=49)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no_augment",action="store_true")
    return p

if __name__=="__main__":
    main(parser().parse_args())
