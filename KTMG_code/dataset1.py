from pathlib import Path
import re
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

class MultiView3DDataSet_cmsa(Dataset):
    def __init__(self, root, oneHot, numFea, data_type, view_name=("context",),
                 transform=None, target_transform=None, size=224, depth=None,
                 cat_dim=None, num_dim=None, positive_class=None):
        self.samples = []
        self.size, self.depth = size, depth
        self.transform, self.target_transform = transform, target_transform
        root = Path(root)
        self.classes = sorted(d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith("."))
        if len(self.classes) != 2:
            raise ValueError("Expected two class folders")
        positive_class = positive_class or self.classes[1]
        if positive_class not in self.classes:
            raise ValueError("Unknown positive class")
        self.class_to_idx = {c:int(c==positive_class) for c in self.classes}
        self.ids = set()
        for label in self.classes:
            for item in sorted((root/label/data_type).iterdir()):
                if not item.is_dir() or item.name.startswith("."):
                    continue
                match = re.search(r"\d+(?:\.\d+)?",item.name)
                if not match:
                    raise ValueError(f"Missing visual index: {item}")
                idx = float(match.group())
                cat = oneHot.loc[oneHot.visual_index==idx].iloc[:,2:]
                num = numFea.loc[numFea.visual_index==idx].iloc[:,1:]
                if len(cat)!=1 or len(num)!=1:
                    raise ValueError(f"Expected unique clinical rows for {idx}")
                cat = cat.to_numpy(dtype=np.float32).ravel()
                num = num.to_numpy(dtype=np.float32).ravel()
                if (cat_dim is not None and len(cat)!=cat_dim) or (num_dim is not None and len(num)!=num_dim):
                    raise ValueError(f"Unexpected clinical dimensions for {idx}")
                if not np.isfinite(cat).all() or not np.isfinite(num).all():
                    raise ValueError(f"Nonfinite clinical values for {idx}")
                folder = item/view_name[0]
                paths = sorted((f for f in folder.iterdir() if f.suffix.lower() in {".png",".jpg",".jpeg",".bmp",".tif",".tiff"}),
                               key=lambda f:[int(v) if v.isdigit() else v.lower() for v in re.split(r"(\d+)",f.name)])
                if not paths or (depth is not None and len(paths)!=depth):
                    raise ValueError(f"Unexpected slice count: {folder}: {len(paths)}")
                if idx in self.ids:
                    raise ValueError(f"Duplicate visual index: {idx}")
                self.ids.add(idx)
                self.samples.append((paths,self.class_to_idx[label],cat,num))
        if not self.samples:
            raise ValueError(f"Empty split: {data_type}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self,index):
        paths,y,cat,num = self.samples[index]
        slices = []
        for path in paths:
            with Image.open(path) as im:
                im = im.convert("L")
                if self.transform is None:
                    im = im.resize((self.size,self.size),Image.Resampling.BILINEAR)
                    t = torch.from_numpy(np.array(im,dtype=np.float32)/255).unsqueeze(0)
                else:
                    t = torch.as_tensor(self.transform(im),dtype=torch.float32)
                slices.append(t)
        return torch.stack(slices,dim=1),y,torch.from_numpy(cat),torch.from_numpy(num)
