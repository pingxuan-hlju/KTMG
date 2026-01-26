import cv2
import torch
from torch.utils.data.dataset import Dataset
import os
from PIL import Image
import numpy as np
import re


class MultiView3DDataSet_cmsa(Dataset):

    def find_classes(self, dir):
        classes = [d for d in os.listdir(dir) if os.path.isdir(os.path.join(dir, d))]
        classes.sort()
        class_to_idx = {classes[i]: i for i in range(len(classes))}

        return classes, class_to_idx



    # oneHot and numFea are categorical and numerical panda dataframes
    def __init__(self, root, oneHot, numFea, data_type, view_name, transform=None, target_transform=None):
        self.x = []
        self.y = []
        self.z = []
        self.m = []
        self.root = root
        self.oneHot = oneHot
        self.numFea = numFea

        self.classes, self.class_to_idx = self.find_classes(root)

        self.transform = transform
        self.target_transform = target_transform

        # root / <label>  / <train/test> / <item> / <view>.png
        #读文件夹名字 到label
        for label in os.listdir(root):  # Label
            if label != '.DS_Store': #for macOS, skip the hidden file called .ds_store
                for item in os.listdir(root + '/' + label + '/' + data_type):
                    views = []
                    items_oneHot = []
                    items_num = []

                    # extract vis index
                    if re.findall(r"[0-9.]+", item)[0] != '.': #some error found here. seems a folder called '.' so added this check
                        vis_idx = float(re.findall(r"[0-9.]+", item)[0])
                        # locate patient row on One Hot df
                        oh = oneHot.loc[oneHot['visual_index'] == vis_idx]
                        oh = oh[oh.columns[2:].values]
                        oh = oh.values.flatten()
                        # oh=oneHot_tensor(oh)
                        self.z.append(oh)

                        # locate patient row on numerical df
                        num = numFea.loc[numFea['visual_index'] == vis_idx]
                        num = num[num.columns[1:].values]
                        self.m.append(num.values.flatten())

                        for view in range(len(view_name)):
                            img_names = os.listdir(
                                root + '/' + label + '/' + data_type + '/' + item + '/' + view_name[view] + '/')
                            vols = []



                            for img_name in img_names:
                                vols.append(
                                    root + '/' + label + '/' + data_type + '/' + item + '/' + view_name[view] + '/' + img_name)
                            views.append(vols)
                        self.x.append(views)
                        self.y.append(self.class_to_idx[label])







    def __getitem__(self, index): # decode x,y,z lists
        orginal_views = self.x[index]
        views = []
        # loop through
        for view in orginal_views:
            vol = []
            for single in view:
                im = Image.open(single)

                # print(f"Original image size: {im.size}")

                im = im.convert('L')
                if self.transform is not None:
                    im = self.transform(im)
                im = np.expand_dims(im, axis=0)  # 非常重要的一步进展！这样可以保留rgb 3 channel
                vol.append(im)

            vol = np.concatenate(vol)  # 非常重要的一步进展！参考了DeepLung-master\nodcls\dataloader.py里面的，这样一步，可以把27个slice压在一起

            views.append(vol)




        return views, self.y[index], self.z[index], self.m[index]



    # Override to give PyTorch size of dataset
    def __len__(self):
        return len(self.x)

