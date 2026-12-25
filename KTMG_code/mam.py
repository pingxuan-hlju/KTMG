"""
choice 1: 3D, 3features, with attention
python train_mvcnn_resnet_cls_eval_3D.py --attn_mode mv3Dunet_down_Attention, --outf logs_mv3Dunet_down_Attention
tensorboard --logdir logs_mv3Dunet_down_Attention
choice 2: 3D, 3features, no attention
python train_mvcnn_resnet_cls_eval_3D.py -attn_mode mv3Dunet_down --outf logs_mv3Dunet_down

tensorboard --logdir='/Users/jianqiaozhang/Desktop/Research/Yulu_Code/CodeFiles/Logs_folder/logs_cmsa_trans_run2_0.001_epoch1500_bs20'
tensorboard --logdir='/Users/jianqiaozhang/Desktop/Research/Yulu_Code/logs4lydia/ablation study/img_text_cmsa/logs_img_text_cmsa2_agg'

"""
#
import os
import random
import argparse
import numpy as np
from networkx.algorithms.connectivity.edge_augmentation import weighted_one_edge_augmentation
from sklearn import metrics, preprocessing
from sympy.core.random import shuffle
from tensorboardX import SummaryWriter
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
import torchvision
import torchvision.utils as utils
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import pandas as pd

from models.dmamba import VSS
#import utilities_mv_alex


from models.mv3Dunet_down_text_cmsa import MV3Dunet_down_text_cmsa

from  models.mv3D_new import MultiViewTransformer

from utilities_mv_alex import *
# from custom_dataset_LinLin_3D_cmsa import MultiView3DDataSet_cmsa
from dataset1 import MultiView3DDataSet_cmsa
# from  models.ours import MamTrans

from torch.cuda.amp import GradScaler, autocast

# from models.mambab import ImageProcessor

from models.Vmamba import ImageProcessor

from models.M3T import M3T

from models.M3tmb import M3tmb

torch.cuda.empty_cache()
torch.cuda.reset_accumulated_memory_stats()

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"

parser = argparse.ArgumentParser(description="LearnToPayAttn-CT2D")

parser.add_argument("--batch_size", type=int, default=20,
                    help="batch size")  # can be changed to save space if memory is not sufficient
parser.add_argument("--epochs", type=int, default=350, help="number of epochs")
parser.add_argument("--lr", type=float, default=0.001, help="initial learning rate")  # 0.001
parser.add_argument("--outf", type=str, default="logs", help='path of log files')
# parser.add_argument("--attn_mode", type=str, default="mv3Dunet_down_Attention_cmsa_nn",

#
# parser.add_argument("--attn_mode", type=str, default="mv3Dunet_down_text_cmsa",
#                     help='insert attention modules before OR '
#                          'after maxpooling layers')

# parser.add_argument("--attn_mode", type=str, default="VSS",
#                     help='insert attention modules before OR '
#                          'after maxpooling layers')

parser.add_argument("--attn_mode", type=str, default="M3T",
                    help='insert attention modules before OR '
                         'after maxpooling layers')

# parser.add_argument("--attn_mode", type=str, default="M3tmb",
#                     help='insert attention modules before OR '
#                          'after maxpooling layers')


#
# parser.add_argument("--attn_mode", type=str, default="ImageProcessor",
#                     help='insert attention modules before OR '
#                          'after maxpooling layers')

# parser.add_argument("--attn_mode", type=str, default="mv3Dunet_new",
#                     help='insert attention modules before OR '
#                          'after maxpooling layers')
#
# parser.add_argument("--attn_mode", type=str, default="Transformer",
#                     help='insert attention modules before OR '
#                          'after maxpooling layers')

parser.add_argument("--normalize_attn", action='store_true',
                    help='if True, attention map is normalized by softmax; otherwise use sigmoid')
parser.add_argument("--no_attention", action='store_true', help='turn down attention')
parser.add_argument("--log_images", action='store_true', help='log images and (is available) attention maps')

opt = parser.parse_args()

import random
import numpy as np
import torch


def set_random_seed(seed):
    # 设置Python的随机种子
    random.seed(seed)

    # 设置NumPy的随机种子
    np.random.seed(seed)

    # 设置PyTorch的随机种子
    torch.manual_seed(seed)

    # 设置CUDA的随机种子（如果有GPU）
    torch.cuda.manual_seed_all(seed)

    # 确保CUDA操作的确定性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# 设置随机种子


def main():
    set_random_seed(49)
    # load data by following transfer learning tutorial pytorch
    # LinLin Wang classification: positive vs negative. 1:2
    print('\nloading the dataset ...\n')
    # Data augmentation and normalization for training
    # Just normalization for validation
    num_aug = 1
    im_size = 50 #64  # 3D size 48

    def add_gaussian_noise(img, mean=0, std=0.1):
        # 将图像转为Tensor
        # img_tensor = transforms.ToTensor()(img)
        noise = torch.randn_like(img) * std + mean
        noisy_img = img + noise
        return torch.clamp(noisy_img, 0, 1)  # 确保图像值在[0, 1]范围内

    vgg_data_transform = {
        'train': transforms.Compose([
            transforms.Resize((im_size, im_size)),  # 调整图像大小
            transforms.ToTensor(),  # 转换为Tensor格式
            # transforms.RandomErasing(p=0.5, scale=(0.02, 0.4), ratio=(1, 1)),  # 随机擦除
            # transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),  # 随机调整亮度、对比度、饱和度、色调
            # # transforms.RandomPerspective(distortion_scale=0.5, p=0.5, interpolation=3),  # 随机透视变换
            # # transforms.GaussianBlur(kernel_size=5),  # 高斯模糊
            # transforms.Lambda(lambda x: add_gaussian_noise(x)),  # 添加高斯噪声
        ]),
        'val': transforms.Compose([
            transforms.Resize((im_size, im_size)),
            transforms.ToTensor(),
            #  transforms.StdNormalize(),
        ]),
    }


    # data directory
    data_dir = 'esophagus_3D_ori4'  #图像文件夹
    # one hot and numerical excel
    oneHot_dir = "oneHot_updated-26.csv"  # oneHot_fea.csv"
    num_dir = "numerical_features_norm.csv"
    oneHot = pd.read_csv(oneHot_dir, index_col=False)
    numFea = pd.read_csv(num_dir, index_col=False)

    # load data set - multi-features
    # 3 features:  ['context', 'neigh', 'shape'],
    # 1 feature: ['context']
    trainset = MultiView3DDataSet_cmsa(data_dir, oneHot, numFea, 'train', ['context'],
                                       transform=vgg_data_transform['train'])  # add oneHot,
    testset = MultiView3DDataSet_cmsa(data_dir, oneHot, numFea, 'test', ['context'],
                                      transform=vgg_data_transform[
                                          'val'])  # ['context', 'neigh', 'shape'], # add oneHot dir

    trainloader = DataLoader(trainset, batch_size=opt.batch_size, shuffle=True,
                             num_workers=1,)  # output size N*View*D*X*Y
    testloader = DataLoader(testset, batch_size=opt.batch_size, shuffle=False, num_workers=1)

    print('done')

    ## load network
    print('\nloading the network ...\n')
    # use attention module?
    if not opt.no_attention:
        print('\nturn on attention ...\n')
    else:
        print('\nturn off attention ...\n')
    # (linear attn) insert attention befroe or after maxpooling?
    # (grid attn only supports "before" mode)


    if opt.attn_mode == 'mv3Dunet_down_text_cmsa':  # downsampling part in 3D unet, fused by mvcnn style
          net = MV3Dunet_down_text_cmsa(num_classes=2)

    elif opt.attn_mode == 'ImageProcessor':  # downsampling part in 3D unet, fused by mvcnn style
          net = ImageProcessor(num_classes=2)

    elif opt.attn_mode == 'VSS':  # downsampling part in 3D unet, fused by mvcnn style
          net = VSS(num_classes=2)

    elif opt.attn_mode == 'mv3Dunet_new':  # downsampling part in 3D unet, fused by mvcnn style
          net = MultiViewTransformer(num_classes=2)

    elif opt.attn_mode == 'Transformer':  # downsampling part in 3D unet, fused by mvcnn style
        net = MamTrans(num_classes=2)

    elif opt.attn_mode == 'M3T':  # downsampling part in 3D unet, fused by mvcnn style
        net = M3T(num_classes=2)

    elif opt.attn_mode == 'M3tmb':  # downsampling part in 3D unet, fused by mvcnn style
        net = M3tmb(num_classes=2)


    else:
        raise NotImplementedError("Invalid attention mode!")

    weight = torch.tensor([1.0, 1.0])  # 类别0（负类）的权重为 1.0，类别1（正类）的权重为 2.0

    criterion = nn.CrossEntropyLoss(weight=weight)
    print('done')

    ## move to GPU
    print('\nmoving to GPU ...\n')
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_ids = [0]
    model = nn.DataParallel(net, device_ids=device_ids).to(device)
    model= model.float()
    criterion.to(device)
    print('done')

    ### optimizer

    lr_lambda = lambda epoch: np.power(0.5, int(epoch / 25))
    optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr)
    scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    # optimizer = torch.optim.SGD(model.parameters(), lr=opt.lr, momentum=0.9, nesterov=True, weight_decay=1e-6)
    # scheduler = lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.1)

    best_acc = 0.0

    # training
    print('\nstart training ...\n')
    step = 0
    running_avg_accuracy = 0
    writer = SummaryWriter(opt.outf)

    scaler = GradScaler()

    for epoch in range(opt.epochs):
        # adjust learning rate
        scheduler.step()
        writer.add_scalar('train/learning_rate', optimizer.param_groups[0]['lr'], epoch)
        print("\nepoch %d learning rate %f\n" % (epoch, optimizer.param_groups[0]['lr']))
        # run for one epoch
        for aug in range(num_aug):
            for i, data in enumerate(trainloader, 0):
                # warm up
                model.train()
                model.zero_grad()
                optimizer.zero_grad()
                inputs, labels, onehot, numfea = data  # add onehot,



                # print(onehot.shape)
                # print(numfea.shape)
                # print(labels.shape)
                # newly added by looking at controller
                inputs = np.stack(inputs, axis=1)  # 3 view,20batch,27depth,3 rgb channel, 224size,224size
                # print("inputs shape")  # batch 10, 3folders, 27 D, 3rgb, 48, 48
                #    print(inputs.shape)
                inputs = torch.from_numpy(inputs)  # (batch) * 3(views) * 27(depth) * 3 rgb channel* im_size* im_size
                # print(inputs.shape)
                inputs = torch.transpose(inputs, 2, 3)  # (batch) * 3(views) * 3 rgb channel*27(depth) *im_size* im_size
                # print(inputs.shape)
                # print(len(inputs))
                # print(inputs.dtype)  # torch.float32

                # inputs = inputs.squeeze(1)  # 删除第二个维度 (1)
                # inputs = inputs.squeeze(1)  # 删除第三个维度 (3)

                inputs, labels, onehot, numfea = inputs.to(device), labels.to(device), onehot.to(device), numfea.to(
                    device)  ##### inputs, excel_cat, excel_num,labels: add: onehot, // onehot.to(device),
                # print("inputs shape")
                # print(inputs.shape)
                # print("labels")
                # print(labels.shape)
                # print(labels)

                # forward
                # inputs = inputs.double()
                # # lables = lables.double()
                # numfea = numfea.double()
                # onehot = onehot.double()
                pred = model(inputs, onehot, numfea)
                # print(f"Predictions shape: {pred.shape}")
                # print(f"Predictions: {pred}")
                if torch.isnan(pred).any() or torch.isinf(pred).any():
                    print("Warning: NaN or Inf in predictions")

                # pred = torch.clamp(pred, min=1e-8)
                # pred = model(inputs)# add onehot,
                #   pred = torch.softmax(pred, dim=1)  # newly added
                # backward
                #print(pred)
                #print(labels)
                loss = criterion(pred, labels)
                # loss1 = criterion(pred1, labels)
                loss.backward()
                # loss1.backward()
                optimizer.step()
                # display results
                if i % 10 == 0:
                    model.eval()
                    pred = model(inputs, onehot, numfea)  # add onehot,
                    # pred = model(inputs)
                    #  pred = torch.softmax(pred, dim=1)  # newly added
                    predict = torch.argmax(pred, 1)
                    total = labels.size(0)
                    correct = torch.eq(predict, labels).sum().float().item()
                    accuracy = correct / total
                    running_avg_accuracy = 0.9 * running_avg_accuracy + 0.1 * accuracy
                    writer.add_scalar('train/loss', loss.item(), step)
                    writer.add_scalar('train/accuracy', accuracy, step)
                    writer.add_scalar('train/running_avg_accuracy', running_avg_accuracy, step)
                    print("[epoch %d][aug %d/%d][%d/%d] loss %.4f accuracy %.2f%%   running avg accuracy %.2f%%"
                          % (epoch, aug, num_aug - 1, i, len(trainloader) - 1, loss.item(), (100 * accuracy),
                             (100 * running_avg_accuracy)))
                step += 1


        # the end of each epoch: test & log
        print('\none epoch done, saving records ...\n')
        torch.save(model.state_dict(), os.path.join(opt.outf, 'net.pth'))
        if epoch == opt.epochs / 2:
            torch.save(model.state_dict(), os.path.join(opt.outf, 'net%d.pth' % epoch))

        model.eval()
        total = 0
        correct = 0
        with torch.no_grad():
            # newly added for classification evaluation
            test_labels = []
            test_predictions = []
            score_test_pre = []
            # log scalars
            for i, data in enumerate(testloader, 0):
                images_test, labels_test, onehot_test, numfea_test = data  # add onehot_test,

                images_test = np.stack(images_test, axis=1)
                images_test = torch.from_numpy(images_test)
                images_test = torch.transpose(images_test, 2, 3)  # (batch)*(views)*rgb channel*(depth)*im_size* im_size

                images_test, labels_test, onehot_test, numfea_test = images_test.to(device), labels_test.to(
                    device), onehot_test.to(device), numfea_test.to(
                    device)  # add:  onehot_test, // onehot_test.to(device),
                # images_test = images_test.double()
                # # labels_test = labels_test.double()
                # onehot_test = onehot_test.double()
                # numfea_test = numfea_test.double()
                pred_test= model(images_test, onehot_test, numfea_test)  # add  onehot_test,
                # pred_test = model(images_test)  # add  onehot_test,
                #    pred_test = torch.softmax(pred_test, dim=1)

                predict = torch.argmax(pred_test, 1)
                total += labels_test.size(0)
                correct += torch.eq(predict, labels_test).sum().float().item()
                # newly added for classification evaluation
                score_test_pre.extend(pred_test.cpu().numpy())

                test_predictions.extend(predict.cpu().numpy())
                test_labels.extend(labels_test.cpu().numpy())

            writer.add_scalar('test/accuracy', correct / total, epoch)
            print("\n[epoch %d] accuracy on test data: %.2f%%\n" % (epoch, 100 * correct / total))
            test_acc = metrics.accuracy_score(test_labels, test_predictions)
            writer.add_scalar('test/test_acc', test_acc, epoch)

            score_test_pre = np.array(score_test_pre)
            test_auc = metrics.roc_auc_score(test_labels, score_test_pre[:, 1], average='weighted')
            writer.add_scalar('test/test_auc', test_auc, epoch)

            test_ave_precision = metrics.average_precision_score(test_labels, score_test_pre[:, 1], average='weighted')
            writer.add_scalar('test/test_average_precision', test_ave_precision, epoch)

            recall = metrics.recall_score(test_labels, test_predictions)
            writer.add_scalar('test/recall', recall, epoch)

            precision = metrics.precision_score(test_labels, test_predictions)
            writer.add_scalar('test/precision', precision, epoch)

            CM = metrics.confusion_matrix(test_labels, test_predictions)
            test_sens = float(CM[1, 1]) / float(CM[1, 1] + CM[1, 0])
            test_spec = float(CM[0, 0]) / float(CM[0, 0] + CM[0, 1])
            writer.add_scalar('test/test_sens', test_sens, epoch)
            writer.add_scalar('test/test_spec', test_spec, epoch)
            F1 = metrics.f1_score(test_labels, test_predictions)
            writer.add_scalar('test/F1', F1, epoch)
            print("test_acc:", test_acc, '\n', "test_sens:", test_sens, '\n', "test_auc:", test_auc, '\n',
                  "test_ave_precision:", test_ave_precision, '\n', "test_F1:", F1, '\n',
                  "test_recall:", recall, '\n', "test_precision:", precision, '\n', "test_spec :", test_spec)



if __name__ == "__main__":
    main()

"""
""
You need to give a Tensor to your model, torch operations and np.array to everything else.

To go from np.array to cpu Tensor, use torch.from_numpy().
To go from cpu Tensor to gpu Tensor, use .cuda().
To go from a Tensor that requires_grad to one that does not, use .detach() (in your case, your net output will most likely requires gradients and so it’s output will need to be detached).
To go from a gpu Tensor to cpu Tensor, use .cpu().
Tp gp from a cpu Tensor to np.array, use .numpy().
"""
