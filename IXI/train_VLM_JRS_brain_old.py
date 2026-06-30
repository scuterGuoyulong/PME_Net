import glob
from torch.utils.tensorboard import SummaryWriter
from monai.losses import DiceLoss,DiceFocalLoss
from monai.metrics import  compute_dice
import os, losses, utils
import sys
from torch.utils.data import DataLoader
from data import datasets, trans
import numpy as np
import torch
from torchvision import transforms
from torch import optim
import torch.nn as nn
import matplotlib.pyplot as plt
from natsort import natsorted
from models.LKA_JRS import SpiderNet

# 设置打印选项：threshold=np.inf 表示不折叠任何元素
# np.set_printoptions(threshold=1000,linewidth=200,edgeitems=100)

class Logger(object):
    def __init__(self, save_dir):
        self.terminal = sys.stdout
        self.log = open(save_dir+"logfile.log", "a")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        pass

def stage_2(model):
    for param in model.encoder.parameters():
        param.requires_grad = False
    for param in model.up1.parameters():
        param.requires_grad = False
    for param in model.up2.parameters():
        param.requires_grad = False
    for param in model.up3.parameters():
        param.requires_grad = False
    for param in model.up4.parameters():
        param.requires_grad = False

def main():
    batch_size = int(os.getenv('PMENET_BATCH_SIZE', '1'))
    atlas_dir = os.getenv('PMENET_ATLAS', '/home/gyl/DataSets/IXI_data_half/atlas.pkl')
    train_dir = os.getenv('PMENET_TRAIN_DIR', '/home/gyl/DataSets/IXI_data_half/Train/')
    val_dir = os.getenv('PMENET_VAL_DIR', '/home/gyl/DataSets/IXI_data_half/Val/')
    max_epoch = int(os.getenv('PMENET_MAX_EPOCH', '200'))
    lr = float(os.getenv('PMENET_LR', '0.0001'))
    num_workers = int(os.getenv('PMENET_NUM_WORKERS', '4'))
    weights = [1, 1, 1, 1, 0.25, 0.25, 1, 1]
    # loss weights
    save_dir = 'LKA_JRS_ncc_{}_{}_diffusion_{}_{}_seg_{}_{}_weakly_{}_{}_lr_{}_brain_{}/'.format(
        weights[0],weights[1], weights[2],weights[3],weights[4],weights[5],weights[6],weights[7],lr,max_epoch)
    if not os.path.exists('experiments/' + save_dir):
        os.makedirs('experiments/' + save_dir)
    if not os.path.exists('logs/' + save_dir):
        os.makedirs('logs/' + save_dir)
    sys.stdout = Logger('logs/' + save_dir)
    epoch_start = 0
    img_size = (80, 96, 112)
    cont_training = False
    '''
    Initialize models
    '''
    model = SpiderNet(img_size, n_classes=29,channels=16)
    model.cuda()

    '''
    Initialize spatial transformation function
    '''
    reg_model = utils.register_model(img_size, 'nearest')
    reg_model.cuda()
    reg_model_bilin = utils.register_model(img_size, 'bilinear')
    reg_model_bilin.cuda()

    '''
    If continue from previous training
    '''
    if cont_training:
        epoch_start = 10
        model_dir = 'experiments/'+save_dir
        updated_lr = round(lr * np.power(1 - (epoch_start) / max_epoch,0.9),8)
        best_model = torch.load(model_dir + natsorted(os.listdir(model_dir))[-1])['state_dict']
        best_epoch = torch.load(model_dir + natsorted(os.listdir(model_dir))[-1])['epoch']
        print(f'best epoch {best_epoch}')
        model.load_state_dict(best_model)
    else:
        updated_lr = lr

    '''
    Initialize training
    '''
    train_composed = transforms.Compose([trans.RandomFlip(0),
                                         trans.Seg_norm(),
                                         trans.NumpyType((np.float32, np.float32)),
                                         ])

    val_composed = transforms.Compose([trans.Seg_norm(),  # rearrange segmentation label to 1 to 46
                                       trans.NumpyType((np.float32, np.int16))])
    train_set = datasets.IXIBrainInferDataset(glob.glob(train_dir + '*.pkl'), atlas_dir, transforms=train_composed)
    val_set = datasets.IXIBrainInferDataset(glob.glob(val_dir + '*.pkl'), atlas_dir, transforms=val_composed)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=num_workers, pin_memory=True, drop_last=True)

    optimizer = optim.Adam(model.parameters(), lr=updated_lr, weight_decay=0, amsgrad=True)
    criterions = [losses.NCC_vxm(),losses.NCC_vxm(),losses.Grad3d(penalty='l2'),losses.Grad3d(penalty='l2'),
                  DiceFocalLoss(to_onehot_y=False),DiceFocalLoss(to_onehot_y=False)]

    best_dsc = 0
    segloss = DiceFocalLoss(to_onehot_y=False)
    writer = SummaryWriter(log_dir='logs/'+save_dir)
    for epoch in range(epoch_start, max_epoch):
        print('Training Starts')
        '''
        Training
        '''
        loss_all = utils.AverageMeter()
        loss_segx = utils.AverageMeter()
        loss_segy = utils.AverageMeter()
        loss_sim = utils.AverageMeter()
        idx = 0
        for data in train_loader:
            idx += 1
            model.train()
            adjust_learning_rate(optimizer, epoch, max_epoch, lr)
            data = [t.cuda() for t in data]
            x = data[0]
            y = data[1]
            x_seg = data[2]
            y_seg = data[3]
            # print(np.unique(x_seg.detach().cpu().numpy()))
            output = model(x,y)
            # print([name for name, param in model.named_parameters() if param.requires_grad])
            loss = 0
            loss_vals = []
            x_seg_oh = nn.functional.one_hot(x_seg.long(),num_classes=29).squeeze(1).permute(0,4,1,2,3).contiguous().float()
            y_seg_oh = nn.functional.one_hot(y_seg.long(),num_classes=29).squeeze(1).permute(0,4,1,2,3).contiguous().float()
            labels =[y,x, 0, 0,x_seg_oh,y_seg_oh]
            
            for n, loss_function in enumerate(criterions):
                curr_loss = loss_function(output[n], labels[n]) * weights[n]
                loss_vals.append(curr_loss.item())
                loss += curr_loss

            warped_seg = reg_model_bilin([x_seg_oh.float(), output[2]])
            warped_y = reg_model_bilin([y_seg_oh.float(), output[3]])

            segloss_aux = segloss(warped_seg.float(), y_seg_oh.float())
            loss_vals.append(segloss_aux.item())
            loss += segloss_aux

            segloss_aux_2 = segloss(warped_y.float(), x_seg_oh.float())
            loss_vals.append(segloss_aux_2.item())
            loss += segloss_aux_2

            loss_all.update(loss.item(), y.numel())
            loss_sim.update(loss_vals[0], y.numel())
            loss_segx.update(loss_vals[4], y.numel())
            loss_segy.update(loss_vals[5], y.numel())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            print('Iter {} of {} loss {:.4f}, Img Sim: {:.6f}, Reg: {:.6f}, Seg_X: {:.6f}, Seg_Y: {:.6f}, Aux_xy: {:.6f}'
                  ', Aux_yx: {:.6f}'.
                  format(idx, len(train_loader), loss.item(), loss_vals[0], loss_vals[2],
                         loss_vals[4],loss_vals[5], loss_vals[6], loss_vals[7]))

        writer.add_scalar('Loss/train_all', loss_all.avg, epoch)
        writer.add_scalar('Loss/train_segx', loss_segx.avg, epoch)
        writer.add_scalar('Loss/train_segy', loss_segy.avg, epoch)
        writer.add_scalar('Loss/train_sim', loss_sim.avg, epoch)
        print('Epoch {} loss {:.4f}'.format(epoch, loss_all.avg))
        '''
        Validation
        '''
        eval_dsc = utils.AverageMeter()
        eval_dsc_segx = utils.AverageMeter()
        eval_dsc_segy = utils.AverageMeter()
        with torch.no_grad():
            for data in val_loader:
                model.eval()
                data = [t.cuda() for t in data]
                x = data[0]
                y = data[1]
                x_seg = data[2]
                y_seg = data[3]
                grid_img = mk_grid_img(8, 1, img_size)
                output = model(x,y)
                def_out = reg_model([x_seg.float(), output[2]])
                def_grid = reg_model_bilin([grid_img.float(), output[2]])
                dsc = utils.dice_val_VOI(def_out.long(), y_seg.long())
                pred_segx = torch.argmax(output[4], dim=1, keepdim=True)  # 形状: (1, 1, 80, 92, 112)
                pred_segy = torch.argmax(output[5], dim=1, keepdim=True)  # 形状: (1, 1, 80, 92, 112)
                print(np.unique(pred_segx.detach().cpu().numpy()))

                dsc_segx = utils.dice_val_VOI(pred_segx,x_seg)
                dsc_segy = utils.dice_val_VOI(pred_segy, y_seg.long())
                eval_dsc.update(dsc.item(), x.size(0))
                eval_dsc_segx.update(dsc_segx.item(), x.size(0))
                eval_dsc_segy.update(dsc_segy.item(), x.size(0))
                print(eval_dsc.avg)
        best_dsc = max(eval_dsc.avg, best_dsc)
        save_checkpoint({
            'epoch': epoch + 1,
            'state_dict': model.state_dict(),
            'best_dsc': best_dsc,
            'optimizer': optimizer.state_dict(),
        }, save_dir='experiments/' + save_dir, filename='dsc{:.3f}.pth.tar'.format(eval_dsc.avg))
        writer.add_scalar('DSC/validate', eval_dsc.avg, epoch)
        writer.add_scalar('DSC/seg_x', eval_dsc_segx.avg, epoch)
        writer.add_scalar('DSC/seg_y', eval_dsc_segy.avg, epoch)
        plt.switch_backend('agg')
        pred_fig = comput_fig(def_out)
        grid_fig = comput_fig(def_grid)
        x_fig = comput_fig(x)
        y_fig = comput_fig(y)
        x_pred = comput_fig(pred_segx)
        y_pred = comput_fig(pred_segy)
        x_seg_fig = comput_fig(x_seg)
        y_seg_fig = comput_fig(y_seg)
        tar_fig = comput_fig(y_seg)
        writer.add_figure('Grid', grid_fig, epoch)
        plt.close(grid_fig)
        writer.add_figure('x', x_fig, epoch)
        plt.close(x_fig)
        writer.add_figure('y', y_fig, epoch)
        plt.close(y_fig)
        writer.add_figure('x_pred', x_pred, epoch)
        plt.close(x_pred)
        writer.add_figure('y_pred', y_pred, epoch)
        plt.close(y_pred)
        writer.add_figure('x_seg', x_seg_fig, epoch)
        plt.close(x_seg_fig)
        writer.add_figure('y_seg', y_seg_fig, epoch)
        plt.close(y_seg_fig)
        writer.add_figure('def_seg', pred_fig, epoch)
        plt.close(pred_fig)
        writer.add_figure('ground truth', tar_fig, epoch)
        plt.close(tar_fig)
        writer.add_figure('prediction', pred_fig, epoch)
        plt.close(pred_fig)
        loss_all.reset()
    writer.close()

def comput_fig(img):
    img = img.detach().cpu().numpy()[0, 0, 48:64, :, :]
    fig = plt.figure(figsize=(12, 12), dpi=180)
    for i in range(img.shape[0]):
        plt.subplot(4, 4, i + 1)
        plt.axis('off')
        plt.imshow(img[i, :, :], cmap='gray')
    fig.subplots_adjust(wspace=0, hspace=0)
    return fig

def adjust_learning_rate(optimizer, epoch, MAX_EPOCHES, INIT_LR, power=0.9):
    for param_group in optimizer.param_groups:
        param_group['lr'] = round(INIT_LR * np.power(1 - (epoch) / MAX_EPOCHES, power), 8)

def mk_grid_img(grid_step, line_thickness=1, grid_sz=(160, 192, 224)):
    grid_img = np.zeros(grid_sz)
    for j in range(0, grid_img.shape[1], grid_step):
        grid_img[:, j+line_thickness-1, :] = 1
    for i in range(0, grid_img.shape[2], grid_step):
        grid_img[:, :, i+line_thickness-1] = 1
    grid_img = grid_img[None, None, ...]
    grid_img = torch.from_numpy(grid_img).cuda()
    return grid_img

def save_checkpoint(state, save_dir='models', filename='checkpoint.pth.tar', max_model_num=8):
    torch.save(state, save_dir+filename)
    model_lists = natsorted(glob.glob(save_dir + '*'))
    while len(model_lists) > max_model_num:
        os.remove(model_lists[0])
        model_lists = natsorted(glob.glob(save_dir + '*'))

if __name__ == '__main__':
    '''
    GPU configuration
    '''
    GPU_iden = int(os.getenv('PMENET_GPU', '1'))
    GPU_num = torch.cuda.device_count()
    print('Number of GPU: ' + str(GPU_num))
    for GPU_idx in range(GPU_num):
        GPU_name = torch.cuda.get_device_name(GPU_idx)
        print('     GPU #' + str(GPU_idx) + ': ' + GPU_name)
    torch.cuda.set_device(GPU_iden)
    GPU_avai = torch.cuda.is_available()
    print('Currently using: ' + torch.cuda.get_device_name(GPU_iden))
    print('If the GPU is available? ' + str(GPU_avai))
    main()
