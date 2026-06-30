import glob
import os, losses, utils
from torch.utils.data import DataLoader
from data import datasets, trans
import numpy as np
import torch
from torchvision import transforms
import matplotlib.pyplot as plt
from natsort import natsorted
from models.LKA_JRS import SpiderNet
from models.utils import visualize_cam_pca
import torch.nn as nn

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
        self.vals = []
        self.std = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
        self.vals.append(val)
        self.std = np.std(self.vals)

def MSE_torch(x, y):
    return torch.mean((x - y) ** 2)

def MAE_torch(x, y):
    return torch.mean(torch.abs(x - y))

def main():
    atlas_dir = os.getenv('PMENET_ATLAS', '/home/gyl/DataSets/IXI_data_half/atlas.pkl')
    test_dir = os.getenv('PMENET_TEST_DIR', '/home/gyl/DataSets/IXI_data_half/Test/')
    model_idx = int(os.getenv('PMENET_MODEL_IDX', '-1'))
    max_epoch = int(os.getenv('PMENET_MAX_EPOCH', '100'))
    lr = float(os.getenv('PMENET_LR', '0.0001'))
    weights =  [1, 1, 1, 1, 0.25, 0.25, 1, 1]
    # loss weights
    model_folder = 'LKA_JRS_ncc_1_1_diffusion_1_1_seg_0.25_0.25_weakly_1_1_lr_0.0001_brain_200/'.format(
        weights[0],weights[1], weights[2],weights[3],weights[4],weights[5],weights[6],weights[7],lr,max_epoch)
    model_dir = os.getenv('PMENET_MODEL_DIR', os.path.join('experiments', model_folder))
    if 'Val' in test_dir:
        csv_name = model_folder[:-1]+'_VAL'
    else:
        csv_name = model_folder[:-1]
    dict = utils.process_label()
    if not os.path.exists('Quantitative_Results/'):
        os.makedirs('Quantitative_Results/')
    if os.path.exists('Quantitative_Results/' + csv_name + '.csv'):
        os.remove('Quantitative_Results/' + csv_name + '.csv')
    csv_writter(model_folder[:-1], 'Quantitative_Results/' + csv_name)
    line = ''
    for i in range(46):
        line = line + ',' + dict[i]
    csv_writter(line + ',' + 'non_jec', 'Quantitative_Results/' + csv_name)
    img_size = (80, 96, 112)
    model = SpiderNet(img_size, n_classes=29,channels=16)
    model_files = natsorted(os.listdir(model_dir))
    checkpoint_path = os.path.join(model_dir, model_files[model_idx])
    best_model = torch.load(checkpoint_path)['state_dict']
    print('Best models: {}'.format(model_files[model_idx]))
    best_epoch = torch.load(checkpoint_path)['epoch']
    print(f'Best epoch: {best_epoch}')
    model.load_state_dict(best_model)
    model.cuda()
    reg_model = utils.register_model(img_size, 'nearest')
    reg_model.cuda()
    test_composed = transforms.Compose([trans.Seg_norm(),
                                        trans.NumpyType((np.float32, np.int16)),
                                        ])
    test_set = datasets.IXIBrainInferDataset(glob.glob(test_dir + '*.pkl'), atlas_dir, transforms=test_composed)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=1, pin_memory=True, drop_last=True)
    eval_dsc_def = AverageMeter()
    eval_dsc_raw = AverageMeter()
    eval_hd95_def = AverageMeter()
    eval_hd95_raw = AverageMeter()
    eval_assd_def = AverageMeter()
    eval_assd_raw = AverageMeter()
    eval_dsc_segx = AverageMeter()
    eval_dsc_segy = AverageMeter()
    eval_det = AverageMeter()
    with torch.no_grad():
        stdy_idx = 0
        for data in test_loader:
            model.eval()
            data = [t.cuda() for t in data]
            x = data[0]
            y = data[1]
            x_seg = data[2]
            y_seg = data[3]
            output = model(x, y, return_enc_feats=True)
            # 解包：原输出 + 四个编码特征列表
            if len(output) == 10:
                y_moved, x_moved, flow, flow_inv, segM, segF, reg_encM, reg_encF, seg_encM, seg_encF = output
            else:
                # 回退兼容（老权重不返回特征时）
                y_moved, x_moved, flow, flow_inv, segM, segF = output
                reg_encM = reg_encF = seg_encM = seg_encF = None
            x_seg_oh = nn.functional.one_hot(x_seg.long(), num_classes=29)
            x_seg_oh = torch.squeeze(x_seg_oh, 1)
            x_seg_oh = x_seg_oh.permute(0, 4, 1, 2, 3).contiguous()
            x_segs = []
            for i in range(x_seg_oh.shape[1]):
                def_seg = reg_model([x_seg_oh[:, i:i + 1, ...].float(), flow.float()])
                x_segs.append(def_seg)
            x_segs = torch.cat(x_segs, dim=1)
            def_out = torch.argmax(x_segs, dim=1, keepdim=True)
            del x_segs, x_seg_oh
            tar = y.detach().cpu().numpy()[0, 0, :, :, :]
            jac_det = utils.jacobian_determinant_vxm(flow.detach().cpu().numpy()[0, :, :, :, :])
            line = utils.dice_val_substruct(def_out.long(), y_seg.long(), stdy_idx)
            line = line + ',' + str(np.sum(jac_det <= 0)/np.prod(tar.shape))
            csv_writter(line, 'Quantitative_Results/' + csv_name)
            eval_det.update(np.sum(jac_det <= 0) / np.prod(tar.shape), x.size(0))

            # dsc_trans = utils.dice_val(def_out.long(), y_seg.long(), 46)
            dsc_trans = utils.dice_val_VOI(def_out.long(), y_seg.long())
            hd95_trans = utils.hd95_val_VOI(def_out.long(), y_seg.long())
            assd_trans = utils.assd_val_VOI(def_out.long(), y_seg.long())
            # dsc_raw = utils.dice_val(x_seg.long(), y_seg.long(), 46)
            dsc_raw = utils.dice_val_VOI(x_seg.long(), y_seg.long())
            hd95_raw = utils.hd95_val_VOI(x_seg.long(), y_seg.long())
            assd_raw = utils.assd_val_VOI(x_seg.long(), y_seg.long())

            pred_segx = torch.argmax(output[4], dim=1, keepdim=True)  # 形状: (1, 1, 80, 92, 112)
            pred_segy = torch.argmax(output[5], dim=1, keepdim=True)  # 形状: (1, 1, 80, 92, 112)
            # utils.visualize_mid_slice(pred_segx,x_seg, 2)
            print(np.unique(pred_segx.detach().cpu().numpy()))
            print(np.unique(pred_segy.detach().cpu().numpy()))
            dsc_segx = utils.dice_val_VOI(pred_segx, x_seg.long())
            dsc_segy = utils.dice_val_VOI(pred_segy, y_seg.long())

            print('Trans dsc: {:.4f}, Raw dsc: {:.4f}'.format(dsc_trans.item(),dsc_raw.item()))
            print('Trans hd95: {:.4f}, Raw hd95: {:.4f}'.format(hd95_trans.item(),hd95_raw.item()))
            print('Trans assd: {:.4f}, Raw assd: {:.4f}'.format(assd_trans.item(),assd_raw.item()))
            print('SegX dsc: {:.4f}, SegY dsc: {:.4f}'.format(dsc_segx.item(),dsc_segy.item()))
            eval_dsc_def.update(dsc_trans.item(), x.size(0))
            eval_dsc_raw.update(dsc_raw.item(), x.size(0))
            eval_hd95_def.update(hd95_trans.item(), x.size(0))
            eval_hd95_raw.update(hd95_raw.item(), x.size(0))
            eval_assd_def.update(assd_trans.item(), x.size(0))
            eval_assd_raw.update(assd_raw.item(), x.size(0))
            eval_dsc_segx.update(dsc_segx.item(), x.size(0))
            eval_dsc_segy.update(dsc_segy.item(), x.size(0))

            # ============ 可视化与保存编码阶段多尺度特征（PCA） ============
            if os.getenv('PMENET_SAVE_FEATURES', '0') == '1':
                try:
                    save_root = os.getenv('PMENET_FEATURE_DIR', "features/PME_ShaEnc_enc_pca")
                    sample_dir = os.path.join(save_root, f"sample_{stdy_idx:04d}")
                    os.makedirs(sample_dir, exist_ok=True)

                    # 四个列表分别保存到子目录
                    if reg_encM is not None:
                        out_dir = os.path.join(sample_dir, "reg_encM")
                        os.makedirs(out_dir, exist_ok=True)
                        # reg_encM: 4 层 → M1..M4
                        for i, fm in enumerate(reg_encM, start=1):
                            visualize_cam_pca([fm], title=f"M{i}", n_components=3, slice_dim=-1, save_dir=out_dir, target_scale_idx=0)
                    if reg_encF is not None:
                        out_dir = os.path.join(sample_dir, "reg_encF")
                        os.makedirs(out_dir, exist_ok=True)
                        for i, fm in enumerate(reg_encF, start=1):
                            visualize_cam_pca([fm], title=f"F{i}", n_components=3, slice_dim=-1, save_dir=out_dir, target_scale_idx=0)
                    if seg_encM is not None:
                        out_dir = os.path.join(sample_dir, "seg_encM")
                        os.makedirs(out_dir, exist_ok=True)
                        # seg_encM: 5 层 → segM0..segM4
                        for i, fm in enumerate(seg_encM):
                            visualize_cam_pca([fm], title=f"segM{i}", n_components=3, slice_dim=-1, save_dir=out_dir, target_scale_idx=0)
                    if seg_encF is not None:
                        out_dir = os.path.join(sample_dir, "seg_encF")
                        os.makedirs(out_dir, exist_ok=True)
                        for i, fm in enumerate(seg_encF):
                            visualize_cam_pca([fm], title=f"segF{i}", n_components=3, slice_dim=-1, save_dir=out_dir, target_scale_idx=0)
                except Exception as e:
                    print(f"[warn] PCA特征可视化失败：{e}")

            stdy_idx += 1
        print('Deformed DSC: {:.3f} +- {:.3f}, Affine DSC: {:.3f} +- {:.3f}'.format(eval_dsc_def.avg,
                                                                                    eval_dsc_def.std,
                                                                                    eval_dsc_raw.avg,
                                                                                    eval_dsc_raw.std))
        print('Deformed HD95: {:.3f} +- {:.3f}, Affine HD95: {:.3f} +- {:.3f}'.format(eval_hd95_def.avg,
                                                                                    eval_hd95_def.std,
                                                                                    eval_hd95_raw.avg,
                                                                                    eval_hd95_raw.std))
        print('Deformed ASSD: {:.3f} +- {:.3f}, Affine ASSD: {:.3f} +- {:.3f}'.format(eval_assd_def.avg,
                                                                                    eval_assd_def.std,
                                                                                    eval_assd_raw.avg,
                                                                                    eval_assd_raw.std))
        print('SegX DSC: {:.3f} +- {:.3f}, SegY DSC: {:.3f} +- {:.3f}'.format(eval_dsc_segx.avg,
                                                                                    eval_dsc_segx.std,
                                                                                    eval_dsc_segy.avg,
                                                                                    eval_dsc_segy.std))
        print('deformed det: {}, std: {}'.format(eval_det.avg, eval_det.std))

def csv_writter(line, name):
    with open(name+'.csv', 'a') as file:
        file.write(line)
        file.write('\n')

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
