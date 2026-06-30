import math
import numpy as np
import torch.nn.functional as F
import torch, sys
from torch import nn
import pystrum.pynd.ndutils as nd
from scipy.ndimage import gaussian_filter
from monai.metrics import HausdorffDistanceMetric,compute_average_surface_distance
import nibabel as nib
import matplotlib.pyplot as plt
import numpy as np
import torch
import os
from matplotlib.colors import ListedColormap, BoundaryNorm

def save_deformation_field_nii(flow, save_dir, title="flow", affine=None, rotate_k=1):
    """
    Save deformation field to one NIfTI file (no per-axis split).
    Expected `flow` shape: (B, 3, H, W, D) or (3, H, W, D).
    """
    if affine is None:
        affine = np.eye(4, dtype=np.float32)

    if isinstance(flow, torch.Tensor):
        flow_np = flow.detach().cpu().float().numpy()
    else:
        flow_np = np.asarray(flow, dtype=np.float32)

    # Normalize shape to (B, 3, H, W, D)
    if flow_np.ndim == 4:
        if flow_np.shape[0] != 3:
            raise ValueError(f"Unsupported flow shape {flow_np.shape}, expected (3,H,W,D) or (B,3,H,W,D)")
        flow_np = flow_np[None, ...]
    if flow_np.ndim != 5 or flow_np.shape[1] != 3:
        raise ValueError(f"Unsupported flow shape {flow_np.shape}, expected (B,3,H,W,D)")

    os.makedirs(save_dir, exist_ok=True)

    # Keep orientation consistent with previous RGB saving logic (rot90 on H-W plane).
    if rotate_k != 0:
        flow_np = np.rot90(flow_np, k=rotate_k, axes=(2, 3))

    # Save one NIfTI with shape (B, H, W, D, 3)
    # This preserves batch + vector-channel information in a single file.
    flow_nii = np.transpose(flow_np, (0, 2, 3, 4, 1))
    nib.save(nib.Nifti1Image(flow_nii, affine), os.path.join(save_dir, f"{title}.nii.gz"))


def _extract_mid_slice(tensor_5d):
    """
    Extract the middle slice along D from a (B, C, H, W, D) tensor.
    Returns a numpy array with shape (C, H, W).
    """
    if not isinstance(tensor_5d, torch.Tensor):
        raise TypeError("Input must be a torch.Tensor.")
    if tensor_5d.dim() != 5:
        raise ValueError(f"Expected shape (B, C, H, W, D), got {tuple(tensor_5d.shape)}")
    if tensor_5d.shape[0] < 1:
        raise ValueError("Batch size must be >= 1.")

    slice_idx = tensor_5d.size(-1) // 2
    return tensor_5d[0, :, :, :, slice_idx].detach().cpu().numpy()


def visualization_warped_moving_img(img, save_dir="./", title="img", cmap="gray", dpi=300, rotate_k=1):
    """
    Save middle-D slice from (B, C, H, W, D) image tensor as a 2D image.
    Direction is kept the same as deformation field NIfTI saving (no rotation).
    """
    img_slice = _extract_mid_slice(img)
    # Single-channel visualization by default
    img_2d = img_slice[0] if img_slice.shape[0] >= 1 else img_slice.squeeze()
    if rotate_k != 0:
        img_2d = np.rot90(img_2d, k=rotate_k)

    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{title}.png")

    fig = plt.figure(figsize=(12, 12), dpi=180)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img_2d, cmap=cmap)
    ax.axis("off")
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight", pad_inches=0, transparent=False)
    plt.close(fig)


def visualize_segmentation_label(seg, save_dir="./", title="seg", colormap="jet", dpi=300, num_classes=29,
                                 target_class=None, rotate_k=1, background_black=False):
    """
    Save middle-D slice from (B, C, H, W, D) segmentation tensor as a class map.
    Direction is kept the same as deformation field NIfTI saving (no rotation).
    """
    seg_slice = _extract_mid_slice(seg)

    if seg_slice.shape[0] == 1:
        seg_2d = seg_slice[0]
    else:
        # If multi-channel logits/one-hot is provided, recover class index map.
        seg_2d = np.argmax(seg_slice, axis=0)

    if target_class is not None:
        seg_2d = (seg_2d == target_class).astype(np.uint8)

    if rotate_k != 0:
        seg_2d = np.rot90(seg_2d, k=rotate_k)

    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{title}.png")

    fig = plt.figure(figsize=(12, 12), dpi=180)
    ax = fig.add_axes([0, 0, 1, 1])
    unique_vals = np.unique(seg_2d)
    is_binary = np.all(np.isin(unique_vals, [0, 1]))
    if is_binary:
        # Match requested style: deep-blue background + red foreground.
        binary_cmap = ListedColormap(["#0b1f6a", "#b22222"])
        norm = BoundaryNorm([-0.5, 0.5, 1.5], binary_cmap.N)
        ax.imshow(seg_2d, cmap=binary_cmap, norm=norm, interpolation="nearest")
    else:
        cmap = plt.get_cmap(colormap, num_classes)
        if background_black:
            # Force class-0 (background) to render as black while keeping other class colors.
            colors = cmap(np.arange(num_classes))
            colors[0] = np.array([0.0, 0.0, 0.0, 1.0])
            cmap = ListedColormap(colors)
        ax.imshow(seg_2d, cmap=cmap, vmin=0, vmax=num_classes - 1, interpolation="nearest")
    ax.axis("off")
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight", pad_inches=0, transparent=False)
    plt.close(fig)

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

def pad_image(img, target_size):
    rows_to_pad = max(target_size[0] - img.shape[2], 0)
    cols_to_pad = max(target_size[1] - img.shape[3], 0)
    slcs_to_pad = max(target_size[2] - img.shape[4], 0)
    padded_img = F.pad(img, (0, slcs_to_pad, 0, cols_to_pad, 0, rows_to_pad), "constant", 0)
    return padded_img

class SpatialTransformer(nn.Module):
    """
    N-D Spatial Transformer
    """

    def __init__(self, size, mode='bilinear'):
        super().__init__()

        self.mode = mode

        # create sampling grid
        vectors = [torch.arange(0, s) for s in size]
        grids = torch.meshgrid(vectors)
        grid = torch.stack(grids)
        grid = torch.unsqueeze(grid, 0)
        grid = grid.type(torch.FloatTensor).cuda()

        # registering the grid as a buffer cleanly moves it to the GPU, but it also
        # adds it to the state dict. this is annoying since everything in the state dict
        # is included when saving weights to disk, so the models files are way bigger
        # than they need to be. so far, there does not appear to be an elegant solution.
        # see: https://discuss.pytorch.org/t/how-to-register-buffer-without-polluting-state-dict
        self.register_buffer('grid', grid)

    def forward(self, src, flow):
        # new locations
        new_locs = self.grid + flow
        shape = flow.shape[2:]

        # need to normalize grid values to [-1, 1] for resampler
        for i in range(len(shape)):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)

        # move channels dim to last position
        # also not sure why, but the channels need to be reversed
        if len(shape) == 2:
            new_locs = new_locs.permute(0, 2, 3, 1)
            new_locs = new_locs[..., [1, 0]]
        elif len(shape) == 3:
            new_locs = new_locs.permute(0, 2, 3, 4, 1)
            new_locs = new_locs[..., [2, 1, 0]]

        return F.grid_sample(src, new_locs, align_corners=True, mode=self.mode)

class register_model(nn.Module):
    def __init__(self, img_size=(64, 256, 256), mode='bilinear'):
        super(register_model, self).__init__()
        self.spatial_trans = SpatialTransformer(img_size, mode)

    def forward(self, x):
        img = x[0].cuda()
        flow = x[1].cuda()
        out = self.spatial_trans(img, flow)
        return out

def dice_val(y_pred, y_true, num_clus):
    y_pred = nn.functional.one_hot(y_pred, num_classes=num_clus)
    y_pred = torch.squeeze(y_pred, 1)
    y_pred = y_pred.permute(0, 4, 1, 2, 3).contiguous()
    y_true = nn.functional.one_hot(y_true, num_classes=num_clus)
    y_true = torch.squeeze(y_true, 1)
    y_true = y_true.permute(0, 4, 1, 2, 3).contiguous()
    intersection = y_pred * y_true
    intersection = intersection.sum(dim=[2, 3, 4])
    union = y_pred.sum(dim=[2, 3, 4]) + y_true.sum(dim=[2, 3, 4])
    dsc = (2.*intersection) / (union + 1e-5)
    return torch.mean(torch.mean(dsc, dim=1))

def dice_val_VOI(y_pred, y_true):
    VOI_lbls = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 21, 22, 23, 25, 26, 27, 28, 29, 30, 31, 32, 34, 36]
    VOI_lbls = [1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 21, 22, 23, 25, 26, 27, 28, 29, 30, 31, 32,
                34, 36]
    # 30r
    VOI_lbls = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29]
    # 29r
    VOI_lbls = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28]
    # 27r
    # VOI_lbls = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26]
    # 25r
    # VOI_lbls = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
    pred = y_pred.detach().cpu().numpy()[0, 0, ...]
    true = y_true.detach().cpu().numpy()[0, 0, ...]
    DSCs = np.zeros((len(VOI_lbls), 1))
    idx = 0
    for i in VOI_lbls:
        pred_i = pred == i
        true_i = true == i
        intersection = pred_i * true_i
        intersection = np.sum(intersection)
        union = np.sum(pred_i) + np.sum(true_i)
        dsc = (2.*intersection) / (union + 1e-5)
        DSCs[idx] =dsc
        idx += 1
    return np.mean(DSCs)


def hd95_val_VOI(y_pred, y_true, spacing=None):
    """
    计算指定类别列表的HD95平均值（使用MONAI库）
    Args:
        y_pred: 预测标签张量，形状应为 (B, C, D, H, W)，如(1,1,80,96,112)
        y_true: 真实标签张量，形状同上
        spacing: 物理间距（如(z, y, x)，单位mm），默认None为像素距离
    Returns:
        所有类别HD95的平均值
    """
    # --------------------------
    # 1. 确定需要评估的类别（去重，保留最后一次定义）
    # --------------------------
    VOI_lbls = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28]

    # --------------------------
    # 2. 初始化MONAI的HD95计算器
    # --------------------------
    hd_metric = HausdorffDistanceMetric(
        include_background=False,  # 已二值化，无需包含背景
        percentile=95.0,          # 计算95%分位数
    )

    # --------------------------
    # 3. 确保输入是GPU/CPU一致的张量
    # --------------------------
    device = y_pred.device
    y_pred = y_pred.to(device)
    y_true = y_true.to(device)

    hd_scores = []  # 存储每个类别的HD95

    # --------------------------
    # 4. 逐类计算HD95
    # --------------------------
    for i in VOI_lbls:
        # ① 生成第i类的二值掩码（转为float32，MONAI要求）
        pred_i = (y_pred == i).float()  # 形状保持(B, C, D, H, W)
        true_i = (y_true == i).float()

        # ② 处理空掩码（全为0的情况，避免计算错误）
        if not torch.any(pred_i) or not torch.any(true_i):
            hd_scores.append(0.0)  # 空掩码时赋0（或根据需求设为惩罚值）
            continue

        # ③ 重置metric（每次计算新类别前清空状态）
        hd_metric.reset()

        # ④ 输入到metric（MONAI要求输入为批次张量）
        hd_metric(pred_i, true_i)

        # ⑤ 计算当前类别的HD95
        hd_value = 2 * hd_metric.aggregate().item()  # 转为Python数值
        hd_scores.append(hd_value)

    # --------------------------
    # 5. 返回所有类别的平均值
    # --------------------------
    return np.mean(hd_scores) if hd_scores else 0.0

def assd_val_VOI(y_pred, y_true, spacing=None):
    """
    计算指定类别列表的HD95平均值（使用MONAI库）
    Args:
        y_pred: 预测标签张量，形状应为 (B, C, D, H, W)，如(1,1,80,96,112)
        y_true: 真实标签张量，形状同上
        spacing: 物理间距（如(z, y, x)，单位mm），默认None为像素距离
    Returns:
        所有类别HD95的平均值
    """
    # --------------------------
    # 1. 确定需要评估的类别（去重，保留最后一次定义）
    # --------------------------
    VOI_lbls = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28]

    # --------------------------
    # 3. 确保输入是GPU/CPU一致的张量
    # --------------------------
    device = y_pred.device
    y_pred = y_pred.to(device)
    y_true = y_true.to(device)

    assd_scores = []  # 存储每个类别的HD95

    # --------------------------
    # 4. 逐类计算HD95
    # --------------------------
    for i in VOI_lbls:
        # ① 生成第i类的二值掩码（转为float32，MONAI要求）
        pred_i = (y_pred == i).float()  # 形状保持(B, C, D, H, W)
        true_i = (y_true == i).float()

        # ② 处理空掩码（全为0的情况，避免计算错误）
        if not torch.any(pred_i) or not torch.any(true_i):
            assd_scores.append(0.0)  # 空掩码时赋0（或根据需求设为惩罚值）
            continue

        distance_ASSD = 2*compute_average_surface_distance(symmetric=True, y_pred=pred_i, y=true_i)

        assd_scores.append(distance_ASSD.item())

    # --------------------------
    # 5. 返回所有类别的平均值
    # --------------------------
    return np.mean(assd_scores) if assd_scores else 0.0

import matplotlib.pyplot as plt

def visualize_mid_slice(pred_segx, pred_segy, slice_axis=2):
    """
    可视化分割结果第三维度（深度维度）的中间切片
    Args:
        pred_segx: 分割结果张量，形状 (1,1,80,92,112)
        pred_segy: 分割结果张量，形状同上
        slice_axis: 第三维度（深度）对应的轴索引，这里是2（因为形状是(B,C,D,H,W)）
    """
    # --------------------------
    # 1. 计算第三维度（深度）的中间切片索引
    # --------------------------
    depth_size = pred_segx.shape[slice_axis]  # 第三维度尺寸：80
    mid_slice_idx = depth_size // 2  # 中间切片索引：40（0开始计数）
    print(f"可视化第三维度中间切片，索引：{mid_slice_idx}（总深度：{depth_size}）")

    # --------------------------
    # 2. 提取中间切片（转为2D数组）
    # --------------------------
    # 提取逻辑：取batch=0、channel=0、depth=mid_slice_idx的切片，形状从(1,1,80,92,112)→(92,112)
    # 注意：先将GPU张量移到CPU，再转为NumPy数组
    segx_mid_slice = pred_segx[0, 0, mid_slice_idx, ...].cpu().numpy()  # (92,112)
    segy_mid_slice = pred_segy[0, 0, mid_slice_idx, ...].cpu().numpy()  # (92,112)

    # --------------------------
    # 3. 绘制可视化图（对比显示segx和segy）
    # --------------------------
    plt.rcParams['figure.figsize'] = (12, 5)  # 设置图大小
    fig, (ax1, ax2) = plt.subplots(1, 2)  # 1行2列布局

    # 3.1 绘制pred_segx中间切片
    im1 = ax1.imshow(segx_mid_slice, cmap='tab20')  # tab20适合多类别（20类，可覆盖你的需求）
    ax1.set_title(f'pred_segx - 第三维度中间切片（索引{mid_slice_idx}）', fontsize=10)
    ax1.set_xlabel('Width (112)', fontsize=8)
    ax1.set_ylabel('Height (92)', fontsize=8)
    # 添加颜色条（标注类别）
    cbar1 = plt.colorbar(im1, ax=ax1, shrink=0.8)
    cbar1.set_label('分割类别标签', fontsize=8)

    # 3.2 绘制pred_segy中间切片
    im2 = ax2.imshow(segy_mid_slice, cmap='tab20')
    ax2.set_title(f'pred_segy - 第三维度中间切片（索引{mid_slice_idx}）', fontsize=10)
    ax2.set_xlabel('Width (112)', fontsize=8)
    ax2.set_ylabel('Height (92)', fontsize=8)
    # 添加颜色条
    cbar2 = plt.colorbar(im2, ax=ax2, shrink=0.8)
    cbar2.set_label('分割类别标签', fontsize=8)

    # 调整布局，避免重叠
    plt.tight_layout()
    # 显示图像（若在脚本中运行，需加plt.show()；若在Notebook中可省略）
    plt.show()

    # （可选）保存图像到本地
    fig.savefig('seg_mid_slice_visualization.png', dpi=300, bbox_inches='tight')
    print("可视化结果已保存为 seg_mid_slice_visualization.png")



def jacobian_determinant_vxm(disp):
    """
    jacobian determinant of a displacement field.
    NB: to compute the spatial gradients, we use np.gradient.
    Parameters:
        disp: 2D or 3D displacement field of size [*vol_shape, nb_dims],
              where vol_shape is of len nb_dims
    Returns:
        jacobian determinant (scalar)
    """

    # check inputs
    disp = disp.transpose(1, 2, 3, 0)
    volshape = disp.shape[:-1]
    nb_dims = len(volshape)
    assert len(volshape) in (2, 3), 'flow has to be 2D or 3D'

    # compute grid
    grid_lst = nd.volsize2ndgrid(volshape)
    grid = np.stack(grid_lst, len(volshape))

    # compute gradients
    J = np.gradient(disp + grid)

    # 3D glow
    if nb_dims == 3:
        dx = J[0]
        dy = J[1]
        dz = J[2]

        # compute jacobian components
        Jdet0 = dx[..., 0] * (dy[..., 1] * dz[..., 2] - dy[..., 2] * dz[..., 1])
        Jdet1 = dx[..., 1] * (dy[..., 0] * dz[..., 2] - dy[..., 2] * dz[..., 0])
        Jdet2 = dx[..., 2] * (dy[..., 0] * dz[..., 1] - dy[..., 1] * dz[..., 0])

        return Jdet0 - Jdet1 + Jdet2

    else:  # must be 2

        dfdx = J[0]
        dfdy = J[1]

        return dfdx[..., 0] * dfdy[..., 1] - dfdy[..., 0] * dfdx[..., 1]

import re
def process_label():
    #process labeling information for FreeSurfer
    seg_table = [0, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 24, 26,
                          28, 30, 31, 41, 42, 43, 44, 46, 47, 49, 50, 51, 52, 53, 54, 58, 60, 62,
                          63, 72, 77, 80, 85, 251, 252, 253, 254, 255]


    label_info = os.path.join(os.path.dirname(__file__), 'label_info.txt')
    file1 = open(label_info, 'r')
    Lines = file1.readlines()
    dict = {}
    seg_i = 0
    seg_look_up = []
    for seg_label in seg_table:
        for line in Lines:
            line = re.sub(' +', ' ',line).split(' ')
            try:
                int(line[0])
            except:
                continue
            if int(line[0]) == seg_label:
                seg_look_up.append([seg_i, int(line[0]), line[1]])
                dict[seg_i] = line[1]
        seg_i += 1
    return dict

def write2csv(line, name):
    with open(name+'.csv', 'a') as file:
        file.write(line)
        file.write('\n')

def dice_val_substruct(y_pred, y_true, std_idx):
    with torch.no_grad():
        y_pred = nn.functional.one_hot(y_pred, num_classes=46)
        y_pred = torch.squeeze(y_pred, 1)
        y_pred = y_pred.permute(0, 4, 1, 2, 3).contiguous()
        y_true = nn.functional.one_hot(y_true, num_classes=46)
        y_true = torch.squeeze(y_true, 1)
        y_true = y_true.permute(0, 4, 1, 2, 3).contiguous()
    y_pred = y_pred.detach().cpu().numpy()
    y_true = y_true.detach().cpu().numpy()

    line = 'p_{}'.format(std_idx)
    for i in range(46):
        pred_clus = y_pred[0, i, ...]
        true_clus = y_true[0, i, ...]
        intersection = pred_clus * true_clus
        intersection = intersection.sum()
        union = pred_clus.sum() + true_clus.sum()
        dsc = (2.*intersection) / (union + 1e-5)
        line = line+','+str(dsc)
    return line

def dice(y_pred, y_true, ):
    intersection = y_pred * y_true
    intersection = np.sum(intersection)
    union = np.sum(y_pred) + np.sum(y_true)
    dsc = (2.*intersection) / (union + 1e-5)
    return dsc

def smooth_seg(binary_img, sigma=1.5, thresh=0.4):
    binary_img = gaussian_filter(binary_img.astype(np.float32()), sigma=sigma)
    binary_img = binary_img > thresh
    return binary_img

def get_mc_preds(net, inputs, mc_iter: int = 25):
    """Convenience fn. for MC integration for uncertainty estimation.
    Args:
        net: DIP models (can be standard, MFVI or MCDropout)
        inputs: input to net
        mc_iter: number of MC samples
        post_processor: process output of net before computing loss (e.g. downsampler in SR)
        mask: multiply output and target by mask before computing loss (for inpainting)
    """
    img_list = []
    flow_list = []
    with torch.no_grad():
        for _ in range(mc_iter):
            img, flow = net(inputs)
            img_list.append(img)
            flow_list.append(flow)
    return img_list, flow_list

def calc_uncert(tar, img_list):
    sqr_diffs = []
    for i in range(len(img_list)):
        sqr_diff = (img_list[i] - tar)**2
        sqr_diffs.append(sqr_diff)
    uncert = torch.mean(torch.cat(sqr_diffs, dim=0)[:], dim=0, keepdim=True)
    return uncert

def calc_error(tar, img_list):
    sqr_diffs = []
    for i in range(len(img_list)):
        sqr_diff = (img_list[i] - tar)**2
        sqr_diffs.append(sqr_diff)
    uncert = torch.mean(torch.cat(sqr_diffs, dim=0)[:], dim=0, keepdim=True)
    return uncert

def get_mc_preds_w_errors(net, inputs, target, mc_iter: int = 25):
    """Convenience fn. for MC integration for uncertainty estimation.
    Args:
        net: DIP models (can be standard, MFVI or MCDropout)
        inputs: input to net
        mc_iter: number of MC samples
        post_processor: process output of net before computing loss (e.g. downsampler in SR)
        mask: multiply output and target by mask before computing loss (for inpainting)
    """
    img_list = []
    flow_list = []
    MSE = nn.MSELoss()
    err = []
    with torch.no_grad():
        for _ in range(mc_iter):
            img, flow = net(inputs)
            img_list.append(img)
            flow_list.append(flow)
            err.append(MSE(img, target).item())
    return img_list, flow_list, err

def get_diff_mc_preds(net, inputs, mc_iter: int = 25):
    """Convenience fn. for MC integration for uncertainty estimation.
    Args:
        net: DIP models (can be standard, MFVI or MCDropout)
        inputs: input to net
        mc_iter: number of MC samples
        post_processor: process output of net before computing loss (e.g. downsampler in SR)
        mask: multiply output and target by mask before computing loss (for inpainting)
    """
    img_list = []
    flow_list = []
    disp_list = []
    with torch.no_grad():
        for _ in range(mc_iter):
            img, _, flow, disp = net(inputs)
            img_list.append(img)
            flow_list.append(flow)
            disp_list.append(disp)
    return img_list, flow_list, disp_list

def uncert_regression_gal(img_list, reduction = 'mean'):
    img_list = torch.cat(img_list, dim=0)
    mean = img_list[:,:-1].mean(dim=0, keepdim=True)
    ale = img_list[:,-1:].mean(dim=0, keepdim=True)
    epi = torch.var(img_list[:,:-1], dim=0, keepdim=True)
    #if epi.shape[1] == 3:
    epi = epi.mean(dim=1, keepdim=True)
    uncert = ale + epi
    if reduction == 'mean':
        return ale.mean().item(), epi.mean().item(), uncert.mean().item()
    elif reduction == 'sum':
        return ale.sum().item(), epi.sum().item(), uncert.sum().item()
    else:
        return ale.detach(), epi.detach(), uncert.detach()

def uceloss(errors, uncert, n_bins=15, outlier=0.0, range=None):
    device = errors.device
    if range == None:
        bin_boundaries = torch.linspace(uncert.min().item(), uncert.max().item(), n_bins + 1, device=device)
    else:
        bin_boundaries = torch.linspace(range[0], range[1], n_bins + 1, device=device)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    errors_in_bin_list = []
    avg_uncert_in_bin_list = []
    prop_in_bin_list = []

    uce = torch.zeros(1, device=device)
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # Calculated |uncertainty - error| in each bin
        in_bin = uncert.gt(bin_lower.item()) * uncert.le(bin_upper.item())
        prop_in_bin = in_bin.float().mean()  # |Bm| / n
        prop_in_bin_list.append(prop_in_bin)
        if prop_in_bin.item() > outlier:
            errors_in_bin = errors[in_bin].float().mean()  # err()
            avg_uncert_in_bin = uncert[in_bin].mean()  # uncert()
            uce += torch.abs(avg_uncert_in_bin - errors_in_bin) * prop_in_bin

            errors_in_bin_list.append(errors_in_bin)
            avg_uncert_in_bin_list.append(avg_uncert_in_bin)

    err_in_bin = torch.tensor(errors_in_bin_list, device=device)
    avg_uncert_in_bin = torch.tensor(avg_uncert_in_bin_list, device=device)
    prop_in_bin = torch.tensor(prop_in_bin_list, device=device)

    return uce, err_in_bin, avg_uncert_in_bin, prop_in_bin
