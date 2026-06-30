import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from typing import List
import os
import torch.nn.functional as F  # 用于3D上采样


def ensure_dir(directory: str):
    """确保保存目录存在，不存在则创建"""
    if not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)
        print(f"创建保存目录：{directory}")
    else:
        print(f"保存目录已存在：{directory}")

def visualize_cam_pca(
        feature_maps: List[torch.Tensor],
        title: str = 'reg',
        n_components: int = 3,
        slice_dim: int = -1,  # 切片维度（默认最后一个维度D）
        save_dir: str = '/home/gyl/Pictures',  # 保存目录
        target_scale_idx: int = 0,  # 目标尺度索引（0表示1倍尺寸，即原始大小）
        show: bool = False  # 是否在保存后显示图像（默认不显示）
):
    """
    使用PCA降维可视化多尺度特征图，将所有特征上采样回1倍尺寸并保存

    Args:
        feature_maps: 特征图列表，每个元素为5D张量 (B, C, H, W, D)
                      （B=1，C=通道数，H=高度，W=宽度，D=深度；按1倍→1/2→1/4→1/8顺序排列）
        title: 可视化标题（同时作为保存文件名前缀）
        n_components: PCA降维维度（1=热力图，3=RGB伪彩色）
        slice_dim: 切片维度（默认-1即D维度）
        save_dir: 图像保存目录（默认/home/gyl/Pictures）
        target_scale_idx: 目标尺度索引（0对应1倍尺寸，从feature_maps中提取目标尺寸）
    """
    # --------------------------
    # 1. 初始化配置（目录创建、目标尺寸获取）
    # --------------------------
    ensure_dir(save_dir)  # 确保保存目录存在

    # 输入校验：特征图格式、批量大小、目标尺度有效性
    for i, fm in enumerate(feature_maps):
        if fm.dim() != 5:
            raise ValueError(f"特征图{i + 1}需为5D张量(B,C,H,W,D)，当前维度：{fm.dim()}")
        if fm.shape[0] != 1:
            raise ValueError(f"批量大小B需为1，当前B：{fm.shape[0]}")
    if target_scale_idx >= len(feature_maps):
        raise ValueError(f"目标尺度索引{target_scale_idx}超出特征图列表长度{len(feature_maps)}")

    # 获取目标尺寸（1倍尺寸，从target_scale_idx对应的特征图提取）
    target_fm = feature_maps[target_scale_idx]
    _, _, target_H, target_W, target_D = target_fm.shape  # 目标尺寸：(H,W,D)
    print(f"目标1倍尺寸：H={target_H}, W={target_W}, D={target_D}")

    # --------------------------
    # 2. 创建子图（多尺度特征对比，均上采样到1倍尺寸）
    # --------------------------
    num_maps = len(feature_maps)
    fig, axes = plt.subplots(1, num_maps, figsize=(8 * num_maps, 8))  # 扩大画布，适配1倍尺寸
    if num_maps == 1:
        axes = [axes]  # 单特征图时确保可迭代

    # --------------------------
    # 3. 逐张处理多尺度特征（PCA→上采样→切片→可视化）
    # --------------------------
    for idx, fm in enumerate(feature_maps):
        # --------------------------
        # 3.1 解析当前特征图维度（多尺度）
        # --------------------------
        B, C, curr_H, curr_W, curr_D = fm.shape
        # 计算当前尺度相对于1倍的比例（用于标题标注）
        scale_ratio = f"1/{2 ** idx}x" if idx <= 3 else f"{1 / (2 ** idx):.2f}x"
        print(f"\n处理特征图{idx + 1}（{scale_ratio}）：")
        print(f"  原始尺寸：H={curr_H}, W={curr_W}, D={curr_D}")

        # 去除批量维度，转移到CPU
        fm_cpu = fm.squeeze(0).detach().cpu()  # 形状：(C, curr_H, curr_W, curr_D)

        # --------------------------
        # 3.2 PCA降维（通道→低维特征）
        # --------------------------
        if C < n_components:
            raise ValueError(f"通道数C={C} < 降维维度{n_components}，请减少n_components")

        # 展平空间维度：(C, curr_H, curr_W, curr_D) → (C, curr_H*curr_W*curr_D) → (curr_H*curr_W*curr_D, C)
        spatial_flat = fm_cpu.view(C, -1).permute(1, 0).numpy()
        # PCA降维
        pca = PCA(n_components=n_components, whiten=True)
        pca_feats = pca.fit_transform(spatial_flat)  # 形状：(curr_H*curr_W*curr_D, n_components)
        print(f"  PCA降维后：{pca_feats.shape}（空间位置数 × 降维维度）")

        # --------------------------
        # 3.3 重塑为3D空间结构 + 上采样到1倍尺寸
        # --------------------------
        # 1. 重塑为当前尺度的3D结构：(curr_H*curr_W*curr_D, n_components) → (curr_H, curr_W, curr_D, n_components)
        pca_3d_curr = pca_feats.reshape(curr_H, curr_W, curr_D, n_components)
        # 2. 转为PyTorch张量（适配3D上采样）：(n_components, curr_D, curr_H, curr_W)（插值函数要求格式：N,C,D,H,W）
        pca_tensor = torch.tensor(pca_3d_curr).permute(3, 2, 0, 1).unsqueeze(
            0).float()  # (1, n_components, curr_D, curr_H, curr_W)
        # 3. 3D上采样到目标尺寸（三线性插值，适合连续特征）
        upsampled_tensor = F.interpolate(
            pca_tensor,
            size=(target_D, target_H, target_W),  # 插值目标尺寸：(D,H,W)（适配F.interpolate的size顺序）
            mode='trilinear',
            align_corners=True  # 边缘对齐，保证上采样后空间位置准确
        )
        # 4. 转回NumPy数组并恢复维度顺序：(1, n_components, target_D, target_H, target_W) → (target_H, target_W, target_D, n_components)
        pca_3d_up = upsampled_tensor.squeeze(0).permute(2, 3, 1, 0).numpy()
        print(f"  上采样后尺寸：H={pca_3d_up.shape[0]}, W={pca_3d_up.shape[1]}, D={pca_3d_up.shape[2]}")

        # --------------------------
        # 3.4 归一化 + 取中间切片（上采样后的D维度）
        # --------------------------
        # 归一化到[0,1]（适配可视化）
        pca_3d_norm = (pca_3d_up - pca_3d_up.min()) / (pca_3d_up.max() - pca_3d_up.min() + 1e-8)
        # 取目标D维度的中间切片（上采样后D=target_D）
        slice_idx = target_D // 2
        pca_slice = pca_3d_norm[..., slice_idx, :]  # 形状：(target_H, target_W, n_components)
        print(f"  切片信息：D={target_D}→中间索引{slice_idx}，切片尺寸={pca_slice.shape}")

        # --------------------------
        # 3.5 可视化（适配降维维度）
        # --------------------------
        ax = axes[idx]
        # 顺时针旋转90度（np.rot90 默认逆时针；k=3 等价于顺时针90°）
        if n_components == 1:
            rotated = np.rot90(pca_slice.squeeze(-1), k=3, axes=(0, 1))
            im = ax.imshow(rotated, cmap='jet', aspect='auto')
            cbar = fig.colorbar(im, ax=ax, shrink=0.6)
            cbar.set_label('PCA Feature Value', fontsize=12)
        elif n_components == 3:
            rotated = np.rot90(pca_slice, k=3, axes=(0, 1))
            ax.imshow(rotated, aspect='auto')
        else:
            raise ValueError(f"仅支持n_components=1或3，当前={n_components}")

        # 按要求：不显示标题，仅保留图像内容
        ax.axis('off')  # 关闭坐标轴，聚焦特征

    # --------------------------
    # 4. 保存图像到指定目录
    # --------------------------
    # 生成保存文件名：使用对应特征名（title），不带时间戳
    # 规范化文件名中的非法字符
    import re
    safe_title = re.sub(r'[^a-zA-Z0-9._-]+', '_', str(title)).strip('_')
    if not safe_title:
        safe_title = "feature"
    save_filename = f"{safe_title}.png"
    save_path = os.path.join(save_dir, save_filename)
    # 保存（高分辨率，避免裁剪）
    plt.tight_layout()
    plt.savefig(
        save_path,
        dpi=300,  # 分辨率300dpi，保证清晰度
        bbox_inches='tight',  # 自动调整边距，避免标题/颜色条被裁剪
        facecolor='white'  # 背景为白色，避免黑色背景
    )
    print(f"\n图像已保存到：{save_path}")

    # 仅在需要时显示；默认关闭并释放内存
    if show:
        plt.show()
    plt.close(fig)

import matplotlib.pyplot as plt
import numpy as np


def comput_fig(img, label=None):
    # 提取中间切片（与原逻辑一致）
    slices = img.shape[4] // 2  # 假设img维度为 (B, C, H, W, D)，取D维度中间切片
    img_np = img.detach().cpu().numpy()[0, 0, :, :, slices]  # 图像切片（B=0, C=0）

    # 创建画布
    fig = plt.figure(figsize=(12, 12), dpi=180)
    plt.imshow(img_np, cmap='gray')  # 显示灰度图像

    # 若提供分割标签，叠加轮廓
    if label is not None:
        # 提取与图像同一切片的标签
        label_np = label.detach().cpu().numpy()[0, 0, :, :, slices]  # 标签维度假设与图像一致
        # 绘制轮廓：levels指定标签中的类别值（如1,2,...），colors设置轮廓颜色，linewidths设置线宽
        # 若标签有多个类别，可改为 levels=np.unique(label_np)[1:]（排除背景0）
        plt.contour(
            label_np,
            levels=[0],  # 假设标签中1表示目标区域，可根据实际类别调整
            colors='red',  # 轮廓颜色（与灰度图对比明显）
            linewidths=1.5  # 轮廓线宽
        )

    # 去除边距，保持原风格
    fig.subplots_adjust(wspace=0, hspace=0)
    return fig


def visualization_warped_moving_img(warped, title='warped_flow1', label=None):
    # 可视化变形后的图像，可传入分割标签叠加轮廓
    fig = comput_fig(warped, label=label)
    plt.title(title)
    plt.show()

import torch
import plotly.graph_objects as go
import numpy as np


def visualize_deformation_field_plotly(flow,title="flow at layer 4"):
    """
    使用 plotly 可视化变形场
    :param flow: 变形场张量，形状为 (1, 3, H, W, D)
    """
    flow = flow[0].detach().cpu().numpy()
    x, y, z = np.meshgrid(np.arange(flow.shape[1]), np.arange(flow.shape[2]), np.arange(flow.shape[3]))
    u, v, w = flow[0].flatten(), flow[1].flatten(), flow[2].flatten()

    fig = go.Figure(data=go.Cone(
        x=x.flatten(), y=y.flatten(), z=z.flatten(),
        u=u, v=v, w=w,
        sizemode="absolute",
        sizeref=2,
        colorscale='Blues',
        opacity=0.8
    ))

    fig.update_layout(
        scene=dict(aspectmode="data"),
        title=title  # 添加标题
    )
    fig.show()

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def visualize_deformation_field(flow, title):
    """
    可视化变形场在最后一维中间切片上 x、y 和 z 方向的分量。

    参数:
    flow (torch.Tensor): 输入的变形场张量，形状为 (1, 3, D, H, W)
    title (str): 图形的总标题
    """
    # 提取三维变形场
    flow_3d = flow[0].cpu().numpy()

    # 提取 x、y 和 z 方向的变形场
    flow_x = flow_3d[0]
    flow_y = flow_3d[1]
    flow_z = flow_3d[2]

    # 选择最后一维的切片形状一半位置的切片
    slice_index = flow_3d.shape[-1] // 2

    # 创建图形
    plt.figure(figsize=(18, 6))
    plt.suptitle(title)

    # 绘制 x 方向的变形场切片
    plt.subplot(1, 3, 1)
    plt.imshow(flow_x[:, :, slice_index], cmap='viridis')
    plt.title(f'X-axis Deformation Field (Slice z = {slice_index})')
    plt.colorbar()

    # 绘制 y 方向的变形场切片
    plt.subplot(1, 3, 2)
    plt.imshow(flow_y[:, :, slice_index], cmap='viridis')
    plt.title(f'Y-axis Deformation Field (Slice z = {slice_index})')
    plt.colorbar()

    # 绘制 z 方向的变形场切片
    plt.subplot(1, 3, 3)
    plt.imshow(flow_z[:, :, slice_index], cmap='viridis')
    plt.title(f'Z-axis Deformation Field (Slice z = {slice_index})')
    plt.colorbar()

    plt.show()