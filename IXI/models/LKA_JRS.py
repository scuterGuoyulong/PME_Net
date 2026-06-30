import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.functional as nnf
from scipy.signal import bilinear
from timm.models.davit import ChannelAttention
from torch.distributions.normal import Normal
from torch.nn import Sequential


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels,middle_channels,kernel_size=3, padding=1,stride=1,alpha=0.1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels, middle_channels, kernel_size=kernel_size, padding=padding,stride=stride),
            nn.InstanceNorm3d(middle_channels),
            nn.LeakyReLU(alpha),
            nn.Conv3d(middle_channels, out_channels, kernel_size=kernel_size, padding=padding,stride=stride),
            nn.InstanceNorm3d(out_channels),
        )

        self.act=nn.LeakyReLU(alpha)
        if in_channels != out_channels:
            self.residual = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size, padding=padding,stride=stride),
                nn.InstanceNorm3d(out_channels),
            )
        self.in_channels = in_channels
        self.out_channels = out_channels

    def forward(self, x):
        x_in = x
        x=self.conv(x_in)
        if self.in_channels != self.out_channels:
            residual=self.residual(x_in)
        else:
            residual = x_in
        x = x + residual
        x=self.act(x)
        return x


class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool3d(2),
            DoubleConv(in_channels, out_channels,out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=False):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=2, stride=2)

        self.conv = DoubleConv(in_channels, out_channels,out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)

        # 处理尺寸不匹配
        diffZ = x2.size()[2] - x1.size()[2]
        diffY = x2.size()[3] - x1.size()[3]
        diffX = x2.size()[4] - x1.size()[4]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2,
                        diffZ // 2, diffZ - diffZ // 2])

        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=1)
        self.act=nn.Softmax(dim=1)

    def forward(self, x):
        x=self.conv(x)
        x=self.act(x)
        return x

import torch
import torch.nn as nn
import torch.nn.functional as nnf

import numpy as np
from torch.distributions.normal import Normal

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
        grid = grid.type(torch.FloatTensor)

        # registering the grid as a buffer cleanly moves it to the GPU, but it also
        # adds it to the state dict. this is annoying since everything in the state dict
        # is included when saving weights to disk, so the model files are way bigger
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

        return nnf.grid_sample(src, new_locs, align_corners=True, mode=self.mode)


class VecInt(nn.Module):
    """
    Integrates a vector field via scaling and squaring.
    """

    def __init__(self, inshape, nsteps=7):
        super().__init__()

        assert nsteps >= 0, 'nsteps should be >= 0, found: %d' % nsteps
        self.nsteps = nsteps
        self.scale = 1.0 / (2 ** self.nsteps)
        self.transformer = SpatialTransformer(inshape)

    def forward(self, vec):
        vec = vec * self.scale
        for _ in range(self.nsteps):
            vec = vec + self.transformer(vec, vec)
        return vec


class ResizeTransform(nn.Module):

    def __init__(self, vel_resize, ndims):
        super().__init__()
        self.factor = 1.0 / vel_resize
        self.mode = 'linear'
        if ndims == 2:
            self.mode = 'bi' + self.mode
        elif ndims == 3:
            self.mode = 'tri' + self.mode

    def forward(self, x):
        if self.factor < 1:
            # resize first to save memory
            x = nnf.interpolate(x, align_corners=True, scale_factor=self.factor, mode=self.mode)
            x = self.factor * x

        elif self.factor > 1:
            # multiply first to save memory
            x = self.factor * x
            x = nnf.interpolate(x, align_corners=True, scale_factor=self.factor, mode=self.mode)

        # don't do anything if resize is 1
        return x


class ConvBlock(nn.Module):
    """
    Specific convolutional block followed by leakyrelu for unet.
    """

    def __init__(self, ndims, in_channels, out_channels,kernal_size=3, stride=1, padding=1, alpha=0.1):
        super().__init__()

        Conv = getattr(nn, 'Conv%dd' % ndims)
        self.main = Conv(in_channels, out_channels, kernal_size, stride, padding)
        self.activation = nn.LeakyReLU(alpha)

    def forward(self, x):
        out = self.main(x)
        out = self.activation(out)
        return out

class ConvInsBlock(nn.Module):
    """
    Specific convolutional block followed by leakyrelu for unet.
    """

    def __init__(self, in_channels, out_channels,kernal_size=3, stride=1, padding=1, alpha=0.1):
        super().__init__()

        self.main = nn.Conv3d(in_channels, out_channels, kernal_size, stride, padding)
        self.norm = nn.InstanceNorm3d(out_channels)
        self.activation = nn.LeakyReLU(alpha)

    def forward(self, x):
        out = self.main(x)
        out = self.norm(out)
        out = self.activation(out)
        return out

class UpConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=4, stride=2, alpha=0.1):
        super(UpConvBlock, self).__init__()

        self.upconv = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=1)

        self.actout = nn.Sequential(
            nn.InstanceNorm3d(out_channels),
            nn.LeakyReLU(alpha)
        )
    def forward(self, x):
        x = self.upconv(x)
        return self.actout(x)

class ResBlock(nn.Module):
    """
    VoxRes module
    """

    def __init__(self, channel, alpha=0.1):
        super(ResBlock, self).__init__()
        self.block = nn.Sequential(
            nn.InstanceNorm3d(channel),
            nn.LeakyReLU(alpha),
            nn.Conv3d(channel, channel, kernel_size=3, padding=1)
        )
        self.actout = nn.Sequential(
            nn.InstanceNorm3d(channel),
            nn.LeakyReLU(alpha),
        )
    def forward(self, x):
        out = self.block(x) + x
        return self.actout(out)

class LSKABlock(nn.Module):
    def __init__(self,in_ch=32,ch=16):
        super(LSKABlock, self).__init__()
        ch=in_ch
        # LSKA softmax
        nums=3
        self.lska = nn.Sequential(
             nn.Conv3d(ch, ch, kernel_size=(1, 1,3), stride=(1, 1,1), padding=(0,0, (3 - 1) // 2), groups=ch),
            nn.Conv3d(ch, ch, kernel_size=(1, 3, 1), stride=(1, 1, 1), padding=(0, (3 - 1) // 2, 0), groups=ch),
            nn.Conv3d(ch, ch, kernel_size=(3, 1, 1), stride=(1, 1, 1), padding=((3 - 1) // 2, 0, 0), groups=ch),
             nn.Conv3d(ch, ch, kernel_size=(1, 1, 3), stride=(1, 1, 1), padding=(0, 0, 2), groups=ch,
                                            dilation=2),
             nn.Conv3d(ch, ch, kernel_size=(1, 3, 1), stride=(1, 1, 1), padding=(0, 2, 0), groups=ch,
                                            dilation=2),
            nn.Conv3d(ch, ch, kernel_size=(3, 1, 1), stride=(1, 1, 1), padding=(2, 0, 0), groups=ch,
                      dilation=2),
            nn.Conv3d(ch, nums, 1),
            nn.Softmax(dim=1),
        )

        self.norm=nn.InstanceNorm3d(in_ch)

        self.conv_res_1 = nn.Conv3d(in_ch,in_ch,kernel_size=3,stride=1,padding=1)


        self.conv_res_2 = ConvInsBlock(in_ch,in_ch,1,stride=1,padding=0)

        self.eca =ECA(kernel_size(in_ch))

    def compute_attn(self,x,y,z):
        x_in=torch.cat([x,y,z],1)
        x_in=self.conv_res_1(x_in)
        attn_in=self.norm(x_in)
        attn=self.lska(attn_in).unsqueeze(-1).permute(1, 0, 5, 2, 3, 4)
        # x_out_1 = attn[0] * y + attn[1] * x + attn[2] * z + x_in
        x_out_1 = torch.cat([attn[0] * y , attn[1] * x , attn[2] * z],dim=1)  + x_in
        x_out_3 = self.conv_res_2(x_out_1)
        x_out_4 = self.eca(x_out_3) + x_in
        return x_out_4

    def forward(self, x,y,z):

        # b,c,h,w,d = x_in.shape
        # b,c,h,w,d -> b,2,h,w,d -> b,2,h,w,d,1 -> 2,b,1,h,w,d
        # attn = self.lska(x_in).unsqueeze(-1).permute(1,0,5,2,3,4)
        # 用checkpoint包装lska的计算，反向传播时重新计算


        # x_out_4 = checkpoint(self.compute_attn,x,y,z)
        x_out_4 = self.compute_attn(x,y,z)


        return x_out_4
class conv_fusion_seg(nn.Module):
    def __init__(self,in_ch=32,ch=16):
        super(conv_fusion_seg, self).__init__()
        # LSKA softmax

        self.conv_res_2 = DoubleConv(in_ch,ch,ch)


    def forward(self,x,y):
        x_in=torch.cat([x,y],1)
        x_out_3 = self.conv_res_2(x_in)
        return x_out_3

import math
def kernel_size(c):
    k = int((math.log2(c) + 1) // 2)
    if k % 2 == 0:
        return k + 1
    else:
        return k

class ECA(nn.Module):

    def __init__(self, kernel_size=3):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool3d(1)
        self.conv = nn.Conv1d(
            1, 1, kernel_size=kernel_size, padding=(kernel_size - 1) // 2
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.gap(x)  # bs,c,1,1,1
        y = y.squeeze(-1).squeeze(-1).permute(0, 2, 1)  # bs,1,c
        y = self.conv(y)  # bs,1,c
        y = self.sigmoid(y)  # bs,1,c
        y = y.permute(0, 2, 1).unsqueeze(-1).unsqueeze(-1)  # bs,c,1,1,1
        return x * y.expand_as(x)



class multidef(nn.Module):
    def __init__(self,in_channel):
        super(multidef, self).__init__()
        self.in_channel = in_channel
        self.defconvs = nn.ModuleList()
        for i in range(3):
            conv = nn.Conv3d(in_channel, 1, 3, 1, 1)
            conv.bias.data.zero_()
            conv.weight = nn.Parameter(Normal(0, 1e-5).sample(conv.weight.shape))

            self.defconvs.append(conv)


    def forward(self, x):
        # x,y,z的位移向量
        flows=[]
        for i in  range(3):
            flow=self.defconvs[i](x)
            flows.append(flow)

        out=torch.cat([flows[0], flows[1], flows[2]], dim=1)


        return out


class fusionhead(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(fusionhead, self).__init__()
        self.conv=DoubleConv(in_channels, out_channels,out_channels,alpha=0.1)

    def forward(self, x):
        return self.conv(x)

class fusionblock(nn.Module):
    def __init__(self, in_channels):
        super(fusionblock, self).__init__()

        self.outfeature_seg=fusionhead(2*in_channels, in_channels)
        self.outfeature_reg=fusionhead(2*in_channels, in_channels)


    def forward(self, seg_feat,reg_feat):

        seg_in=torch.cat((reg_feat,seg_feat),dim=1)
        to_seg=self.outfeature_seg(seg_in)
        reg_in=torch.cat((seg_feat,reg_feat),dim=1)
        to_reg=self.outfeature_reg(reg_in)
        return to_seg,to_reg

# TODO: simplify the fusion
class shareEncoder(nn.Module):
    """
        Main model
        """

    def __init__(self, in_channel=1, first_out_channel=16):
        super(shareEncoder, self).__init__()

        c = first_out_channel
        self.conv0 = DoubleConv(in_channel, c, c, 3,1,1,0.1)

        self.fuse1=fusionblock(c)

        self.conv1 = Down(c,2*c)

        self.fuse2=fusionblock(2*c)


        self.conv2 = Down(2*c,4*c)

        self.fuse3=fusionblock(4 * c)

        self.conv3 = Down(4*c,8*c)

        self.fuse4=fusionblock(8 * c)

        # seg
        self.n_channels = 1
        self.n_classes = 1
        self.bilinear = True

        # 设置通道数 - 完全对称
        self.channels = [c, 2*c, 4*c, 8*c, 16*c]

        # 初始卷积
        self.inc = DoubleConv(1, self.channels[0],self.channels[0])

        # 编码器
        self.down1 = Down(self.channels[0], self.channels[1])
        self.down2 = Down(self.channels[1], self.channels[2])
        self.down3 = Down(self.channels[2], self.channels[3])
        self.down4 = Down(self.channels[3], self.channels[4])


    def forward(self, x):
        fusion0_in=self.inc(x)
        out0 = self.conv0(x)  # 1
        seg_feat0,reg_feat0=self.fuse1(fusion0_in,out0)

        fusion1_in=self.down1(seg_feat0)
        out1 = self.conv1(reg_feat0)  # 1/2
        seg_feat1,reg_feat1=self.fuse2(fusion1_in,out1)

        fusion2_in=self.down2(seg_feat1)
        out2 = self.conv2(reg_feat1)  # 1/4
        seg_feat2,reg_feat2=self.fuse3(fusion2_in,out2)

        fusion3_in=self.down3(seg_feat2)
        out3 = self.conv3(reg_feat2)  # 1/8
        seg_feat3,reg_feat3=self.fuse4(fusion3_in,out3)

        seg_feat4=self.down4(seg_feat3)

        seg_enc=[seg_feat0,seg_feat1,seg_feat2,seg_feat3,seg_feat4]
        return [reg_feat0, reg_feat1, reg_feat2, reg_feat3],seg_enc

# TODO: inject the seg_dec into registration
class SpiderNet(nn.Module):
    def __init__(self, inshape=(128, 128, 32), flow_multiplier=1., in_channel=1, n_classes=1,channels=8):
        super(SpiderNet, self).__init__()
        self.flow_multiplier = flow_multiplier
        self.channels = channels
        self.step = 7
        self.inshape = inshape

        c = self.channels
        self.encoder=shareEncoder(in_channel=in_channel,first_out_channel=c)
        self.upsample_trilin = nn.Upsample(scale_factor=2, mode='trilinear',
                                           align_corners=True)  # nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)

        self.warp = nn.ModuleList()
        self.diff = nn.ModuleList()
        for i in range(4):
            self.warp.append(SpatialTransformer([s // 2 ** i for s in inshape]))
            self.diff.append(VecInt([s // 2 ** i for s in inshape]))

        # bottleNeck
        self.cconv_4 = nn.Conv3d(16 * c, 8 * c, 3,1,1)

        self.dconv4 = LSKABlock(3*8 * c)

        self.upconv3 = UpConvBlock(3*8 * c, 4 * c, 4, 2)
        self.cconv_3 = LSKABlock(3 * 4 * c)



        self.upconv2 = UpConvBlock(3 * 4 * c, 2 * c, 4, 2)
        self.cconv_2 = LSKABlock(3 * 2 * c)



        self.upconv1 = UpConvBlock(3 * 2 * c, c, 4, 2)
        self.cconv_1 = LSKABlock(3 * c)



        # 在每个层级输出多个变形场
        self.defflow1 = multidef(3 * c)
        self.defflow2 = multidef(3 * 2 * c)
        self.defflow3 = multidef(3 * 4 * c)
        self.defflow4 = multidef( 3* 8 * c)

        self.seg_channels=[c,2*c,4*c,8*c,16*c]
        bilinear=True

        # 解码器 - 与编码器通道数完全对称
        # 解码器 - 关键是这里的输入通道数必须考虑拼接
        # 实际输入通道数为：当前层通道数 + 对应编码器层的通道数
        self.up1 = Up(self.seg_channels[4] + self.seg_channels[3], self.seg_channels[3], bilinear)
        self.up2 = Up(self.seg_channels[3] + self.seg_channels[2], self.seg_channels[2], bilinear)
        self.up3 = Up(self.seg_channels[2] + self.seg_channels[1], self.seg_channels[1], bilinear)
        self.up4 = Up(self.seg_channels[1] + self.seg_channels[0], self.seg_channels[0], bilinear)

        # 输出层
        self.outc = OutConv(self.seg_channels[0], n_classes)

        self.seg_dec_fusion=nn.ModuleList()
        for i in range(4):
            self.seg_dec_fusion.append(conv_fusion_seg(c*2**(i+1),c*2**i))

        self.seg_dec_inject_reg = nn.ModuleList()
        for i in range(4):
            self.seg_dec_inject_reg.append(fusionhead(c * 2 ** (i + 1), c * 2 ** i))
    def forward(self, moving, fixed, return_enc_feats: bool = False):

        # encode stage
        reg_encM,seg_encM= self.encoder(moving)
        reg_encF,seg_encF = self.encoder(fixed)
        M1, M2, M3, M4 =reg_encM
        F1, F2, F3, F4=reg_encF

        seg_encM0,seg_encM1,seg_encM2,seg_encM3,seg_encM4 = seg_encM
        seg_encF0,seg_encF1,seg_encF2,seg_encF3,seg_encF4 = seg_encF

        # for i,featuremap in enumerate(seg_encM):
        #     vis_feat(featuremap,title=f'seg_encM{i}')
        # for i,featuremap in enumerate(seg_encF):
        #     vis_feat(featuremap,title=f'seg_encF{i}')
        # for i in range(4):
        #     vis_feat(reg_encM[i],title=f'reg_encM{i}')
        # for i in range(4):
        #     vis_feat(reg_encF[i],title=f'reg_encF{i}')

        seg_decF4=self.up1(seg_encF4,seg_encF3)
        seg_decM4=self.up1(seg_encM4,seg_encM3)

        # c=16, 2c, 4c, 8c
        # 1:(1,16,128,128,32);2:(1,32,64,64,16);3:(1,64,32,32,8),4:(1,128,16,16,4)

        # first dec layer M->F
        # inject the seg_dec into reg_enc
        F4=self.seg_dec_inject_reg[3](torch.cat([seg_decF4,F4],dim=1))
        M4=self.seg_dec_inject_reg[3](torch.cat([seg_decM4,M4],dim=1))
        C4 = torch.cat([F4, M4], dim=1)  # (1,256,16,16,4)
        C4 = self.cconv_4(C4)  # (1,128,16,16,4)


        # 可视化变形场
        # visualize_deformation_field_plotly(flow,title='flow at layer 4')

        C4 = self.dconv4(F4, M4, C4)  # (1,128,16,16,4)


        v = self.defflow4(C4)  # (1,3,16,16,4)
        flow = self.diff[3](v)  # (1,3,16,16,4)

        flow_inv = self.diff[3](-v)

        # warp the seg_decF4 to seg_decM shape
        seg_decM4_moved=self.warp[3](seg_decM4,flow)
        seg_decF4_fused=self.seg_dec_fusion[3](seg_decF4,seg_decM4_moved)
        seg_decF4_moved=self.warp[3](seg_decF4,flow_inv)
        seg_decM4_fused=self.seg_dec_fusion[3](seg_decM4,seg_decF4_moved)
        seg_decF3=self.up2(seg_decF4_fused,seg_encF2)
        seg_decM3=self.up2(seg_decM4_fused,seg_encM2)

        # vis_feat(C4,title='C4 feature')
        # second stage
        # inject the seg_dec into the reg_enc
        F3=self.seg_dec_inject_reg[2](torch.cat([seg_decF3,F3],dim=1))
        M3=self.seg_dec_inject_reg[2](torch.cat([seg_decM3,M3],dim=1))
        D3 = self.upconv3(C4)  # (1, 64, 32,32,8)
        D3_inv = D3  # (1, 64, 32,32,8)
        flow = self.upsample_trilin(2 * (flow))
        flow_inv = self.upsample_trilin(2 * (flow_inv))
        warped = self.warp[2](M3, flow)  # (1, 64, 32,32,8)
        warped_F3 = self.warp[2](F3, flow_inv)  # (1, 64, 32,32,8)
        C3 = self.cconv_3(F3, warped, D3)  # (1, 3 * 64, 32,32,8)
        C3_inv = self.cconv_3(M3,warped_F3,D3_inv)
        v = self.defflow3(C3)  # (1, 3, 32,32,8)
        w = self.diff[2](v)

        flow=self.warp[2](flow,w)+w

        v_inv = self.defflow3(C3_inv)
        w = self.diff[2](v_inv)
        flow_inv = self.warp[2](flow_inv, w)+w
        # warp the seg_decM3 to seg_decF3 shape
        seg_decM3_moved=self.warp[2](seg_decM3,flow)
        seg_decF3_fused=self.seg_dec_fusion[2](seg_decF3,seg_decM3_moved)
        seg_decF3_moved=self.warp[2](seg_decF3,flow_inv)
        seg_decM3_fused=self.seg_dec_fusion[2](seg_decM3,seg_decF3_moved)
        seg_decF2=self.up3(seg_decF3_fused,seg_encF1)
        seg_decM2=self.up3(seg_decM3_fused,seg_encM1)

        # vis_feat(C3,title='C3 feature')
        # visualize_deformation_field_plotly(flow,title='flow at layer 3')

        # third stage
        # inject the seg_enc into the reg_enc
        F2=self.seg_dec_inject_reg[1](torch.cat([seg_decF2,F2],dim=1))
        M2=self.seg_dec_inject_reg[1](torch.cat([seg_decM2,M2],dim=1))
        D2 = self.upconv2(C3)  # (1,32,64,64,16)
        D2_inv = self.upconv2(C3_inv)  # (1,32,64,64,16)
        flow = self.upsample_trilin(2 * (flow))  # (1,3,64,64,16)
        flow_inv = self.upsample_trilin(2 * (flow_inv))  # (1,3,64,64,16)
        warped = self.warp[1](M2, flow)  # (1,32,64,64,16)
        warped_F2 = self.warp[1](F2, flow_inv)  # (1,32,64,64,16)
        C2 = self.cconv_2(F2, warped, D2)  # (1,3*32,64,64,16)
        C2_inv = self.cconv_2(M2, warped_F2, D2_inv)  # (1,3*32,64,64,16)
        v = self.defflow2(C2)  # (1,3,64,64,16)
        w = self.diff[1](v)  # (1,3,64,64,16)

        flow=self.warp[1](flow,w)+w

        v_inv = self.defflow2(C2_inv)
        w = self.diff[1](v_inv)
        flow_inv = self.warp[1](flow_inv, w)+w
        # warp the seg_decM2 to seg_decF2 shape
        seg_decM2_moved=self.warp[1](seg_decM2,flow)
        seg_decF2_fused=self.seg_dec_fusion[1](seg_decF2,seg_decM2_moved)
        seg_decF2_moved=self.warp[1](seg_decF2,flow_inv)
        seg_decM2_fused=self.seg_dec_fusion[1](seg_decM2,seg_decF2_moved)
        seg_decF1=self.up4(seg_decF2_fused,seg_encF0)
        seg_decM1=self.up4(seg_decM2_fused,seg_encM0)

        # forth stage
        # inject the seg_dec into the reg_enc
        F1=self.seg_dec_inject_reg[0](torch.cat([seg_decF1,F1],dim=1))
        M1=self.seg_dec_inject_reg[0](torch.cat([seg_decM1,M1],dim=1))
        D1 = self.upconv1(C2)  # (1,16,128,128,32);
        D1_inv = self.upconv1(C2_inv)  # (1,16,128,128,32);
        flow = self.upsample_trilin(2 * (flow) ) # （1,3,128,128,32)
        flow_inv = self.upsample_trilin(2 * (flow_inv) ) # （1,3,128,128,32)
        warped = self.warp[0](M1, flow)  # （1,16,128,128,32)
        warped_F1 = self.warp[0](F1, flow_inv)  # （1,16,128,128,32)
        C1 = self.cconv_1(F1, warped, D1)  # （1,48,128,128,32)
        C1_inv = self.cconv_1(M1, warped_F1, D1_inv)  # （1,48,128,128,32)
        v = self.defflow1(C1)
        w = self.diff[0](v)
        flow = self.warp[0](flow, w) + w  # （1,3,128,128,32)

        v_inv = self.defflow1(C1_inv)
        w = self.diff[0](v_inv)
        flow_inv = self.warp[0](flow_inv, w) + w
        # warp the seg_decF1 to seg_decM shape
        seg_decM1_moved=self.warp[0](seg_decM1,flow)
        seg_decF1_fused=self.seg_dec_fusion[0](seg_decF1,seg_decM1_moved)
        seg_decF1_moved=self.warp[0](seg_decF1,flow_inv)
        seg_decM1_fused=self.seg_dec_fusion[0](seg_decM1,seg_decF1_moved)

        segF=self.outc(seg_decF1_fused)
        segM=self.outc(seg_decM1_fused)

        # vis_feat(C1,title='C1 feature')
        # visualize_deformation_field_plotly(flow,title='flow at layer 1')

        y_moved = self.warp[0](moving, flow)
        x_moved = self.warp[0](fixed, flow_inv)


        if return_enc_feats:
            return y_moved, x_moved, flow, flow_inv, segM, segF, reg_encM, reg_encF, seg_encM, seg_encF
        return y_moved, x_moved, flow, flow_inv, segM, segF

if __name__ == '__main__':
    size = (1, 1, 128, 128, 32)
    model = SpiderNet(size[2:]).cuda()
    # print(str(model))
    A = torch.ones(size).cuda()
    B = torch.ones(size).cuda()
    AL = torch.ones(size)
    BL = torch.ones(size)

    out,out2, flow,flow2, segx,segy= model(A, B)
    print(out.shape, flow.shape)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"总参数量: {total_params:,}")