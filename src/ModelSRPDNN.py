import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from Modules.DynamicConv import Dynamic_conv2d


# 1 0.5 2.25
class DynamicCausCnnBlock(nn.Module):
    def __init__(self, inplanes, planes, kernel=3, stride=1, padding=1, n_basis_kernels=1, temperature=2.25, pool_dim="freq", mode="cnn",freq=0, use_res=True,downsample=None):
        super(DynamicCausCnnBlock, self).__init__()

        # temperature中的2.25
        # self.conv1 = ODConv2d(inplanes, planes, kernel_size=kernel, stride=stride, padding=padding, freq=freq)
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=kernel, stride=stride, padding=(1,2), bias=False)
        # self.conv1 = Dynamic_conv2d(inplanes, planes, kernel, stride=stride, padding=padding,bias=False,freq=freq, n_basis_kernels=n_basis_kernels,pool_dim=pool_dim,temperature=temperature)
        self.bn1 = nn.BatchNorm2d(planes)

        # self.conv2 = ODConv2d(inplanes, planes, kernel_size=kernel, stride=stride, padding=padding, freq=freq)
        # mode为"fc"或"cnn"
        self.conv2 = Dynamic_conv2d(planes, planes, kernel, stride=stride, padding=padding,bias=False,freq=freq,  n_basis_kernels=n_basis_kernels,pool_dim=pool_dim, mode=mode,temperature=temperature)
        self.bn2 = nn.BatchNorm2d(planes)

        # SE模块
        # self.seNet = SEBlock(64)

        self.relu = nn.ReLU(inplace=True)
        self.stride = stride
        self.pad = padding
        self.use_res = use_res
    def forward(self, x):

        residual = x

        # 使用因果填充
        # x = F.pad(x, (2, 2, 1, 1))
        # print("x",np.shape(x))
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = out[:, :, :, :-2]

        # 最后一个维度只取第一个元素到倒数第二个维度

        # 是否进行频率动态卷积

        # 使用因果填充
        # out = F.pad(out, (2, 2, 1, 1))
        out = self.conv2(out)
        out = self.bn2(out)

        # 最后一个维度只取第一个元素到倒数第二个维度
        out = out[:,:,:,:-2]

        # 残差连接
        # out += residual

        out = self.relu(out)


        return out

class CausCnnBlock(nn.Module):
    """ Function: Basic causal convolutional block
    """
    # expansion = 1
    def __init__(self, inplanes, planes, kernel=(3,3), stride=(1,1), padding=(1,0), use_res=True, downsample=None):
        super(CausCnnBlock, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=kernel, stride=stride, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(planes, planes, kernel_size=kernel, stride=stride, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.downsample = downsample
        self.stride = stride
        self.pad = padding
        self.use_res = use_res

    def forward(self, x):
        # residual = x
        x = F.pad(x, (2, 0))
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        # if self.pad[1] !=0:
        # 	out = out[:,:,:,:-self.pad[1]]

        out = F.pad(out, (2, 0))
        out = self.conv2(out)
        out = self.bn2(out)
        # if self.pad[1] != 0:
        # 	out = out[:, :, :, :-self.pad[1]]

        out = self.relu(out)

        return out

class permute_block(nn.Module):
    def __init__(self, dim_order):
        super(permute_block, self).__init__()
        self.dim_order = dim_order

    def forward(self, x):
        return x.permute(self.dim_order)

class tcn_block(nn.Module):
    def __init__(self, in_channels, dilation, tcn_parmas):
        super(tcn_block, self).__init__()
        self.tcn_params = tcn_parmas

        self.tcn_in_channels = in_channels
        self.tcn_pw_in_channels = self.tcn_params[0]
        self.tcn_mid_channels = self.tcn_params[1]
        self.tcn_pw_out_channels = self.tcn_params[2]
        self.tcn_gate_able = self.tcn_params[3]
        self.tcn_res_able = self.tcn_params[4]
        self.tcn_norm_type = self.tcn_params[5]
        self.tcn_kernel_size = self.tcn_params[6]
        self.padding = (self.tcn_kernel_size - 1) * dilation

        if self.tcn_pw_in_channels != 'None':
            if self.tcn_pw_in_channels == 0:
                self.tcn_pw_in_channels = self.tcn_in_channels
            self.tcn_pw_in = nn.Conv2d(self.tcn_in_channels, self.tcn_pw_in_channels, kernel_size=1)
        else:
            self.tcn_pw_in = None
            self.tcn_pw_in_channels = self.tcn_in_channels

        if (np.max((self.tcn_pw_in_channels, self.tcn_mid_channels)) % np.min(
                (self.tcn_pw_in_channels, self.tcn_mid_channels))) == 0:
            self.groups = np.min((self.tcn_pw_in_channels, self.tcn_mid_channels))
        else:
            self.groups = 1

        ## tcn_branch_main & tcn_branch_gate
        if self.tcn_norm_type == 'ln':
            self.tcn_branch_main = nn.Sequential(
                nn.PReLU(),
                permute_block((0, 3, 2, 1)),
                nn.LayerNorm(self.tcn_pw_in_channels),
                permute_block((0, 3, 2, 1)),
                nn.ConstantPad2d((self.padding, 0, 0, 0), 0.0),
                nn.Conv2d(self.tcn_pw_in_channels, self.tcn_mid_channels, kernel_size=(1, self.tcn_kernel_size),
                          groups=self.groups, dilation=(1, dilation)),
                nn.Conv2d(self.tcn_mid_channels, self.tcn_mid_channels, kernel_size=1, dilation=1),
                # nn.Conv2d(self.pw_in_channels, self.mid_channels, kernel_size = (1, kernel_size), dilation=(1, dilation))
            )
            if self.tcn_gate_able == True:
                self.tcn_branch_gate = nn.Sequential(
                    nn.PReLU(),
                    permute_block((0, 3, 2, 1)),
                    nn.LayerNorm(self.tcn_pw_in_channels),
                    permute_block((0, 3, 2, 1)),
                    nn.ConstantPad2d((self.padding, 0, 0, 0), 0.0),
                    nn.Conv2d(self.tcn_pw_in_channels, self.tcn_mid_channels, kernel_size=(1, self.tcn_kernel_size),
                              groups=self.groups, dilation=(1, dilation)),
                    nn.Conv2d(self.tcn_mid_channels, self.tcn_mid_channels, kernel_size=1, dilation=1),
                    # nn.Conv2d(self.pw_in_channels, self.mid_channels, kernel_size = (1, kernel_size), dilation=(1, dilation)),
                    nn.Sigmoid()
                )
        else:
            self.tcn_branch_main = nn.Sequential(
                nn.PReLU(),
                nn.BatchNorm2d(self.tcn_pw_in_channels),
                nn.ConstantPad2d((self.padding, 0, 0, 0), 0.0),
                nn.Conv2d(self.tcn_pw_in_channels, self.tcn_mid_channels, kernel_size=(1, self.tcn_kernel_size),
                          groups=self.groups, dilation=(1, dilation)),
                nn.Conv2d(self.tcn_mid_channels, self.tcn_mid_channels, kernel_size=1, dilation=1),
                # nn.Conv2d(self.pw_in_channels, self.mid_channels, kernel_size = (1, kernel_size), dilation=(1, dilation))
            )
            if self.tcn_gate_able == True:
                self.tcn_branch_gate = nn.Sequential(
                    nn.PReLU(),
                    nn.BatchNorm2d(self.tcn_pw_in_channels),
                    nn.ConstantPad2d((self.padding, 0, 0, 0), 0.0),
                    nn.Conv2d(self.tcn_pw_in_channels, self.tcn_mid_channels, kernel_size=(1, self.tcn_kernel_size),
                              groups=self.groups, dilation=(1, dilation)),
                    nn.Conv2d(self.tcn_mid_channels, self.tcn_mid_channels, kernel_size=1, dilation=1),
                    # nn.Conv2d(self.pw_in_channels, self.mid_channels, kernel_size = (1, kernel_size), dilation=(1, dilation)),
                    nn.Sigmoid()
                )

        ## tcn_pw_out
        if self.tcn_pw_out_channels != 'None':
            if self.tcn_pw_out_channels == 0:
                self.tcn_pw_out_channels = self.tcn_in_channels
            if self.tcn_norm_type == 'ln':
                self.tcn_pw_out = nn.Sequential(
                    nn.PReLU(),
                    permute_block((0, 3, 2, 1)),
                    nn.LayerNorm(self.tcn_mid_channels),
                    permute_block((0, 3, 2, 1)),
                    nn.Conv2d(self.tcn_mid_channels, self.tcn_pw_out_channels, kernel_size=1)
                )
            else:
                self.tcn_pw_out = nn.Sequential(
                    nn.PReLU(),
                    nn.BatchNorm2d(self.tcn_mid_channels),
                    nn.Conv2d(self.tcn_mid_channels, self.tcn_pw_out_channels, kernel_size=1)
                )
        else:
            self.tcn_pw_out = None
            self.tcn_pw_out_channels = self.tcn_mid_channels

        if self.tcn_in_channels != self.tcn_pw_out_channels and self.tcn_res_able == True:
            self.tcn_skiper = nn.Conv2d(self.tcn_in_channels, self.tcn_pw_out_channels, kernel_size=1, dilation=1)
        else:
            self.tcn_skiper = None

    def forward(self, x):
        out = self.tcn_pw_in(x) if self.tcn_pw_in != None else x

        if self.tcn_gate_able == True:
            out = self.tcn_branch_main(out) * self.tcn_branch_gate(out)
        else:
            out = self.tcn_branch_main(out)

        out = self.tcn_pw_out(out) if self.tcn_pw_out != None else out

        if self.tcn_res_able == True:
            out = out + self.tcn_skiper(x) if self.tcn_skiper != None else out + x

        return out


def get_padding(kernel_size, dilation=1):
    return int((kernel_size * dilation - dilation) / 2)


class CausCnnBlock_dw(nn.Module):
    """ Function: Basic causal convolutional block
    """
    # expansion = 1
    def __init__(self, inplanes, planes, kernel=(3,3), stride=(1,1), padding=(1,0), use_res=True, downsample=None):
        super(CausCnnBlock_dw, self).__init__()
        self.conv1dw = nn.Conv2d(inplanes, inplanes, kernel_size=kernel, stride=stride, padding=padding, groups=inplanes, bias=False)
        self.conv1pw = nn.Conv2d(inplanes, planes, kernel_size=(1,1), stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

        self.conv2dw = nn.Conv2d(planes, planes, kernel_size=kernel, stride=stride, padding=padding, groups=planes,bias=False)
        self.conv2pw = nn.Conv2d(planes, planes, kernel_size=(1,1), stride=stride, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.downsample = downsample
        self.stride = stride
        self.pad = padding
        self.use_res = use_res

    def forward(self, x):
        # residual = x
        x= F.pad(x,(2,0))
        # x= F.pad(x,(4,0))
        out = self.conv1dw(x)
        out = self.conv1pw(out)
        out = self.bn1(out)
        out = self.relu(out)

        # if self.pad[1] !=0:
        # 	out = out[:,:,:,:-self.pad[1]]
        out= F.pad(out,(2,0))
        # out= F.pad(out,(4,0))
        out = self.conv2dw(out)
        out = self.conv2pw(out)
        out = self.bn2(out)
        # if self.pad[1] != 0:
        # 	out = out[:, :, :, :-self.pad[1]]

        out = self.relu(out)

        return out


class FreqTCM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.dilations = [1, 2, 4, 8]
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size=3,
                    dilation=d,
                    padding=d,
                    groups=channels
                ),
                nn.BatchNorm1d(channels),
                nn.PReLU()
            ) for d in self.dilations
        ])

    def forward(self, x):
        # x: (b, c, f, t)
        b, c, f, t = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().view(b * t, c, f)

        for blk in self.blocks:
            x = x + blk(x)

        x = x.view(b, t, c, f).permute(0, 2, 3, 1).contiguous()
        return x


class CRNN_NearIPD(nn.Module):
    """
    Near-field IPD estimation
    - 输出仍然只包含通道间相位差
    - 时间维压缩 12 倍
    - 输出频率维 = 512
    """

    def __init__(self, max_num_sources=2):
        super().__init__()

        # ===== 1. 输入 =====
        # 4 (Re/Im) + 1 (ILD)
        cnn_in_dim = 5
        cnn_dim = 64
        res_flag = False

        self.cnn = nn.Sequential(
            # -------- Block 1 --------
            CausCnnBlock(cnn_in_dim, cnn_dim, kernel=(3,3), padding=(1,2), use_res=res_flag),
            nn.MaxPool2d(kernel_size=(2,3)),   # T /3

            # -------- Block 2 --------
            CausCnnBlock(cnn_dim, cnn_dim, kernel=(3,3), padding=(1,2), use_res=res_flag),
            nn.MaxPool2d(kernel_size=(2,2)),   # T /2

            # -------- Block 3 --------
            CausCnnBlock(cnn_dim, cnn_dim, kernel=(3,3), padding=(1,2), use_res=res_flag),
            nn.MaxPool2d(kernel_size=(2,2)),   # T /2  → 总 T/12

            # -------- Block 4 --------
            CausCnnBlock(cnn_dim, cnn_dim, kernel=(3,3), padding=(1,2), use_res=res_flag),

            # -------- Block 5 --------
            CausCnnBlock(cnn_dim, cnn_dim, kernel=(3,3), padding=(1,2), use_res=res_flag),
        )

        # ===== 2. 频率建模（不改变维度）=====
        self.freq_conv = nn.Sequential(
            nn.Conv1d(cnn_dim, cnn_dim, kernel_size=7, padding=3, groups=cnn_dim),
            nn.BatchNorm1d(cnn_dim),
            nn.SiLU()
        )

        # ===== 3. RNN =====
        # CNN 输出: (B, 64, F', T/12)
        # 令 64 × F' = 256 → F' = 4
        self.rnn = nn.GRU(
            input_size=256,
            hidden_size=256,
            num_layers=1,
            batch_first=True
        )

        # ===== 4. 输出（保持与你原来一致）=====
        ratio = 2
        self.rnn_fc = nn.Sequential(
            nn.Linear(256, 128 * 2 * ratio),  # = 512
            nn.Tanh()
        )

        self.max_num_sources = max_num_sources

    # ------------------------------------------------
    def compute_ild(self, x):
        eps = 1e-8
        mag1 = torch.sqrt(x[:,0]**2 + x[:,1]**2 + eps)
        mag2 = torch.sqrt(x[:,2]**2 + x[:,3]**2 + eps)
        ild = torch.log(mag1 + eps) - torch.log(mag2 + eps)
        return ild.unsqueeze(1)

    # ------------------------------------------------
    def forward(self, x):
        """
        x: (B, 4, F, T)
        return: (B, T/12, 512)
        """
        B = x.size(0)

        # ===== ILD 辅助输入 =====
        ild = self.compute_ild(x)
        x = torch.cat([x, ild], dim=1)  # (B,5,F,T)

        # ===== CNN =====
        fea = self.cnn(x)  # (B,64,F',T/12)

        # ===== 频率卷积（保持 F'）=====
        B, C, Fp, Tp = fea.shape
        fea = fea.permute(0, 3, 1, 2).contiguous()  # (B,Tp,C,Fp)
        fea = fea.view(B * Tp, C, Fp)
        fea = self.freq_conv(fea)
        fea = fea.view(B, Tp, C, Fp).permute(0, 2, 3, 1)

        # ===== RNN =====
        fea = fea.reshape(B, C * Fp, Tp).permute(0, 2, 1)  # (B,T/12,256)   # [1, 47, 2048]

        print("fea",fea.shape)
        fea, _ = self.rnn(fea)

        out = self.rnn_fc(fea) * self.max_num_sources
        return out


class CRNN_TCM_cm(nn.Module):
    def __init__(self, max_num_sources=2):
        super(CRNN_TCM_cm, self).__init__()
        cnn_in_dim = 4
        cnn_dim = 64
        res_flag = False

        self.cnn = nn.Sequential(
            CausCnnBlock(cnn_in_dim, cnn_dim, kernel=(3, 3), stride=(1, 1), padding=(1, 0), use_res=res_flag),
            nn.MaxPool2d(kernel_size=(4, 1)),
            CausCnnBlock(cnn_dim, cnn_dim, kernel=(3, 3), stride=(1, 1), padding=(1, 0), use_res=res_flag),
            nn.MaxPool2d(kernel_size=(2, 1)),
            CausCnnBlock(cnn_dim, cnn_dim, kernel=(3, 3), stride=(1, 1), padding=(1, 0), use_res=res_flag),
            nn.MaxPool2d(kernel_size=(2, 2)),
            CausCnnBlock(cnn_dim, cnn_dim, kernel=(3, 3), stride=(1, 1), padding=(1, 0), use_res=res_flag),
            nn.MaxPool2d(kernel_size=(2, 2)),
            CausCnnBlock(cnn_dim, cnn_dim, kernel=(3, 3), stride=(1, 1), padding=(1, 0), use_res=res_flag),
            nn.MaxPool2d(kernel_size=(2, 3)),
        )

        ratio = 2
        rnn_in_dim = 256
        rnn_hid_dim = 256
        rnn_out_dim = 128*2*ratio
        # rnn_out_dim = num_classes
        rnn_bdflag = False
        if rnn_bdflag:
            rnn_ndirection = 2
        else:
            rnn_ndirection = 1
        self.rnn_bdflag = rnn_bdflag

        # rnn后的全连接层
        self.rnn_fc = nn.Sequential(
            torch.nn.Linear(in_features=rnn_hid_dim, out_features=rnn_out_dim),  # ,bias=False
            nn.Tanh(),
        )

        self.max_num_sources = max_num_sources

        self.dilations = [2 ** i for i in range(6)]

        self.tcm_input = nn.Sequential(
            nn.Conv2d(256, 64, kernel_size=1),
        )
        self.tcm_output = nn.Sequential(
            nn.Conv2d(64, 256, kernel_size=1),
        )
        self.tcn_layers = nn.ModuleList()

        self.tcn_layers.append(tcn_block(64, self.dilations[0], [64, 64, 64, True, True, 'ln', 5]))  ## layer_0
        for layers_i in range(1, len(self.dilations)):
            self.tcn_layers.append(
                tcn_block(self.tcn_layers[layers_i - 1].tcn_pw_out_channels, self.dilations[layers_i],
                          [64, 64, 64, True, True, 'ln', 5]))

    def forward(self, x):
        # 频域CNN

        x = self.cnn(x)  # [33, 64, 4, 104]

        # 特征维度
        nb, nch, nf, nt = x.shape  # (33,4,256,1249)

        # 维度转换
        x = x.contiguous().view(nb, -1, 1, x.size(3))  # (nb, nch*nf,nt), nt = 1

        # rnn
        fea_rnn_tcn = self.tcm_input(x)
        for indx, tcn in enumerate(self.tcn_layers):
            fea_rnn_tcn = tcn(fea_rnn_tcn)

        fea_rnn_out = self.tcm_output(fea_rnn_tcn)
        fea_rnn_out = torch.squeeze(fea_rnn_out, 2)
        fea_rnn_out = fea_rnn_out.permute(0, 2, 1)

        # 全连接层
        fea_rnn_fc = self.rnn_fc(fea_rnn_out) * self.max_num_sources      # (nb, nt, 2nf) 66,104,180 [57, 159, 256]  [57, 24, 512]

        return fea_rnn_fc


class CRNN_TCM_new(nn.Module):
    def __init__(self, max_num_sources=2):
        super(CRNN_TCM_new, self).__init__()
        cnn_in_dim = 4
        cnn_dim = 64
        res_flag = False

        # 频率维度压缩64，时间维度压缩12
        self.cnn = nn.Sequential(
            CausCnnBlock(cnn_in_dim, cnn_dim, kernel=(3, 3), stride=(1, 1), padding=(1, 0), use_res=res_flag),
            nn.MaxPool2d(kernel_size=(4, 1)),
            CausCnnBlock(cnn_dim, cnn_dim, kernel=(3, 3), stride=(1, 1), padding=(1, 0), use_res=res_flag),
            nn.MaxPool2d(kernel_size=(2, 1)),
            CausCnnBlock(cnn_dim, cnn_dim, kernel=(3, 3), stride=(1, 1), padding=(1, 0), use_res=res_flag),
            nn.MaxPool2d(kernel_size=(2, 2)),
            CausCnnBlock(cnn_dim, cnn_dim, kernel=(3, 3), stride=(1, 1), padding=(1, 0), use_res=res_flag),
            nn.MaxPool2d(kernel_size=(2, 2)),
            CausCnnBlock(cnn_dim, cnn_dim, kernel=(3, 3), stride=(1, 1), padding=(1, 0), use_res=res_flag),
            nn.MaxPool2d(kernel_size=(2, 3)),
        )

        ratio = 2
        rnn_in_dim = 256
        rnn_hid_dim = 256
        rnn_out_dim = 128*2*ratio
        # rnn_out_dim = num_classes
        rnn_bdflag = False
        if rnn_bdflag:
            rnn_ndirection = 2
        else:
            rnn_ndirection = 1
        self.rnn_bdflag = rnn_bdflag

        # rnn后的全连接层
        self.rnn_fc = nn.Sequential(
            torch.nn.Linear(in_features=rnn_hid_dim, out_features=rnn_out_dim),  # ,bias=False
            nn.Tanh(),
        )

        self.max_num_sources = max_num_sources

        self.dilations = [2 ** i for i in range(6)]

        self.tcm_input = nn.Sequential(
            nn.Conv2d(256, 64, kernel_size=1),
        )
        self.tcm_output = nn.Sequential(
            nn.Conv2d(64, 256, kernel_size=1),
        )
        self.tcn_layers = nn.ModuleList()

        self.tcn_layers.append(tcn_block(64, self.dilations[0], [64, 64, 64, True, True, 'ln', 5]))  ## layer_0
        for layers_i in range(1, len(self.dilations)):
            self.tcn_layers.append(
                tcn_block(self.tcn_layers[layers_i - 1].tcn_pw_out_channels, self.dilations[layers_i],
                          [64, 64, 64, True, True, 'ln', 5]))

    def forward(self, x):
        # 频域CNN

        x = self.cnn(x)  # [33, 64, 4, 104]

        # 特征维度
        nb, nch, nf, nt = x.shape  # (33,4,256,1249)

        # 维度转换
        x = x.contiguous().view(nb, -1, 1, x.size(3))  # (nb, nch*nf,nt), nt = 1

        # rnn
        fea_rnn_tcn = self.tcm_input(x)
        for indx, tcn in enumerate(self.tcn_layers):
            fea_rnn_tcn = tcn(fea_rnn_tcn)

        fea_rnn_out = self.tcm_output(fea_rnn_tcn)
        fea_rnn_out = torch.squeeze(fea_rnn_out, 2)
        fea_rnn_out = fea_rnn_out.permute(0, 2, 1)

        # 全连接层
        fea_rnn_fc = self.rnn_fc(fea_rnn_out) * self.max_num_sources      # (nb, nt, 2nf) 66,104,180

        return fea_rnn_fc


class CRNN_S80_v2(nn.Module):
    """ Proposed CRNN model
    """

    def __init__(self, max_num_sources=1, is_doa=False):
        super(CRNN_S80_v2, self).__init__()

        cnn_in_dim = 4
        cnn_dim = 64
        cnn_dim_mid = 128
        cnn_dim_out = 128
        res_flag = True
        self.is_doa = is_doa

        self.cnn = nn.Sequential(
            CausCnnBlock_dw(cnn_in_dim, cnn_dim, kernel=(3, 3), stride=(1, 1), padding=(1, 0), use_res=res_flag),
            nn.MaxPool2d(kernel_size=(4, 1)),
            CausCnnBlock_dw(cnn_dim, cnn_dim_mid, kernel=(3, 3), stride=(1, 1), padding=(1, 0), use_res=res_flag),
            nn.MaxPool2d(kernel_size=(2, 1)),
            CausCnnBlock_dw(cnn_dim_mid, cnn_dim_mid, kernel=(3, 3), stride=(1, 1), padding=(1, 0), use_res=res_flag),
            nn.MaxPool2d(kernel_size=(2, 2)),
            CausCnnBlock_dw(cnn_dim_mid, cnn_dim_mid, kernel=(3, 3), stride=(1, 1), padding=(1, 0), use_res=res_flag),
            nn.MaxPool2d(kernel_size=(2, 2)),
            CausCnnBlock_dw(cnn_dim_mid, cnn_dim_mid, kernel=(3, 3), stride=(1, 1), padding=(1, 0), use_res=res_flag),
            nn.MaxPool2d(kernel_size=(2, 3)),
        )
        ratio = 2

        rnn_hid_dim = 128
        rnn_out_dim = 128 * 2 * ratio
        rnn_ndirection = 1

        self.rnn_fc = nn.Sequential(
            # nn.Dropout(0.2),
            torch.nn.Linear(in_features=rnn_ndirection * rnn_hid_dim, out_features=rnn_out_dim),  # ,bias=False
            nn.Tanh(),
        )
        self.max_num_sources = max_num_sources

        self.dilations = [2 ** i for i in range(6)]

        self.tcm_input = nn.Sequential(
            nn.Conv2d(512, 128, kernel_size=1),
            # nn.PReLU()
        )
        self.tcm_output = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=1),
            # nn.PReLU()
        )
        self.tcn_layers = nn.ModuleList()

        self.tcn_layers.append(tcn_block(128, self.dilations[0], [128, 128, 128, False, True, 'ln', 5]))  ## layer_0
        for layers_i in range(1, len(self.dilations)):
            self.tcn_layers.append(
                tcn_block(self.tcn_layers[layers_i - 1].tcn_pw_out_channels, self.dilations[layers_i],
                          [128, 128, 128, False, True, 'ln', 5]))

    def forward(self, x):
        fea = x
        nb, _, nf, nt = fea.shape  # (66,4,256,1249)

        fea_cnn = self.cnn(fea)  # (nb, nch, nf, nt)
        fea_rnn_in = fea_cnn.view(nb, -1, 1, fea_cnn.size(3))  # (nb, nch*nf,nt), nt = 1

        fea_rnn_tcn = self.tcm_input(fea_rnn_in)
        for indx, tcn in enumerate(self.tcn_layers):
            fea_rnn_tcn = tcn(fea_rnn_tcn)

        fea_rnn_out = self.tcm_output(fea_rnn_tcn)
        fea_rnn_out = torch.squeeze(fea_rnn_out, 2)
        fea_rnn_out = fea_rnn_out.permute(0, 2, 1)
        fea_rnn_fc = self.rnn_fc(fea_rnn_out) * self.max_num_sources  # (nb, nt, 2nf) 66,104,512

        return fea_rnn_fc


class CRNN_S80_v2_48k(nn.Module):
    """ Proposed CRNN model
    """

    def __init__(self, max_num_sources=1, is_doa=False):
        super(CRNN_S80_v2_48k, self).__init__()

        cnn_in_dim = 4
        cnn_dim = 64
        cnn_dim_mid = 128
        cnn_dim_out = 128
        res_flag = True
        self.is_doa = is_doa
        self.cnn = nn.Sequential(
            CausCnnBlock_dw(cnn_in_dim, cnn_dim, kernel=(3, 3), stride=(1, 1), padding=(1, 0), use_res=res_flag),
            nn.MaxPool2d(kernel_size=(4, 1)),
            CausCnnBlock_dw(cnn_dim, cnn_dim_mid, kernel=(3, 3), stride=(1, 1), padding=(1, 0), use_res=res_flag),
            nn.MaxPool2d(kernel_size=(2, 1)),
            CausCnnBlock_dw(cnn_dim_mid, cnn_dim_mid, kernel=(3, 3), stride=(1, 1), padding=(1, 0), use_res=res_flag),
            nn.MaxPool2d(kernel_size=(2, 2)),
            CausCnnBlock_dw(cnn_dim_mid, cnn_dim_mid, kernel=(3, 3), stride=(1, 1), padding=(1, 0), use_res=res_flag),
            nn.MaxPool2d(kernel_size=(2, 2)),
            CausCnnBlock_dw(cnn_dim_mid, cnn_dim_mid, kernel=(3, 3), stride=(1, 1), padding=(1, 0), use_res=res_flag),
            nn.MaxPool2d(kernel_size=(2, 3)),
        )
        ratio = 2
        rnn_hid_dim = 128 * 4
        rnn_out_dim = 128 * 2 * ratio * 4
        rnn_ndirection = 1

        self.rnn_fc = nn.Sequential(
            torch.nn.Linear(in_features=rnn_ndirection * rnn_hid_dim, out_features=rnn_out_dim),  # ,bias=False
            nn.Tanh(),
        )
        self.max_num_sources = max_num_sources

        self.dilations = [2 ** i for i in range(6)]

        self.tcm_input = nn.Sequential(
            nn.Conv2d(512 * 4, 128 * 4, kernel_size=1),
            # nn.PReLU()
        )
        self.tcm_output = nn.Sequential(
            nn.Conv2d(128 * 4, 128 * 4, kernel_size=1),
            # nn.PReLU()
        )
        self.tcn_layers = nn.ModuleList()

        self.tcn_layers.append(tcn_block(128 * 4, self.dilations[0], [128 * 4, 128 * 4, 128 * 4, False, True, 'ln', 5]))  ## layer_0
        for layers_i in range(1, len(self.dilations)):
            self.tcn_layers.append(
                tcn_block(self.tcn_layers[layers_i - 1].tcn_pw_out_channels, self.dilations[layers_i],
                          [128 * 4, 128 * 4, 128 * 4, False, True, 'ln', 5]))

    def forward(self, x):
        fea = x
        nb, _, nf, nt = fea.shape  # (66,4,256,1249)
        fea_cnn = self.cnn(fea)  # (nb, nch, nf, nt)
        fea_rnn_in = fea_cnn.view(nb, -1, 1, fea_cnn.size(3))  # (nb, nch*nf,nt), nt = 1

        # print("fea_cnn", fea_cnn.shape)	# [24, 128, 16, 18]
        # print("fea_rnn_in", fea_rnn_in.shape)	# [24, 2048, 1, 18]
        fea_rnn_tcn = self.tcm_input(fea_rnn_in)
        for indx, tcn in enumerate(self.tcn_layers):
            fea_rnn_tcn = tcn(fea_rnn_tcn)

        fea_rnn_out = self.tcm_output(fea_rnn_tcn)
        fea_rnn_out = torch.squeeze(fea_rnn_out, 2)
        fea_rnn_out = fea_rnn_out.permute(0, 2, 1)
        fea_rnn_fc = self.rnn_fc(fea_rnn_out) * self.max_num_sources  # (nb, nt, 2nf) 66,104,512

        return fea_rnn_fc


if __name__ == "__main__":
    import torch
    import os
    print("time")
    x = torch.randn((1,4,256,298)).cuda()
    net = CRNN_S80_v2() # [1, 24, 512]
    # net = CRNN_NearIPD()
    net = net.cuda()

    # 打印 FLOPs (以 GFLOPs 为单位)
    # print(f'FLOPs: {flops.total() / 1e9:.2f} GFLOPs')
    ouput = net(x)
    print(ouput.shape)
    print('# parameters:', sum(param.numel() for param in net.parameters())/1000000,'M')
