import numpy as np
import torch
import torch.nn as nn
# from mamba_ssm import Mamba
import torch.nn.functional as F

class Dynamic_conv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size=3, stride=1, padding=0, bias=False, n_basis_kernels=1,freq=0,
                 temperature=31, pool_dim='freq', mode="cnn"):
        super(Dynamic_conv2d, self).__init__()

        # 输入通道数
        self.in_planes = in_planes
        # 输出通道数
        self.out_planes = out_planes
        # 卷积核大小
        self.kernel_size = kernel_size
        # 卷积步幅，默认1
        self.stride = stride
        # 卷积填充，默认0
        self.padding = padding
        # 池化维度，默认freq
        self.pool_dim = pool_dim

        # 基础卷积核的数量，默认4
        self.n_basis_kernels = n_basis_kernels
        # 定义了一个自注意力机制用于生成动态卷积核的权重
        self.attention = attention2d(in_planes,out_planes, self.kernel_size, self.stride, self.padding, n_basis_kernels,
                                     temperature, pool_dim, mode, freq)
        # # 权重参数（自定义）
        # self.weight = nn.Parameter(torch.randn(n_basis_kernels, out_planes, in_planes, self.kernel_size, self.kernel_size),
        #                            requires_grad=True)
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=1, padding=(1,2), bias=False)

        # 偏执参数（自定义）
        # if bias:
        #     self.bias = nn.Parameter(torch.Tensor(n_basis_kernels, out_planes))
        # else:
        #     self.bias = None
        #
        # # 使用Kaiming初始化方法对每个基础卷积核进行初始化
        # for i in range(self.n_basis_kernels):
        #     nn.init.kaiming_normal_(self.weight[i])

    def forward(self, x): #x size : [bs, in_chan, frames, freqs]

        # [33, 64, 64, 1249] b * c * f * t
        # 池化维度

        # batch数量
        batch_size = x.size(0)

        # 用于自定义卷积操作 256 * 64 * 3 * 3
        # aggregate_weight = self.weight.view(-1, self.in_planes, self.kernel_size, self.kernel_size) # size : [n_ker * out_chan, in_chan]

        output = self.conv(x)

        if self.pool_dim in ['freq', 'chan']:
            softmax_attention = self.attention(output).unsqueeze(1).unsqueeze(4)  # size : [bs, 1, chan, frames, 1]
        elif self.pool_dim == 'time':
            softmax_attention = self.attention(output).unsqueeze(1).unsqueeze(3)  # size : [bs, 1, chan, 1, freqs]
        elif self.pool_dim == 'both':
            softmax_attention = self.attention(output).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)  # size : [bs, n_ker, 1, 1, 1]


        # softmax_attention = self.attention(output).unsqueeze(1).unsqueeze(4)  # size : [bs, 1, chan, frames, 1]
        output = output.view(batch_size, self.n_basis_kernels, self.out_planes, output.size(-2), output.size(-1))
        # output size : [bs, n_ker, out_chan, freqs, times]

        # 池化维度
        if self.pool_dim in ['freq', 'chan']:
            assert softmax_attention.shape[-2] == output.shape[-2]
        elif self.pool_dim == 'time':
            assert softmax_attention.shape[-1] == output.shape[-1]

        # 加权 在n_ker上加权,[bs, 1, chan, freqs, 1]
        output = torch.sum(output * softmax_attention, dim=1)  # output size : [bs, out_chan, frames, freqs]
        return output

class attention2d(nn.Module):
    def __init__(self, in_planes,out_planes, kernel_size, stride, padding, n_basis_kernels, temperature, pool_dim ,mode,freq=0,):
        super(attention2d, self).__init__()
        # 池化维度
        self.pool_dim = pool_dim
        self.mode = mode
        self.temperature = temperature
        self.sigmoid = nn.Sigmoid()
        hidden_planes = int(in_planes / 4)

        if hidden_planes < 4:
            hidden_planes = 4
        if not pool_dim == 'both':
            if mode == 'cnn':
                # 当使用time卷积时，将padding改成2。其他情况继续为1
                self.conv1d1 = nn.Conv1d(in_planes, hidden_planes, kernel_size, stride=stride, padding=1, bias=False)
                self.bn = nn.BatchNorm1d(hidden_planes)
                self.relu = nn.ReLU(inplace=True)
                self.conv1d2 = nn.Conv1d(hidden_planes, out_planes, 1, bias=True)
                for m in self.modules():
                    if isinstance(m, nn.Conv1d):
                        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                        if m.bias is not None:
                            nn.init.constant_(m.bias, 0)
                    if isinstance(m, nn.BatchNorm1d):
                        nn.init.constant_(m.weight, 1)
                        nn.init.constant_(m.bias, 0)
            else:
                self.fc1 = nn.Linear(freq, hidden_planes)    #
                self.relu = nn.ReLU(inplace=True)
                self.fc2 = nn.Linear(hidden_planes, freq)
        else:
            self.fc1 = nn.Linear(in_planes, hidden_planes)
            self.relu = nn.ReLU(inplace=True)
            self.fc2 = nn.Linear(hidden_planes, n_basis_kernels)


    def forward(self, x): #x size : [bs, chan, frames, freqs]
        # print("pool_dim", self.pool_dim)
        if self.pool_dim == 'freq':
            x = torch.mean(x, dim=3)  #x size : [bs, chan, frames]
        elif self.pool_dim == 'time':
            x = torch.mean(x, dim=2)  #x size : [bs, chan, freqs]
        elif self.pool_dim == 'both':
            x = F.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1)
        elif self.pool_dim == 'chan':
            x = torch.mean(x, dim=1)  #x size : [bs, freqs, frames]

        if not self.pool_dim == 'both':
            # cnn
            if self.mode == "cnn":
                x = self.conv1d1(x)               #x size : [bs, hid_chan, frames]
                x = self.bn(x)
                x = self.relu(x)
                x = self.conv1d2(x)
            # fc
            else:
                b, c, f = x.shape
                x = x.view(b * c,f)           # x size : [bs, chan, freq] => [bs, chan * freq]
                x = self.fc1(x)               # x size : [bs, chan * freq] => [bs, hidden_chan]
                x = self.relu(x)
                x = self.fc2(x)               # x size : [bs, hidden_chan] => [bs, out_chan]
                x = x.view(b,c,f)              # x size : [bs, out_chan] => [bs, chan * freq]

        else:
            x = self.fc1(x)               # x size : [bs, hid_chan]
            x = self.relu(x)
            x = self.fc2(x)               # x size : [bs, n_ker]

        return F.softmax(x / self.temperature, dim=1)
        # return self.sigmoid(x / self.temperature)




