import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.autograd


class Attention(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, groups=1, reduction=0.0625, kernel_num=4, min_channel=16, freq=16):
        super(Attention, self).__init__()
        attention_channel = max(int(in_planes * reduction), min_channel)
        self.kernel_size = kernel_size
        self.kernel_num = kernel_num
        self.temperature = 31.0

        # 频域动态
        hidden_planes = int(in_planes / 4)
        if hidden_planes < 4:
            hidden_planes = 4

        self.conv1d1 = nn.Conv1d(in_planes, hidden_planes, kernel_size, stride=1, padding=1, bias=False)
        self.bn = nn.BatchNorm1d(hidden_planes)
        self.relu = nn.ReLU(inplace=True)

        # 通道卷积
        self.channel_fc = nn.Conv1d(attention_channel, in_planes, 1, bias=True)
        self.func_channel = self.get_channel_attention

        # 滤波器卷积 滤波器卷积和通道卷积一样
        self.filter_fc = nn.Conv1d(attention_channel, kernel_num, 1, bias=True)
        self.func_filter = self.get_filter_attention

        # 空间卷积
        self.spatial_fc = nn.Conv1d(attention_channel*freq, kernel_size * kernel_size, 1, bias=True)
        self.func_spatial = self.get_spatial_attention

        # 核卷积
        self.kernel_fc = nn.Conv1d(attention_channel*freq, kernel_num * kernel_size * kernel_size, 1, bias=True)
        self.func_kernel = self.get_kernel_attention

        # 核权重初始化
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            if isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def get_channel_attention(self, x):
        # [33, 16, 1, 1] => [33, 64, 1, 1]        在信号上加权    Cin * F * 1
        # [33, 16, 16] => [33, 64, 16]
        channel_attention = torch.sigmoid(self.channel_fc(x).view(x.size(0), -1, x.size(2), 1) / self.temperature)
        return channel_attention

    def get_filter_attention(self, x):
        # [33, 16, 1, 1] => [33, 64, 1, 1]        在输出结果上加权  Cin * F * 1
        # [33, 16, 16] => [33, 64, 16]
        filter_attention = torch.sigmoid(self.filter_fc(x).view(x.size(0), -1, x.size(2), 1) / self.temperature)
        return filter_attention

    def get_spatial_attention(self, x):
        # [33, 16, 1, 1] => [33, 1, 1, 1, 3, 3]   在权重上加权    3*3
        # [33, 16, 16] => [33, 1, 1, 1, 3, 3]
        x = x.view(x.size(0),-1).unsqueeze(-1)    # [33, 16, 16] => [33, 256, 1]
        spatial_attention = self.spatial_fc(x).view(x.size(0), 1, 1, 1, self.kernel_size, self.kernel_size)  # [33,256,1] => [33,9,1] => [33,1,1,1,3,3]
        spatial_attention = torch.sigmoid(spatial_attention / self.temperature)
        return spatial_attention

    def get_kernel_attention(self, x):
        # [33, 16, 1, 1] => [33, 4, 1, 1, 1, 1]   在权重上加权    4   1,4,64,64,3,3
        # [33, 16, 16] => [33, 4, 1, 1, 3, 3]   在权重上加权    4
        x = x.view(x.size(0), -1).unsqueeze(-1)  # [33, 16, 16] => [33, 256, 1]
        kernel_attention = self.kernel_fc(x).view(x.size(0), -1, 1, 1, self.kernel_size, self.kernel_size)  # [33,256,1] => [33,4,1] => [33,4,1,1,1,1]
        kernel_attention = F.softmax(kernel_attention / self.temperature, dim=1)
        return kernel_attention

    def forward(self, x):
        # 在频域和时域都进行了池化
        # 仅在时域上进行池化
        x = torch.mean(x, dim=3)    # [33, 64, 16, 54] => [33, 64, 16]
        x = self.conv1d1(x)         # [33, 64, 16]  => [33, 16, 16]
        x = self.bn(x)
        x = self.relu(x)
        # x = self.conv1d2(x)                 # [33, 16, 16] => [33, 4, 16] => [33, 4, 1, 16, 1]
        # 生成核，从通道、滤波器、空间、核等四个方面生成注意力  [33, 16, 16, 1]
        return self.func_channel(x), self.func_filter(x), self.func_kernel(x)


class ODConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1,
                 reduction=0.0625, kernel_num=4, min_channel=16, freq=16):
        super(ODConv2d, self).__init__()
        self.in_planes = in_planes
        self.out_planes = out_planes
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        # 分组
        self.groups = groups
        self.kernel_num = kernel_num
        # 核权重生成注意力
        self.attention = Attention(in_planes, out_planes, kernel_size,
                                   reduction=reduction, kernel_num=kernel_num, min_channel=min_channel,freq=freq)
        self.weight = nn.Parameter(torch.randn(kernel_num, out_planes, in_planes, kernel_size, kernel_size),
                                   requires_grad=True)
        # 权重初始化
        for i in range(self.kernel_num):
            nn.init.kaiming_normal_(self.weight[i], mode='fan_out', nonlinearity='relu')


    def forward(self, x):
        # 注意力
        channel_attention, filter_attention, kernel_attention = self.attention(x)
        # 滤波器注意力
        filter_attention = filter_attention.unsqueeze(2)
        batch_size, in_planes, height, width = x.size()
        # 通道注意力
        x = x * channel_attention  # [33, 64, 18, 628]
        # 权重形状变换
        aggregate_weight = self.weight.view(-1, self.in_planes, self.kernel_size, self.kernel_size)
        # 卷积操作
        output = F.conv2d(x, weight=aggregate_weight, bias=None, stride=self.stride, padding=self.padding)
        output = output.view(batch_size, self.kernel_num, self.out_planes, output.size(-2), output.size(-1))
        # 滤波器注意力
        output = torch.sum(output * filter_attention, dim=1)
        return output
