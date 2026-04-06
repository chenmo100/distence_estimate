import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.autograd
from itertools import repeat
import collections.abc
import math
from functools import partial


def parse(x, n):
    if isinstance(x, collections.abc.Iterable):
        if len(x) == 1:
            return list(repeat(x[0], n))
        elif len(x) == n:
            return x
        else:
            raise ValueError('length of x should be 1 or n')
    else:
        return list(repeat(x, n))


class Attention(nn.Module):
    def __init__(self, in_planes, reduction, num_static_cell, num_local_mixture, norm_layer=nn.BatchNorm1d,
                 cell_num_ratio=1.0, nonlocal_basis_ratio=1.0, start_cell_idx=None):
        super(Attention, self).__init__()
        hidden_planes = max(int(in_planes * reduction), 16) # 16
        self.kw_planes_per_mixture = num_static_cell + 1    # 19
        self.num_local_mixture = num_local_mixture          # 9
        self.kw_planes = self.kw_planes_per_mixture * num_local_mixture # 171
        self.num_local_cell = int(cell_num_ratio * num_local_mixture)   # 9
        self.num_nonlocal_cell = num_static_cell - self.num_local_cell  # 9
        self.start_cell_idx = start_cell_idx                            # 0
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        # 全连接层
        self.fc1 = nn.Linear(in_planes, hidden_planes, bias=(norm_layer is not nn.BatchNorm1d))
        self.norm1 = norm_layer(hidden_planes)
        self.act1 = nn.ReLU(inplace=True)

        if nonlocal_basis_ratio >= 1.0:
            # 主要是个占位符，什么都不做
            self.map_to_cell = nn.Identity()
            # 全连接层
            self.fc2 = nn.Linear(hidden_planes, self.kw_planes, bias=True)
            # self.conv1d1 = nn.Conv1d(in_planes, hidden_planes, 3, stride=1, padding=1, bias=False)
            # # 批归一化
            # self.bn = nn.BatchNorm1d(hidden_planes)
            # # relu激活函数
            # self.relu = nn.ReLU(inplace=True)
            # # 一维卷积
            # self.conv1d2 = nn.Conv1d(hidden_planes, self.kw_planes, 1, bias=True)
        else:
            self.map_to_cell = self.map_to_cell_basis
            self.num_basis = max(int(self.num_nonlocal_cell * nonlocal_basis_ratio), 16)
            self.fc2 = nn.Linear(hidden_planes, (self.num_local_cell + self.num_basis + 1) * num_local_mixture, bias=False)
            self.fc3 = nn.Linear(self.num_basis, self.num_nonlocal_cell, bias=False)
            self.basis_bias = nn.Parameter(torch.zeros([self.kw_planes]), requires_grad=True).float()

        self.temp_bias = torch.zeros([self.kw_planes], requires_grad=False).float()
        self.temp_value = 0
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            if isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def update_temperature(self, temp_value):
        self.temp_value = temp_value

    def init_temperature(self, start_cell_idx, num_cell_per_mixture):
        if num_cell_per_mixture >= 1.0:
            num_cell_per_mixture = int(num_cell_per_mixture)
            for idx in range(self.num_local_mixture):
                assigned_kernel_idx = int(idx * self.kw_planes_per_mixture + start_cell_idx)
                self.temp_bias[assigned_kernel_idx] = 1
                start_cell_idx += num_cell_per_mixture
            return start_cell_idx
        else:
            num_mixture_per_cell = int(1.0 / num_cell_per_mixture)
            for idx in range(self.num_local_mixture):
                if idx % num_mixture_per_cell == (idx // num_mixture_per_cell) % num_mixture_per_cell:
                    assigned_kernel_idx = int(idx * self.kw_planes_per_mixture + start_cell_idx)
                    self.temp_bias[assigned_kernel_idx] = 1
                    start_cell_idx += 1
                else:
                    assigned_kernel_idx = int(idx * self.kw_planes_per_mixture + self.kw_planes_per_mixture - 1)
                    self.temp_bias[assigned_kernel_idx] = 1
            return start_cell_idx

    # 映射到基础单元
    def map_to_cell_basis(self, x):
        x = x.reshape([-1, self.num_local_cell + self.num_basis + 1])
        x_local, x_nonlocal, x_zero = x[:, :self.num_local_cell], x[:, self.num_local_cell:-1], x[:, -1:]
        x_nonlocal = self.fc3(x_nonlocal)
        x = torch.cat([x_nonlocal[:, :self.start_cell_idx], x_local, x_nonlocal[:, self.start_cell_idx:], x_zero], dim=1)
        x = x.reshape(-1, self.kw_planes) + self.basis_bias.reshape(1, -1)
        return x

    def forward(self, x):
        # 平均池化  [33, 64, 32, 1251]
        x = self.avgpool(x.reshape(*x.shape[:2], -1)).squeeze(dim=-1) # [33, 64]
        # fc1 + bn + relu
        x = self.act1(self.norm1(self.fc1(x))) # [33, 16]
        # fc2
        x = self.map_to_cell(self.fc2(x)).reshape(-1, self.kw_planes_per_mixture) # [33,171] => [297, 19]
        # # 池化频率轴
        # x = torch.mean(x, dim=3)
        # x = self.conv1d1(x)  # x size : [bs, hid_chan, frames]
        # x = self.bn(x)
        # x = self.relu(x)
        # x = self.conv1d2(x)
        # print(np.shape(x))#[33 171 32]
        # 对张量x进行归一化处理
        x = x / (torch.sum(torch.abs(x), dim=1).view(-1, 1) + 1e-3) # [297, 19]
        # 进行加权平衡 kw_planes为卷积核的数量
        x = (1.0 - self.temp_value) * x.reshape(-1, self.kw_planes) \
            + self.temp_value * self.temp_bias.to(x.device).view(1, -1)     # [33, 171]
        return x.reshape(-1, self.kw_planes_per_mixture)[:, :-1]            # [297, 18]

class attention2d(nn.Module):
    def __init__(self, in_planes, kernel_size, stride, padding, n_basis_kernels, temperature, pool_dim):
        super(attention2d, self).__init__()
        # 池化维度
        self.pool_dim = pool_dim
        #
        self.temperature = temperature
        # 隐藏层的输入
        hidden_planes = int(in_planes / 4)

        if hidden_planes < 4:
            hidden_planes = 4

        if not pool_dim == 'both':
            # 一维卷积
            self.conv1d1 = nn.Conv1d(in_planes, hidden_planes, kernel_size, stride=stride, padding=padding, bias=False)
            # 批归一化
            self.bn = nn.BatchNorm1d(hidden_planes)
            # relu激活函数
            self.relu = nn.ReLU(inplace=True)
            # 一维卷积
            self.conv1d2 = nn.Conv1d(hidden_planes, n_basis_kernels, 1, bias=True)
            for m in self.modules():
                if isinstance(m, nn.Conv1d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                if isinstance(m, nn.BatchNorm1d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)
        else:
            # 全连接层
            self.fc1 = nn.Linear(in_planes, hidden_planes)
            # relu激活
            self.relu = nn.ReLU(inplace=True)
            # 全连接层
            self.fc2 = nn.Linear(hidden_planes, n_basis_kernels)


    def forward(self, x): #x size : [bs, chan, frames, freqs]
        # print("pool_dim", self.pool_dim)
        if self.pool_dim == 'freq':
            x = torch.mean(x, dim=3)  #x size : [bs, chan, frames]
        elif self.pool_dim == 'time':
            x = torch.mean(x, dim=2)  #x size : [bs, chan, freqs]
        elif self.pool_dim == 'both':
            # x = torch.mean(torch.mean(x, dim=2), dim=1)  #x size : [bs, chan]
            x = F.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1)
        elif self.pool_dim == 'chan':
            x = torch.mean(x, dim=1)  #x size : [bs, freqs, frames]

        if not self.pool_dim == 'both':
            # print("x1:",np.shape(x))
            x = self.conv1d1(x)               #x size : [bs, hid_chan, frames]
            # print("x2:", np.shape(x))
            x = self.bn(x)
            x = self.relu(x)
            x = self.conv1d2(x)               #x size : [bs, n_ker, frames]
            # print("x3:", np.shape(x))
        else:
            x = self.fc1(x)               #x size : [bs, hid_chan]
            x = self.relu(x)
            x = self.fc2(x)               #x size : [bs, n_ker]

        return F.softmax(x / self.temperature, 1)

class KWconvNd(nn.Module):
    dimension = None
    permute = None
    func_conv = None

    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1,
                 bias=False, warehouse_id=None, warehouse_manager=None):
        super(KWconvNd, self).__init__()
        self.in_planes = in_planes
        self.out_planes = out_planes
        self.kernel_size = parse(kernel_size, self.dimension)
        self.stride = parse(stride, self.dimension)
        self.padding = parse(padding, self.dimension)
        self.dilation = parse(dilation, self.dimension)
        self.groups = groups
        # 偏执
        self.bias = nn.Parameter(torch.zeros([self.out_planes]), requires_grad=True).float() if bias else None
        # 仓库id
        self.warehouse_id = warehouse_id
        # 仓库管理员
        self.warehouse_manager = [warehouse_manager]  # avoid repeat registration for warehouse manager

    def init_attention(self, cell, start_cell_idx, reduction, cell_num_ratio, norm_layer, nonlocal_basis_ratio=1.0):
        self.cell_shape = cell.shape # [M, C_{out}, C_{in}, D, H, W] [18, 64, 64, 1, 1]
        self.groups_out_channel = self.out_planes // self.cell_shape[1]
        self.groups_in_channel = self.in_planes // self.cell_shape[2] // self.groups
        self.groups_spatial = 1
        for idx in range(len(self.kernel_size)):
            self.groups_spatial = self.groups_spatial * self.kernel_size[idx] // self.cell_shape[3 + idx]
        num_local_mixture = self.groups_out_channel * self.groups_in_channel * self.groups_spatial
        self.attention = Attention(self.in_planes, reduction, self.cell_shape[0], num_local_mixture,
                                   norm_layer=norm_layer, nonlocal_basis_ratio=nonlocal_basis_ratio,
                                   cell_num_ratio=cell_num_ratio, start_cell_idx=start_cell_idx)
        self.attention2d = attention2d(self.in_planes, 3, 1, 1, 4,
                                     31, pool_dim="freq")
        return self.attention.init_temperature(start_cell_idx, cell_num_ratio)

    def forward(self, x):
        # 生成权重
        # kw_attention = self.attention(x) # [297, 18]
        softmax_attention = self.attention2d(x).unsqueeze(2).unsqueeze(4)

        batch_size = x.shape[0]   # 297
        # x = x.reshape(1, -1, *x.shape[2:]) # [1, 2112, 32, 1251]

        # 从仓库中提取权重 [18, 64, 64, 1, 1]
        weight = self.warehouse_manager[0].take_cell(self.warehouse_id).reshape(self.cell_shape[0], -1) # [18, 4096]
        # 权重 矩阵乘法，注意力和权重相乘
        # aggregate_weight = torch.mm(kw_attention, weight) # [297, 4096]
        # aggregate_weight = aggregate_weight.reshape([batch_size, self.groups_spatial, self.groups_out_channel,
        #                                              self.groups_in_channel, *self.cell_shape[1:]]) # [33, 9, 1, 1, 64, 64, 1, 1]
        # aggregate_weight = aggregate_weight.permute(*self.permute)  # [33, 1, 64, 1, 64, 9, 1, 1]
        aggregate_weight = weight.reshape(-1, self.in_planes // self.groups, *self.kernel_size)   # [2112, 64, 3, 3] [128, 64, 3, 3]
        # 256 * 64 * 3 * 3

        # 卷积操作
        # output = self.func_conv(x, weight=aggregate_weight, bias=None, stride=self.stride, padding=self.padding,
        #                         dilation=self.dilation, groups=self.groups * batch_size)
        print("x",np.shape(x))
        output = F.conv2d(x, weight=aggregate_weight, bias=None, stride=self.stride, padding=self.padding)  # [33, 128, 32, 1251]
        output = output.view(33, 4, self.out_planes, output.size(-2), output.size(-1))

        # output = output.view(batch_size, self.out_planes, *output.shape[2:])
        # if self.bias is not None:
        #     output = output + self.bias.reshape(1, -1, *([1]*self.dimension))

        # 进行频域注意力加权
        output = torch.sum(output * softmax_attention, dim=1)
        return output

class KWConv1d(KWconvNd):
    dimension = 1
    permute = (0, 2, 4, 3, 5, 1, 6)
    func_conv = F.conv1d


class KWConv2d(KWconvNd):
    dimension = 2
    permute = (0, 2, 4, 3, 5, 1, 6, 7)
    func_conv = F.conv2d


class KWConv3d(KWconvNd):
    dimension = 3
    permute = (0, 2, 4, 3, 5, 1, 6, 7, 8)
    func_conv = F.conv3d


class KWLinear(nn.Module):
    dimension = 1

    def __init__(self, *args, **kwargs):
        super(KWLinear, self).__init__()
        self.conv = KWConv1d(*args, **kwargs)

    def forward(self, x):
        shape = x.shape
        x = self.conv(x.reshape(shape[0], -1, shape[-1]).transpose(1, 2))
        x = x.transpose(1, 2).reshape(*shape[:-1], -1)
        return x


class Warehouse_Manager(nn.Module):
    def __init__(self, reduction=0.0625, cell_num_ratio=1, cell_inplane_ratio=1,
                 cell_outplane_ratio=1, sharing_range=(), nonlocal_basis_ratio=1,
                 norm_layer=nn.BatchNorm1d, spatial_partition=True):
        """
        Create a Kernel Warehouse manager for a network.
        Args:
            reduction (float or tuple): reduction ratio for hidden plane
            cell_num_ratio (float or tuple): number of kernel cells in warehouse / number of kernel cells divided
                        from convolutional layers, set cell_num_ratio >= max(cell_inplane_ratio, cell_outplane_ratio)
                        for applying temperature initialization strategy properly
            cell_inplane_ratio (float or tuple): input channels of kernel cells / the greatest common divisor for
                        input channels of convolutional layers
            cell_outplane_ratio (float or tuple): input channels of kernel cells / the greatest common divisor for
                        output channels of convolutional layers
            sharing_range (tuple): range of warehouse sharing.
                        For example, if the input is ["layer", "conv"], the convolutional layer "stageA_layerB_convC"
                        will be assigned to the warehouse "stageA_layer_conv"
            nonlocal_basis_ratio (float or tuple): reduction ratio for mapping kernel cells belongs to other layers
                        into fewer kernel cells in the attention module of a layer to reduce parameters, enabled if
                        nonlocal_basis_ratio < 1.
            spatial_partition (bool or tuple): If ``True``, splits kernels into cells along spatial dimension.
        """
        super(Warehouse_Manager, self).__init__()
        # 共享范围
        self.sharing_range = sharing_range
        # 仓库list
        self.warehouse_list = {}
        self.reduction = reduction
        # 内核沿着空间维度拆分为单元格
        self.spatial_partition = spatial_partition
        # 仓库中的核细胞数/分裂的核细胞数
        self.cell_num_ratio = cell_num_ratio
        # 核细胞的输出通道/卷积层输出通道的最大公约数 卷积层的输出通道
        self.cell_outplane_ratio = cell_outplane_ratio
        # 核细胞的输入通道/的最大公约数 卷积层的输入通道
        self.cell_inplane_ratio = cell_inplane_ratio
        # 归一化层
        self.norm_layer = norm_layer
        # 映射核细胞的约简率属于其他层 进入更少的核单元，在注意模块的一层减少参数，启用如果
        self.nonlocal_basis_ratio = nonlocal_basis_ratio

    def fuse_warehouse_name(self, warehouse_name):
        fused_names = []
        for sub_name in warehouse_name.split('_'):
            match_name = sub_name
            for sharing_name in self.sharing_range:
                if str.startswith(match_name, sharing_name):
                    match_name = sharing_name
            fused_names.append(match_name)
        fused_names = '_'.join(fused_names)
        return fused_names

    def reserve(self, in_planes, out_planes, kernel_size=1, stride=1, padding=0, dilation=1, groups=1,
                bias=True, warehouse_name='default', enabled=True, layer_type='conv2d'):
        """
        Create a dynamic convolution layer without convolutional weights and record its information.
        创建一个没有权值的动态卷积层
        Args:
            warehouse_name (str): the warehouse name of current layer
            enabled (bool): If ``False``, return a vanilla convolutional layer defined in pytorch.
            layer_type (str): 'conv1d', 'conv2d', 'conv3d' or 'linear'
        """
        kw_mapping = {'conv1d': KWConv1d, 'conv2d': KWConv2d, 'conv3d': KWConv3d, 'linear': KWLinear}
        org_mapping = {'conv1d': nn.Conv1d, 'conv2d': nn.Conv2d, 'conv3d': nn.Conv3d, 'linear': nn.Linear}

        if not enabled:
            layer_type = org_mapping[layer_type]
            if layer_type is nn.Linear:
                return layer_type(in_planes, out_planes, bias=bias)
            else:
                return layer_type(in_planes, out_planes, kernel_size, stride=stride, padding=padding, dilation=dilation,
                                  groups=groups, bias=bias)
        else:
            # 层的类型
            layer_type = kw_mapping[layer_type] # KWConv2d
            # 仓库名
            warehouse_name = self.fuse_warehouse_name(warehouse_name) # stage0_layer_conv stage1_layer_conv stage2_layer_conv
            # 权重的形状
            weight_shape = [out_planes, in_planes // groups, *parse(kernel_size, layer_type.dimension)] # [64, 64, 3, 3]

            if warehouse_name not in self.warehouse_list.keys():
                self.warehouse_list[warehouse_name] = []
            # 仓库类型
            self.warehouse_list[warehouse_name].append(weight_shape)

            # print(list(self.warehouse_list.keys()).index(warehouse_name))  # 00 11 22
            # 层的类型
            return layer_type(in_planes, out_planes, kernel_size, stride=stride, padding=padding,
                              dilation=dilation, groups=groups, bias=bias,
                              warehouse_id=int(list(self.warehouse_list.keys()).index(warehouse_name)),
                              warehouse_manager=self)

    def store(self):
        warehouse_names = list(self.warehouse_list.keys())
        self.reduction = parse(self.reduction, len(warehouse_names))
        self.spatial_partition = parse(self.spatial_partition, len(warehouse_names))
        self.cell_num_ratio = parse(self.cell_num_ratio, len(warehouse_names))
        self.cell_outplane_ratio = parse(self.cell_outplane_ratio, len(warehouse_names))
        self.cell_inplane_ratio = parse(self.cell_inplane_ratio, len(warehouse_names))
        self.weights = nn.ParameterList()

        for idx, warehouse_name in enumerate(self.warehouse_list.keys()):
            # [64, 64, 3, 3]
            warehouse = self.warehouse_list[warehouse_name]
            dimension = len(warehouse[0]) - 2
            # 计算最大公约数 64 64 [3,3]
            out_plane_gcd, in_plane_gcd, kernel_size = warehouse[0][0], warehouse[0][1], warehouse[0][2:]
            for layer in warehouse:
                out_plane_gcd = math.gcd(out_plane_gcd, layer[0])   # 64
                in_plane_gcd = math.gcd(in_plane_gcd, layer[1])     # 64
                if not self.spatial_partition[idx]:
                    assert kernel_size == layer[2:]

            cell_in_plane = max(int(in_plane_gcd * self.cell_inplane_ratio[idx]), 1)    # 64
            cell_out_plane = max(int(out_plane_gcd * self.cell_outplane_ratio[idx]), 1)     # 64
            cell_kernel_size = parse(1, dimension) if self.spatial_partition[idx] else kernel_size  # [1,1]

            # 计算每个阶段要计算的混合物总数
            num_total_mixtures = 0
            for layer in warehouse:
                groups_channel = int(layer[0] // cell_out_plane * layer[1] // cell_in_plane) # 1
                groups_spatial = 1


                for d in range(dimension):
                    groups_spatial = int(groups_spatial * layer[2 + d] // cell_kernel_size[d])

                num_layer_mixtures = groups_spatial * groups_channel
                num_total_mixtures += num_layer_mixtures

            # 在权重仓库中添加权重
            self.weights.append(nn.Parameter(torch.randn(
                max(int(num_total_mixtures * self.cell_num_ratio[idx]), 1),
                cell_out_plane, cell_in_plane, *cell_kernel_size), requires_grad=True))     # [18, 64, 64, 1, 1]

    def allocate(self, network, _init_weights=partial(nn.init.kaiming_normal_, mode='fan_out', nonlinearity='relu')):
        # 仓库的数量
        num_warehouse = len(self.weights)   # 3
        end_idxs = [0] * num_warehouse      # [0,0,0]
        for layer in network.modules():
            if isinstance(layer, KWconvNd):
                # 仓库id
                warehouse_idx = layer.warehouse_id  # 0 0 1 1
                print(warehouse_idx)
                start_cell_idx = end_idxs[warehouse_idx]    # 0 9 0 9
                print(start_cell_idx)
                end_cell_idx = layer.init_attention(self.weights[warehouse_idx],        # 9 18 9 18
                                                    start_cell_idx,
                                                    self.reduction[warehouse_idx],
                                                    self.cell_num_ratio[warehouse_idx],
                                                    norm_layer=self.norm_layer,
                                                    nonlocal_basis_ratio=self.nonlocal_basis_ratio)
                # 初始化权重 根据仓库id提取权重，根据cell网格分成不同的权重
                # print(np.shape(self.weights[warehouse_idx][start_cell_idx:end_cell_idx])) [9, 64, 64, 1, 1]
                _init_weights(self.weights[warehouse_idx][start_cell_idx:end_cell_idx].view(
                    -1, *self.weights[warehouse_idx].shape[2:]))    # [576, 64, 1, 1]
                # 更新仓库id对应的权重
                end_idxs[warehouse_idx] = end_cell_idx
        #
        for warehouse_idx in range(len(end_idxs)):
            # print(warehouse_idx) 0 1 2
            # print(end_idxs[warehouse_idx]) 18 18 18
            assert end_idxs[warehouse_idx] == self.weights[warehouse_idx].shape[0]

    # 提取对应仓库id的权重
    def take_cell(self, warehouse_idx):
        return self.weights[warehouse_idx]

