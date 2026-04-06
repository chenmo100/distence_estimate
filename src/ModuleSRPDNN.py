import torch
import torch.nn as nn
import numpy as np
from Modules.DynamicConv import Dynamic_conv2d
from Modules.conformer import ConformerBlock

class CausCnnBlock1x1(nn.Module):
    # expansion = 1
    def __init__(self, inplanes, planes, kernel=(1,1), stride=(1,1), padding=(0,0)):
        super(CausCnnBlock1x1, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=kernel, stride=stride, padding=padding, bias=False)

    def forward(self, x):
        out = self.conv1(x)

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
        self.tcn_params         = tcn_parmas

        self.tcn_in_channels        = in_channels
        self.tcn_pw_in_channels     = self.tcn_params[0]
        self.tcn_mid_channels       = self.tcn_params[1]
        self.tcn_pw_out_channels    = self.tcn_params[2]
        self.tcn_gate_able          = self.tcn_params[3]
        self.tcn_res_able           = self.tcn_params[4]
        self.tcn_norm_type          = self.tcn_params[5]
        self.tcn_kernel_size        = self.tcn_params[6]
        self.padding = (self.tcn_kernel_size - 1) * dilation

        
        if self.tcn_pw_in_channels != 'None':
            if self.tcn_pw_in_channels == 0:
                self.tcn_pw_in_channels = self.tcn_in_channels
            self.tcn_pw_in = nn.Conv2d(self.tcn_in_channels, self.tcn_pw_in_channels, kernel_size = 1)
        else:
            self.tcn_pw_in = None
            self.tcn_pw_in_channels = self.tcn_in_channels

        if (np.max((self.tcn_pw_in_channels, self.tcn_mid_channels)) % np.min((self.tcn_pw_in_channels, self.tcn_mid_channels))) == 0:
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
                nn.Conv2d(self.tcn_pw_in_channels, self.tcn_mid_channels, kernel_size = (1, self.tcn_kernel_size), groups = self.groups, dilation=(1, dilation)),
                nn.Conv2d(self.tcn_mid_channels, self.tcn_mid_channels, kernel_size = 1, dilation=1),
                # nn.Conv2d(self.pw_in_channels, self.mid_channels, kernel_size = (1, kernel_size), dilation=(1, dilation))
            )
            if self.tcn_gate_able == True:
                self.tcn_branch_gate = nn.Sequential(
                    nn.PReLU(),
                    permute_block((0, 3, 2, 1)),
                    nn.LayerNorm(self.tcn_pw_in_channels),
                    permute_block((0, 3, 2, 1)),
                    nn.ConstantPad2d((self.padding, 0, 0, 0), 0.0),
                    nn.Conv2d(self.tcn_pw_in_channels, self.tcn_mid_channels, kernel_size = (1, self.tcn_kernel_size), groups = self.groups, dilation=(1, dilation)),  
                    nn.Conv2d(self.tcn_mid_channels, self.tcn_mid_channels, kernel_size = 1, dilation=1),
                    # nn.Conv2d(self.pw_in_channels, self.mid_channels, kernel_size = (1, kernel_size), dilation=(1, dilation)),
                    nn.Sigmoid()
                )
        else:
            self.tcn_branch_main = nn.Sequential(
                nn.PReLU(),
                nn.BatchNorm2d(self.tcn_pw_in_channels),
                nn.ConstantPad2d((self.padding, 0, 0, 0), 0.0),
                nn.Conv2d(self.tcn_pw_in_channels, self.tcn_mid_channels, kernel_size = (1, self.tcn_kernel_size), groups = self.groups, dilation=(1, dilation)),
                nn.Conv2d(self.tcn_mid_channels, self.tcn_mid_channels, kernel_size = 1, dilation=1),
                # nn.Conv2d(self.pw_in_channels, self.mid_channels, kernel_size = (1, kernel_size), dilation=(1, dilation))
            )
            if self.tcn_gate_able == True:
                self.tcn_branch_gate = nn.Sequential(
                    nn.PReLU(),
                    nn.BatchNorm2d(self.tcn_pw_in_channels),
                    nn.ConstantPad2d((self.padding, 0, 0, 0), 0.0),
                    nn.Conv2d(self.tcn_pw_in_channels, self.tcn_mid_channels, kernel_size = (1, self.tcn_kernel_size), groups = self.groups, dilation=(1, dilation)),  
                    nn.Conv2d(self.tcn_mid_channels, self.tcn_mid_channels, kernel_size = 1, dilation=1),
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
                    nn.Conv2d(self.tcn_mid_channels, self.tcn_pw_out_channels, kernel_size = 1)
                )
            else:
                self.tcn_pw_out = nn.Sequential(
                    nn.PReLU(),
                    nn.BatchNorm2d(self.tcn_mid_channels),
                    nn.Conv2d(self.tcn_mid_channels, self.tcn_pw_out_channels, kernel_size = 1)
                )
        else:
            self.tcn_pw_out = None
            self.tcn_pw_out_channels = self.tcn_mid_channels

        


        if self.tcn_in_channels != self.tcn_pw_out_channels and self.tcn_res_able == True:
            self.tcn_skiper = nn.Conv2d(self.tcn_in_channels, self.tcn_pw_out_channels, kernel_size = 1, dilation=1) 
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

class CausCnnBlock(nn.Module): 
    """ Function: Basic causal convolutional block
    """
    # expansion = 1
    def __init__(self, inplanes, planes, kernel=(3,3), stride=(1,1), padding=(1,2), use_res=True, downsample=None):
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
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        if self.pad[1] !=0:
            out = out[:,:,:,:-self.pad[1]]

        out = self.conv2(out)
        out = self.bn2(out)
        if self.pad[1] != 0:
            out = out[:, :, :, :-self.pad[1]]

        # if self.use_res == True:
        # 	if self.is_first:
        # 		residual = self.downsample(x)
        # 	out += residual

        out = self.relu(out)

        return out

class CausCnnBlock_basic(nn.Module): 
    """
    Function: Basic causal convolutional block
    """
    # expansion = 1
    def __init__(self, inp_dim,out_dim,cnn_hidden_dim=128, kernel=(3,3), stride=(1,1), padding=(1,2)):
        super(CausCnnBlock_basic, self).__init__()

        # convlutional layers
        self.conv1 = nn.Conv2d(inp_dim, cnn_hidden_dim, kernel_size=kernel, stride=stride, padding=padding, bias=False)
        self.conv2 = nn.Conv2d(cnn_hidden_dim, cnn_hidden_dim, kernel_size=kernel, stride=stride, padding=padding, bias=False)
        self.conv3 = nn.Conv2d(cnn_hidden_dim, out_dim, kernel_size=kernel, stride=stride, padding=padding, bias=False)

        # Time compression
        self.pooling1 = nn.AvgPool2d(kernel_size=(1, 3))
        self.pooling2 = nn.AvgPool2d(kernel_size=(1, 4))
        self.pad = padding
        self.relu = nn.ReLU(inplace=True)
        self.tanh = nn.Tanh()
    def forward(self, x):
        out = self.conv1(x)
        out = self.relu(out)
        out = out[:, :, :, :-self.pad[1]]
        out = self.pooling1(out)
        out = self.conv2(out)
        out = self.relu(out)
        out = out[:, :, :, :-self.pad[1]]
        out = self.pooling2(out)
        out = self.conv3(out)
        out = out[:, :, :, :-self.pad[1]]
        out = self.tanh(out)
        return out

class CausDwCnnBlock(nn.Module): 
    """ Function: Basic causal convolutional block
    """
    # expansion = 1
    def __init__(self, inplanes, planes, kernel=(3,3), stride=(1,1), padding=(1,2), use_res=True, downsample=None):
        super(CausDwCnnBlock, self).__init__()
        self.depth_conv1 = nn.Conv2d(inplanes, inplanes, kernel_size=kernel, stride=stride, padding=padding, bias=False, groups=inplanes)

        self.point_conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, stride=stride, bias=False)

        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

        self.depth_conv2 = nn.Conv2d(planes, planes, kernel_size=kernel, stride=stride, padding=padding, bias=False, groups=planes)

        self.point_conv2 = nn.Conv2d(planes, planes, kernel_size=1, stride=stride, bias=False)

        self.bn2 = nn.BatchNorm2d(planes)

        self.downsample = downsample
        self.stride = stride
        self.pad = padding
        self.use_res = use_res

    def forward(self, x):
        residual = x

        out = self.depth_conv1(x)
        out = self.point_conv1(out)
        out = self.bn1(out)
        out = self.relu(out)

        if self.pad[1] !=0:
            out = out[:,:,:,:-self.pad[1]]

        out = self.depth_conv2(out)
        out = self.point_conv2(out)

        out = self.bn2(out)
        if self.pad[1] != 0:
            out = out[:, :, :, :-self.pad[1]]

        # if self.use_res == True:
        # 	if self.is_first:
        # 		residual = self.downsample(x)
        # 	out += residual

        out = self.relu(out)

        return out

class CRNN(nn.Module):
    """ Proposed CRNN model
    """
    def __init__(self, max_num_sources=1, is_doa=False):
        super(CRNN, self).__init__()

        cnn_in_dim = 4
        cnn_dim = 64
        cnn_dim_out = 64
        res_flag = True
        self.is_doa = is_doa
        self.cnn = nn.Sequential(
                CausCnnBlock(cnn_in_dim, cnn_dim, kernel=(3,3), stride=(1,1), padding=(1,2), use_res=res_flag),
                nn.MaxPool2d(kernel_size=(4, 1)),
                CausCnnBlock(cnn_dim, cnn_dim, kernel=(3,3), stride=(1,1), padding=(1,2), use_res=res_flag),
                nn.MaxPool2d(kernel_size=(2, 1)),
                CausCnnBlock(cnn_dim, cnn_dim, kernel=(3,3), stride=(1,1), padding=(1,2), use_res=res_flag),
                nn.MaxPool2d(kernel_size=(2, 2)),
                CausCnnBlock(cnn_dim, cnn_dim, kernel=(3,3), stride=(1,1), padding=(1,2), use_res=res_flag),
                nn.MaxPool2d(kernel_size=(2, 2)),
                CausCnnBlock(cnn_dim, cnn_dim_out, kernel=(3,3), stride=(1,1), padding=(1,2), use_res=res_flag),
                nn.MaxPool2d(kernel_size=(2, 3)),
            )

        ratio = 2
        rnn_in_dim = 256
        rnn_hid_dim = 256
        rnn_out_dim = 128*2*ratio
        rnn_bdflag = False
        if rnn_bdflag:
            rnn_ndirection = 2
        else:
            rnn_ndirection = 1
        self.rnn_bdflag = rnn_bdflag
        # self.rnn = torch.nn.LSTM(input_size=rnn_in_dim, hidden_size=rnn_hid_dim, num_layers=2, batch_first=True,
        #                                  bias=True, dropout=0.4, bidirectional=rnn_bdflag)
        self.rnn = torch.nn.GRU(input_size=rnn_in_dim, hidden_size=rnn_hid_dim, num_layers=1,
                                batch_first=True, bias=True, dropout=0.4, bidirectional=rnn_bdflag)

        self.rnn_fc = nn.Sequential(
            # nn.Dropout(0.2),
            torch.nn.Linear(in_features=rnn_ndirection * rnn_hid_dim, out_features=rnn_out_dim),  # ,bias=False
            nn.Tanh(),
        )
        self.max_num_sources = max_num_sources
        # if self.is_doa:
        self.doa = nn.Linear(512,180)

    def forward(self, x):
        fea = x
        nb, _, nf, nt = fea.shape # (66,4,256,1249)

        fea_cnn = self.cnn(fea)  # (nb, nch, nf, nt)
        fea_rnn_in = fea_cnn.view(nb, -1, fea_cnn.size(3))  # (nb, nch*nf,nt), nt = 1
        fea_rnn_in = fea_rnn_in.permute(0, 2, 1)  # (nb, nt, nfea)

        fea_rnn, _ = self.rnn(fea_rnn_in)
        fea_rnn_fc = self.rnn_fc(fea_rnn)*self.max_num_sources # (nb, nt, 2nf) 66,104,512
        # fea_rnn_fc = torch.zeros((132,104,512)).to(fea.device)

        if self.is_doa:
            fea_rnn_fc = self.doa(fea_rnn_fc)
        return fea_rnn_fc

class CRNN_TCM(nn.Module):
    """ Proposed CRNN model
    """
    def __init__(self, max_num_sources=1, is_doa=False):
        super(CRNN_TCM, self).__init__()

        cnn_in_dim = 4
        cnn_dim = 64
        cnn_dim_out = 64
        res_flag = True
        self.is_doa = is_doa
        self.cnn = nn.Sequential(
                CausCnnBlock(cnn_in_dim, cnn_dim, kernel=(3,3), stride=(1,1), padding=(1,2), use_res=res_flag),
                nn.MaxPool2d(kernel_size=(4, 1)),
                CausCnnBlock(cnn_dim, cnn_dim, kernel=(3,3), stride=(1,1), padding=(1,2), use_res=res_flag),
                nn.MaxPool2d(kernel_size=(2, 1)),
                CausCnnBlock(cnn_dim, cnn_dim, kernel=(3,3), stride=(1,1), padding=(1,2), use_res=res_flag),
                nn.MaxPool2d(kernel_size=(2, 2)),
                CausCnnBlock(cnn_dim, cnn_dim, kernel=(3,3), stride=(1,1), padding=(1,2), use_res=res_flag),
                nn.MaxPool2d(kernel_size=(2, 2)),
                CausCnnBlock(cnn_dim, cnn_dim_out, kernel=(3,3), stride=(1,1), padding=(1,2), use_res=res_flag),
                nn.MaxPool2d(kernel_size=(2, 3)),
            )

        ratio = 2
        rnn_in_dim = 256
        rnn_hid_dim = 256
        rnn_out_dim = 128*2*ratio
        rnn_bdflag = False
        if rnn_bdflag:
            rnn_ndirection = 2
        else:
            rnn_ndirection = 1
        self.rnn_bdflag = rnn_bdflag
        # self.rnn = torch.nn.LSTM(input_size=rnn_in_dim, hidden_size=rnn_hid_dim, num_layers=2, batch_first=True,
        #                                  bias=True, dropout=0.4, bidirectional=rnn_bdflag)
        self.rnn = torch.nn.GRU(input_size=rnn_in_dim, hidden_size=rnn_hid_dim, num_layers=1,
                                batch_first=True, bias=True, dropout=0.4, bidirectional=rnn_bdflag)


        self.rnn_fc = nn.Sequential(
            # nn.Dropout(0.2),
            torch.nn.Linear(in_features=rnn_ndirection * rnn_hid_dim, out_features=rnn_out_dim),  # ,bias=False
            nn.Tanh(),
        )
        self.max_num_sources = max_num_sources

        self.dilations = [2 ** i for i in range(6)]
            
        self.tcm_input = nn.Sequential(
                nn.Conv2d(256, 64, kernel_size = 1),
                # nn.PReLU()
            )
        self.tcm_output = nn.Sequential(
                nn.Conv2d(64, 256, kernel_size = 1),
                # nn.PReLU()
            )
        self.tcn_layers = nn.ModuleList()
            
        self.tcn_layers.append(tcn_block(64, self.dilations[0], [64, 64, 64, True, True, 'ln', 5]))                   ## layer_0
        for layers_i in range(1,len(self.dilations)):
            self.tcn_layers.append(tcn_block(self.tcn_layers[layers_i-1].tcn_pw_out_channels, self.dilations[layers_i], [64, 64, 64, True, True, 'ln', 5]))

    def forward(self, x):
        fea = x
        nb, _, nf, nt = fea.shape # (66,4,256,1249)

        fea_cnn = self.cnn(fea)  # (nb, nch, nf, nt)
        fea_rnn_in = fea_cnn.view(nb, -1, 1, fea_cnn.size(3))  # (nb, nch*nf,nt), nt = 1
        # fea_rnn_in = fea_rnn_in.permute(0, 2, 1)  # (nb, nt, nfea)

        # fea_rnn, _ = self.rnn(fea_rnn_in)
        fea_rnn_tcn = self.tcm_input(fea_rnn_in)
        for indx, tcn in enumerate(self.tcn_layers):
            fea_rnn_tcn = tcn(fea_rnn_tcn)
                  
        fea_rnn_out = self.tcm_output(fea_rnn_tcn)
        fea_rnn_out = torch.squeeze(fea_rnn_out, 2)
        fea_rnn_out = fea_rnn_out.permute(0,2,1)
        fea_rnn_fc = self.rnn_fc(fea_rnn_out)*self.max_num_sources # (nb, nt, 2nf) 66,104,512

        return fea_rnn_fc

class CRNN_stage_1(nn.Module):
    """ Proposed CRNN model
    """
    def __init__(self, max_num_sources=1, is_doa=False):
        super(CRNN_stage_1, self).__init__()

        cnn_in_dim = 4
        cnn_dim = 64
        cnn_dim_out = 64
        res_flag = True
        self.is_doa = is_doa
        self.cnn = nn.Sequential(
                CausCnnBlock(cnn_in_dim, cnn_dim, kernel=(3,3), stride=(1,1), padding=(1,2), use_res=res_flag),
                nn.MaxPool2d(kernel_size=(4, 1)),
                CausCnnBlock(cnn_dim, cnn_dim, kernel=(3,3), stride=(1,1), padding=(1,2), use_res=res_flag),
                nn.MaxPool2d(kernel_size=(2, 1)),
                CausCnnBlock(cnn_dim, cnn_dim, kernel=(3,3), stride=(1,1), padding=(1,2), use_res=res_flag),
                nn.MaxPool2d(kernel_size=(2, 2)),
                CausCnnBlock(cnn_dim, cnn_dim, kernel=(3,3), stride=(1,1), padding=(1,2), use_res=res_flag),
                nn.MaxPool2d(kernel_size=(2, 2)),
                CausCnnBlock(cnn_dim, cnn_dim_out, kernel=(3,3), stride=(1,1), padding=(1,2), use_res=res_flag),
                nn.MaxPool2d(kernel_size=(2, 3)),
            )


        # rnn_in_dim = 256
        # rnn_hid_dim = 256

        # self.rnn = torch.nn.LSTM(input_size=rnn_in_dim, hidden_size=rnn_hid_dim, num_layers=2, batch_first=True,
        #                                  bias=True, dropout=0.4, bidirectional=rnn_bdflag)
        # self.rnn = torch.nn.GRU(input_size=rnn_in_dim, hidden_size=rnn_hid_dim, num_layers=1,
        # 						batch_first=True, bias=True, dropout=0.4, bidirectional=rnn_bdflag)



    def forward(self, x):
        fea = x
        nb, _, nf, nt = fea.shape # (66,4,256,1249)

        fea_cnn = self.cnn(fea)  # (nb, nch, nf, nt)
        fea_rnn_in = fea_cnn.view(nb, -1, 1, fea_cnn.size(3))  # (nb, nch*nf,nt), nt = 1
        # fea_rnn_in = fea_rnn_in.permute(0, 2, 1)  # (nb, nt, nfea)

        return fea_rnn_in

class CRNN_stage_2(nn.Module):
    """ Proposed CRNN model
    """
    def __init__(self, max_num_sources=1, is_doa=False):
        super(CRNN_stage_2, self).__init__()
        rnn_hid_dim = 256
        ratio = 2
        rnn_out_dim = 128*2*ratio
        rnn_bdflag = False
        if rnn_bdflag:
            rnn_ndirection = 2
        else:
            rnn_ndirection = 1
        self.rnn_bdflag = rnn_bdflag
        self.dilations = [2 ** i for i in range(6)]
            
        self.tcm_input = nn.Sequential(
                nn.Conv2d(256, 64, kernel_size = 1),
                # nn.PReLU()
            )
        self.tcm_output = nn.Sequential(
                nn.Conv2d(64, 256, kernel_size = 1),
                # nn.PReLU()
            )

        self.rnn_fc = nn.Sequential(
            # nn.Dropout(0.2),
            torch.nn.Linear(in_features=rnn_ndirection * rnn_hid_dim, out_features=rnn_out_dim),  # ,bias=False
            nn.Tanh(),
        )
        self.max_num_sources = max_num_sources

        self.tcn_layers = nn.ModuleList()
            
        self.tcn_layers.append(tcn_block(64, self.dilations[0], [64, 64, 64, False, True, 'ln', 5]))                   ## layer_0
        for layers_i in range(1,len(self.dilations)):
            self.tcn_layers.append(tcn_block(self.tcn_layers[layers_i-1].tcn_pw_out_channels, self.dilations[layers_i], [64, 64, 64, False, True, 'ln', 5]))


    def forward(self, fea_rnn_in):
        # fea_rnn, _ = self.rnn(fea_rnn_in)
        fea_rnn_tcn = self.tcm_input(fea_rnn_in)
        for indx, tcn in enumerate(self.tcn_layers):
            fea_rnn_tcn = tcn(fea_rnn_tcn)
                  
        fea_rnn_out = self.tcm_output(fea_rnn_tcn)
        fea_rnn_out = torch.squeeze(fea_rnn_out, 2)
        fea_rnn_out = fea_rnn_out.permute(0,2,1)
        fea_rnn_fc = self.rnn_fc(fea_rnn_out)*self.max_num_sources # (nb, nt, 2nf) 66,104,512

        return fea_rnn_fc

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

class CRNN_cm(nn.Module):
    """ Proposed CRNN model
        reduction:
        cell_num_ratio:
        cell_inplane_ratio:
        cell_outplane_ratio:
        nolocal_basis_ratio:
    """
    def __init__(self, max_num_sources=2):
        super(CRNN, self).__init__()
        cnn_in_dim = 4
        cnn_dim = 64
        res_flag = False

        self.cnn = nn.Sequential(
                DynamicCausCnnBlock(cnn_in_dim, cnn_dim, kernel=3, stride=1, padding=0, use_res=res_flag, freq=8),
                nn.MaxPool2d(kernel_size=(4, 1)),
                DynamicCausCnnBlock(cnn_dim, cnn_dim, kernel=3, stride=1, padding=0, use_res=res_flag, freq=8),
                nn.MaxPool2d(kernel_size=(2, 1)),
                DynamicCausCnnBlock(cnn_dim, cnn_dim, kernel=3, stride=1, padding=0, use_res=res_flag, freq=8),
                nn.MaxPool2d(kernel_size=(2, 2)),
                DynamicCausCnnBlock(cnn_dim, cnn_dim, kernel=3, stride=1, padding=0, use_res=res_flag, freq=8),
                nn.MaxPool2d(kernel_size=(2, 2)),
                DynamicCausCnnBlock(cnn_dim, cnn_dim, kernel=3, stride=1, padding=0, use_res=res_flag,freq=8),     # 8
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
        self.rnn = torch.nn.GRU(input_size=rnn_in_dim, hidden_size=rnn_hid_dim, num_layers=1,
                                batch_first=True, bias=True, dropout=0.4, bidirectional=rnn_bdflag)

        # self.dropout1 = nn.Dropout(0.4)
        # rnn后的全连接层
        self.rnn_fc = nn.Sequential(
            torch.nn.Linear(in_features=rnn_hid_dim, out_features=rnn_out_dim),  # ,bias=False
            nn.Tanh(),
        )

        self.max_num_sources = max_num_sources
        self.conformer = ConformerBlock(
             dim=256,
        )

    def forward(self, x):
        # 频域CNN



        x = self.cnn(x)  # [33, 64, 4, 104]

        # 特征维度
        nb, nch, nf, nt = x.shape  # (33,4,256,1249)

        # 维度转换
        x = x.contiguous().view(nb, -1, x.size(3))  # (nb, nch*nf,nt), nt = 1

        x = x.permute(0, 2, 1)  # (nb, nt, nfea)

        # cnn
        x = self.conformer(x)

        # rnn
        x, _ = self.rnn(x)

        # 全连接层
        fea_rnn_fc = self.rnn_fc(x) * self.max_num_sources      # (nb, nt, 2nf) 66,104,180

        return fea_rnn_fc

class CRNN_TCM_cm(nn.Module):
    """ Proposed CRNN model
        reduction:
        cell_num_ratio:
        cell_inplane_ratio:
        cell_outplane_ratio:
        nolocal_basis_ratio:
    """
    def __init__(self, max_num_sources=2):
        super(CRNN_TCM, self).__init__()
        cnn_in_dim = 4
        cnn_dim = 64
        res_flag = False

        self.cnn = nn.Sequential(
                DynamicCausCnnBlock(cnn_in_dim, cnn_dim, kernel=3, stride=1, padding=0, use_res=res_flag, freq=8),
                nn.MaxPool2d(kernel_size=(4, 1)),
                DynamicCausCnnBlock(cnn_dim, cnn_dim, kernel=3, stride=1, padding=0, use_res=res_flag, freq=8),
                nn.MaxPool2d(kernel_size=(2, 1)),
                DynamicCausCnnBlock(cnn_dim, cnn_dim, kernel=3, stride=1, padding=0, use_res=res_flag, freq=8),
                nn.MaxPool2d(kernel_size=(2, 2)),
                DynamicCausCnnBlock(cnn_dim, cnn_dim, kernel=3, stride=1, padding=0, use_res=res_flag, freq=8),
                nn.MaxPool2d(kernel_size=(2, 2)),
                DynamicCausCnnBlock(cnn_dim, cnn_dim, kernel=3, stride=1, padding=0, use_res=res_flag,freq=8),     # 8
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
            # nn.PReLU()
        )
        self.tcm_output = nn.Sequential(
            nn.Conv2d(64, 256, kernel_size=1),
            # nn.PReLU()
        )
        self.tcn_layers = nn.ModuleList()

        self.tcn_layers.append(tcn_block(64, self.dilations[0], [64, 64, 64, True, True, 'ln', 5]))  ## layer_0
        for layers_i in range(1, len(self.dilations)):
            self.tcn_layers.append(
                tcn_block(self.tcn_layers[layers_i - 1].tcn_pw_out_channels, self.dilations[layers_i],
                          [64, 64, 64, True, True, 'ln', 5]))


    def forward(self, x):
        # 频域CNN

        x = self.cnn(x)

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

if __name__ == "__main__":
    import torch
    device = torch.device("cuda:1")

    input = torch.randn((1,4,256,1249)).to(device)
    net = CRNN().to(device)

    # input = torch.randn((1,4,256,10)).to(device)
    # net = DOA_CNN().to(device)
    ouput = net(input)

    print('# parameters:', sum(param.numel() for param in net.parameters()))

