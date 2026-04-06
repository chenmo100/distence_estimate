import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from copy import deepcopy
from itertools import permutations
from scipy.optimize import linear_sum_assignment
from scipy.signal import get_window
import torch.nn.functional as F
from scipy.stats import gaussian_kde
import os
# from mayavi import mlab
import numpy as np
# %% Complex number operations
from matplotlib import cm
from matplotlib.colors import Normalize

# core_pairs = [
# 				(0, 9), (1, 10), (2, 11), (3, 12),
# 				(4, 13), (5, 14), (6, 15), (7, 16),
# 				(8, 17), (9, 18), (10, 0), (11, 1),
# 				(12, 2), (13, 3), (14, 4), (15, 5),
# 				(16, 6), (17, 7), (18, 8), (0, 8),
# 				(1, 9), (2, 10), (3, 11), (4, 12),
# 				(5, 13), (6, 14), (7, 15), (8, 16),
# 				(9, 17), (10, 18), (11, 0), (12, 1),
# 				(13, 2), (14, 3), (15, 4), (16, 5),
# 				(17, 6), (18, 7)
# 			]
plt.rcParams['font.sans-serif'] = ['SimHei']   # 思源黑体
plt.rcParams['axes.unicode_minus'] = False     # 允许负号正常显示

core_pairs = [
                (0, 9), (1, 10), (2, 11), (3, 12),
                (4, 13), (5, 14), (6, 15), (7, 16),
                (8, 17), (9, 18), (10, 0), (11, 1),
                (12, 2), (13, 3), (14, 4), (15, 5),
                (16, 6), (17, 7), (18, 8), (0, 8),
                (1, 9), (2, 10), (3, 11), (4, 12),
                (5, 13), (6, 14), (7, 15), (8, 16),
                (9, 17), (10, 18), (11, 0), (12, 1),
                (13, 2), (14, 3), (15, 4), (16, 5),
                (17, 6), (18, 7), (0, 7), (1, 8), (2, 9),
                (3, 10), (4, 11), (5, 12), (6, 13), (7, 14),
                (8, 15), (9, 16), (10, 17), (11, 18), (12, 0),
                (13, 1), (14, 2), (15, 3), (16, 4), (17, 5), (18, 6)
            ]
mic_location = np.array((
      (0.255, 0.0, 0.0),
      (0.24118339663366184, 0.08279836464719428, 0.0),
      (0.20123082989608038, 0.15662424173586528, 0.0),
      (0.13947178032121887, 0.21347745195694479, 0.0),
      (0.0625987992209038, 0.24719706781452924, 0.0),
      (-0.02105773309544473, 0.2541290457167008, 0.0),
      (-0.10243233328650717, 0.23352219829703966, 0.0),
      (-0.17270680076456393, 0.18760959722164858, 0.0),
      (-0.22426580655765468, 0.12136658522445379, 0.0),
      (-0.2515221323676942, 0.04197162052158718, 0.0),
      (-0.2515221323676942, -0.041971620521587115, 0.0),
      (-0.2242658065576547, -0.12136658522445375, 0.0),
      (-0.17270680076456407, -0.18760959722164847, 0.0),
      (-0.10243233328650732, -0.2335221982970396, 0.0),
      (-0.02105773309544485, -0.2541290457167008, 0.0),
      (0.0625987992209037, -0.24719706781452927, 0.0),
      (0.1394717803212188, -0.21347745195694484, 0.0),
      (0.20123082989608032, -0.15662424173586537, 0.0),
      (0.24118339663366184, -0.08279836464719435, 0.0),
      (0.0, 0.0, 0.0)
    ))

def complex_multiplication(x, y):
    return torch.stack([x[..., 0] * y[..., 0] - x[..., 1] * y[..., 1], x[..., 0] * y[..., 1] + x[..., 1] * y[..., 0]],
                       dim=-1)


def complex_conjugate_multiplication(x, y):
    return torch.stack([x[..., 0] * y[..., 0] + x[..., 1] * y[..., 1], x[..., 1] * y[..., 0] - x[..., 0] * y[..., 1]],
                       dim=-1)


def complex_cart2polar(x):
    mod = torch.sqrt(complex_conjugate_multiplication(x, x)[..., 0])
    phase = torch.atan2(x[..., 1], x[..., 0])
    return torch.stack((mod, phase), dim=-1)


def init_kernels(win_len, win_inc, fft_len, win_type=None, invers=False):
    if win_type == 'None' or win_type is None:
        window = np.ones(win_len)
    else:
        window = get_window(win_type, win_len, fftbins=True)  # **0.5

    N = fft_len  # fft长度
    fourier_basis = np.fft.rfft(np.eye(N))[:win_len]
    real_kernel = np.real(fourier_basis)
    imag_kernel = np.imag(fourier_basis)
    kernel = np.concatenate([real_kernel, imag_kernel], 1).T

    if invers:
        kernel = np.linalg.pinv(kernel).T

    kernel = kernel * window
    kernel = kernel[:, None, :]
    return torch.from_numpy(kernel.astype(np.float32)), torch.from_numpy(window[None, :, None].astype(np.float32))


class ConvSTFT(nn.Module):

    def __init__(self, win_len, win_inc, fft_len=None, win_type='hamming', feature_type='real', fix=True):
        super(ConvSTFT, self).__init__()

        if fft_len == None:
            self.fft_len = np.int(2 ** np.ceil(np.log2(win_len)))
        else:
            self.fft_len = fft_len

        kernel, _ = init_kernels(win_len, win_inc, self.fft_len, win_type)
        # self.weight = nn.Parameter(kernel, requires_grad=(not fix))
        self.register_buffer('weight', kernel)
        self.feature_type = feature_type
        self.stride = win_inc
        self.win_len = win_len
        self.dim = self.fft_len

    def forward(self, inputs):
        if inputs.dim() == 3:
            inputs = torch.unsqueeze(inputs, 1)

        nb = inputs.shape[0]
        nsample = inputs.shape[-2]
        nf = int(self.fft_len / 2) + 1

        nch = inputs.shape[-1]
        nt = np.floor((nsample - self.win_len) / self.stride + 1).astype(int)
        outputs = torch.zeros((nb, nf, nt, nch), dtype=torch.complex64).to(inputs.device)
        self.weight = self.weight.to(inputs.device)

        # outputs = []
        for i in range(nch):
            tmp_stft = F.conv1d(inputs[..., i], self.weight, stride=self.stride)
            tmp_real = tmp_stft[:, :self.fft_len // 2 + 1]
            tmp_imag = tmp_stft[:, self.fft_len // 2 + 1:]
            combined_tensor = torch.complex(tmp_real, tmp_imag)
            outputs[..., i] = combined_tensor

        # outputs = torch.stack(outputs, dim=3)
        if self.feature_type == 'complex':
            return outputs
        else:
            dim = self.dim // 2 + 1
            real = outputs[:, :dim, :]
            imag = outputs[:, dim:, :]
            mags = torch.sqrt(real ** 2 + imag ** 2)
            phase = torch.atan2(imag, real)
            return mags, phase


# def init_kernels(win_len, win_inc, fft_len, win_type=None, invers=False):
# 	if win_type == 'None' or win_type is None:
# 		window = np.ones(win_len)
# 	else:
# 		window = get_window(win_type, win_len, fftbins=True)  # **0.5
#
# 	N = fft_len
# 	fourier_basis = np.fft.rfft(np.eye(N))[:win_len]
# 	real_kernel = np.real(fourier_basis)
# 	imag_kernel = np.imag(fourier_basis)
# 	kernel = np.concatenate([real_kernel, imag_kernel], 1).T
#
# 	if invers:
# 		kernel = np.linalg.pinv(kernel).T
#
# 	kernel = kernel * window
# 	kernel = kernel[:, None, :]
# 	return torch.from_numpy(kernel.astype(np.float32)), torch.from_numpy(window[None, :, None].astype(np.float32))
#
#
# class ConvSTFT(nn.Module):
#
# 	def __init__(self, win_len, win_inc, fft_len=None, win_type='hamming', feature_type='real', fix=True):
# 		super(ConvSTFT, self).__init__()
#
# 		if fft_len == None:
# 			self.fft_len = np.int(2 ** np.ceil(np.log2(win_len)))
# 		else:
# 			self.fft_len = fft_len
#
# 		kernel, _ = init_kernels(win_len, win_inc, self.fft_len, win_type)
# 		self.register_buffer('weight', kernel)
# 		self.feature_type = feature_type
# 		self.stride = win_inc
# 		self.win_len = win_len
# 		self.dim = self.fft_len
#
# 	def forward(self, inputs):
# 		if inputs.dim() == 3:
# 			inputs = torch.unsqueeze(inputs, 1)
#
# 		nb = inputs.shape[0]
# 		nsample = inputs.shape[-2]
# 		nf = int(self.fft_len / 2) + 1
#
# 		nch = inputs.shape[-1]
# 		nt = np.floor((nsample - self.win_len) / self.stride + 1).astype(int) + 2
# 		outputs = torch.zeros((nb, nf, nt, nch), dtype=torch.complex64).to(inputs.device)
# 		self.weight = self.weight.to(inputs.device)
#
# 		# outputs = []
# 		for i in range(nch):
# 			tmp_input = F.pad(inputs[..., i], [self.win_len - self.stride, self.win_len - self.stride])
# 			tmp_stft = F.conv1d(tmp_input, self.weight, stride=self.stride)
# 			tmp_real = tmp_stft[:, :self.fft_len // 2 + 1]
# 			tmp_imag = tmp_stft[:, self.fft_len // 2 + 1:]
# 			combined_tensor = torch.complex(tmp_real, tmp_imag)
# 			outputs[..., i] = combined_tensor
#
# 		# outputs = torch.stack(outputs, dim=3)
# 		if self.feature_type == 'complex':
# 			return outputs
# 		else:
# 			dim = self.dim // 2 + 1
# 			real = outputs[:, :dim, :]
# 			imag = outputs[:, dim:, :]
# 			mags = torch.sqrt(real ** 2 + imag ** 2)
# 			phase = torch.atan2(imag, real)
# 			return mags, phase


class STFT(nn.Module):
    """ Function: Get STFT coefficients of microphone signals (batch processing by pytorch)
        Args:       win_len         - the length of frame / window
                    win_shift_ratio - the ratio between frame shift and frame length
                    nfft            - the number of fft points
                    win             - window type
                                    'boxcar': a rectangular window (equivalent to no window at all)
                                    'hann': a Hann window
                    signal          - the microphone signals in time domain (nbatch, nsample, nch)
        Returns:    stft            - STFT coefficients (nbatch, nf, nt, nch)
    """

    def __init__(self, win_len, win_shift_ratio, nfft, win='hann'):
        super(STFT, self).__init__()

        self.win_len = win_len
        self.win_shift_ratio = win_shift_ratio
        self.nfft = nfft
        self.win = win

    def forward(self, signal):

        nsample = signal.shape[-2]
        nch = signal.shape[-1]
        win_shift = int(self.win_len * self.win_shift_ratio)
        nf = int(self.nfft / 2) + 1

        nb = signal.shape[0]
        nt = np.floor((nsample - self.win_len) / win_shift + 1).astype(int)
        # nt = int((nsample) / win_shift) + 1  # for iSTFT
        stft = torch.zeros((nb, nf, nt, nch), dtype=torch.complex64).to(signal.device)

        if self.win == 'hann':
            window = torch.hann_window(window_length=self.win_len, device=signal.device)
        for ch_idx in range(0, nch, 1):
            # print("signal:", signal[:, :, ch_idx].shape)
            # print("stft:", torch.stft(signal[:, :, ch_idx], n_fft=self.nfft, hop_length=win_shift, win_length=self.win_len,
            # 					   window=window, center=False, normalized=False, return_complex=False).shape)
            stft[:, :, :, ch_idx] = torch.stft(signal[:, :, ch_idx], n_fft=self.nfft, hop_length=win_shift,
                                               win_length=self.win_len,
                                               window=window, center=False, normalized=False,
                                               return_complex=True)  # [1, 257, 249]

        # stft[:, :, :, ch_idx] = torch.stft(signal[:, :, ch_idx], n_fft = nfft, hop_length = win_shift, win_length = win_len,
        #    window = window, center = True, normalized = False, return_complex = True)  # for iSTFT

        return stft


class ISTFT(nn.Module):
    """ Function: Get inverse STFT (batch processing by pytorch)
        Args:		stft            - STFT coefficients (nbatch, nf, nt, nch)
                    win_len         - the length of frame / window
                    win_shift_ratio - the ratio between frame shift and frame length
                    nfft            - the number of fft points
        Returns:	signal          - time-domain microphone signals (nbatch, nsample, nch)
    """

    def __init__(self, win_len, win_shift_ratio, nfft):
        super(ISTFT, self).__init__()

        self.win_len = win_len
        self.win_shift_ratio = win_shift_ratio
        self.nfft = nfft

    def forward(self, stft):
        nf = stft.shape[-3]
        nt = stft.shape[-2]
        nch = stft.shape[-1]
        nb = stft.shape[0]
        win_shift = int(self.win_len * self.win_shift_ratio)
        nsample = (nt - 1) * win_shift
        signal = torch.zeros((nb, nsample, nch)).to(stft.device)
        for ch_idx in range(0, nch, 1):
            signal_temp = torch.istft(stft[:, :, :, ch_idx], n_fft=self.nfft, hop_length=win_shift,
                                      win_length=self.win_len,
                                      center=True, normalized=False, return_complex=False)
            signal[:, :, ch_idx] = signal_temp[:, 0:nsample]

        return signal


class getMetric(nn.Module):
    """ Function: Calculate metrics with localization results
        Examples:
            getmetric = at_module.getMetric(source_mode='single')
            metric = getmetric(doa_gt, vad_gt, doa_est, vad_est, ae_mode=['azi,'ele'], ae_TH=30, useVAD=True, vad_TH=vad_TH, metric_unfold=True)

            getmetric = getMetric(source_mode='multiple')
            metric = getmetric(doa_gt, vad_gt, doa_est, vad_est, ae_mode=['azi,'ele'], ae_TH=30, useVAD=True, vad_TH=[2/3, 0.2]], metric_unfold=True)
    """

    def __init__(self, source_mode='multiple', large_number=10000, invalid_source_idx=10, eps=+1e-5):
        """ Args:
                source_mode	- 'single', 'multiple'
        """
        super(getMetric, self).__init__()

        self.source_mode = source_mode
        self.inf = large_number
        self.invlid_sidx = invalid_source_idx
        self.eps = eps

    def forward(self, doa_gt, vad_gt, doa_est, vad_est, ae_mode, ae_TH=30, useVAD=True, vad_TH=[2 / 3, 0.2],
                metric_unfold=False):
        """ Args:
                doa_gt, doa_est - (nb, nt, 2, ns) in degrees
                vad_gt, vad_est - (nb, nt, ns)
                ae_mode 		- angle error mode, [*, *, *], * - 'azi', 'ele', 'aziele'
                ae_TH			- angle error threshold, namely azimuth error threshold in degrees
                vad_TH 			- VAD threshold, [gtVAD_TH, estVAD_TH]
                metric_unfold	- False for dictionary, True for list
            Returns:
                ACC, MAE or ACC, MDR, FA,R MAE, RMSE - [*, *, *]
        """
        device = doa_gt.device
        if self.source_mode == 'single':

            nbatch, nt, naziele, nsources = doa_est.shape
            if useVAD == False:
                vad_gt = torch.ones((nbatch, nt, nsources)).to(device)
                vad_est = torch.ones((nbatch, nt, nsources)).to(device)
            else:
                vad_gt = vad_gt > vad_TH[0]
                vad_est = vad_est > vad_TH[1]
            vad_est = vad_est * vad_gt

            azi_error = self.angular_error(doa_est[:, :, 1, :], doa_gt[:, :, 1, :], 'azi')
            ele_error = self.angular_error(doa_est[:, :, 0, :], doa_gt[:, :, 0, :], 'ele')
            aziele_error = self.angular_error(doa_est.permute(2, 0, 1, 3), doa_gt.permute(2, 0, 1, 3), 'aziele')

            corr_flag = ((azi_error < ae_TH) + 0.0) * vad_est  # Accorrding to azimuth error
            act_flag = 1 * vad_gt
            K_corr = torch.sum(corr_flag)
            ACC = torch.sum(corr_flag) / torch.sum(act_flag)
            MAE = []
            if 'ele' in ae_mode:
                MAE += [torch.sum(vad_gt * ele_error) / torch.sum(act_flag)]
            if 'azi' in ae_mode:
                MAE += [torch.sum(vad_gt * azi_error) / torch.sum(act_flag)]
            # MAE += [torch.sum(corr_flag * azi_error) / torch.sum(act_flag)]
            if 'aziele' in ae_mode:
                MAE += [torch.sum(vad_gt * aziele_error) / torch.sum(act_flag)]

            MAE = torch.tensor(MAE)
            metric = {}
            metric['ACC'] = ACC
            metric['MAE'] = MAE

            if metric_unfold:
                metric, key_list = self.unfold_metric(metric)
                return metric, key_list
            else:
                return metric

        elif self.source_mode == 'multiple':
            nbatch = doa_est.shape[0]
            nmode = len(ae_mode)
            acc = torch.zeros(nbatch, nmode)
            mdr = torch.zeros(nbatch, nmode)
            far = torch.zeros(nbatch, nmode)
            mae = torch.zeros(nbatch, nmode)
            rmse = torch.zeros(nbatch, nmode)
            for b_idx in range(nbatch):
                doa_gt_one = doa_gt[b_idx, ...]
                doa_est_one = doa_est[b_idx, ...]
                # print(doa_gt_one.shape)
                nt = doa_gt_one.shape[0]
                num_sources_gt = doa_gt_one.shape[2]
                num_sources_est = doa_est_one.shape[2]

                if useVAD == False:
                    vad_gt_one = torch.ones((nt, num_sources_gt)).to(device)
                    vad_est_one = torch.ones((nt, num_sources_est)).to(device)
                else:
                    vad_gt_one = vad_gt[b_idx, ...]
                    vad_est_one = vad_est[b_idx, ...]
                    vad_gt_one = vad_gt_one > vad_TH[0]
                    vad_est_one = vad_est_one > vad_TH[1]

                corr_flag = torch.zeros((nt, num_sources_gt, nmode)).to(device)
                azi_error = torch.zeros((nt, num_sources_gt)).to(device)
                ele_error = torch.zeros((nt, num_sources_gt)).to(device)
                aziele_error = torch.zeros((nt, num_sources_gt)).to(device)

                K_gt = vad_gt_one.sum(axis=1)
                vad_gt_sum = torch.reshape(vad_gt_one.sum(axis=1) > 0, (nt, 1)).repeat((1, num_sources_est))
                vad_est_one = vad_est_one * vad_gt_sum
                K_est = vad_est_one.sum(axis=1)

                # 这一步不影响
                for t_idx in range(nt):
                    num_gt = int(K_gt[t_idx].item())
                    num_est = int(K_est[t_idx].item())
                    if num_gt > 0 and num_est > 0:
                        est = doa_est_one[t_idx, :, vad_est_one[t_idx, :] > 0]
                        gt = doa_gt_one[t_idx, :, vad_gt_one[t_idx, :] > 0]

                        # 计算所有可能得距离矩阵
                        dist_mat_az = torch.zeros((num_gt, num_est))
                        dist_mat_el = torch.zeros((num_gt, num_est))
                        dist_mat_azel = torch.zeros((num_gt, num_est))
                        for gt_idx in range(num_gt):
                            for est_idx in range(num_est):
                                dist_mat_az[gt_idx, est_idx] = self.angular_error(est[1, est_idx], gt[1, gt_idx], 'azi')
                                dist_mat_el[gt_idx, est_idx] = self.angular_error(est[0, est_idx], gt[0, gt_idx], 'ele')
                                dist_mat_azel[gt_idx, est_idx] = self.angular_error(est[:, est_idx], gt[:, gt_idx],
                                                                                    'aziele')

                        if 'ele' in ae_mode:
                            invalid_assigns = dist_mat_el > ae_TH

                            # 方位角的角度误差
                            dist_mat_el_bak = dist_mat_el.clone()
                            dist_mat_el_bak[invalid_assigns] = self.inf
                            assignment = list(linear_sum_assignment(dist_mat_el_bak))
                            assignment = self.judge_assignment(dist_mat_el_bak, assignment)
                            for src_idx in range(num_gt):
                                if assignment[src_idx] != self.invlid_sidx:
                                    corr_flag[t_idx, src_idx, 0] = 1
                                    ele_error[t_idx, src_idx] = dist_mat_el[src_idx, assignment[src_idx]]

                        if 'azi' in ae_mode:
                            invalid_assigns = dist_mat_az > ae_TH  # Accorrding to azimuth error

                            dist_mat_az_bak = dist_mat_az.clone()
                            dist_mat_az_bak[invalid_assigns] = self.inf
                            assignment = list(linear_sum_assignment(dist_mat_az_bak))
                            assignment = self.judge_assignment(dist_mat_az_bak, assignment)
                            for src_idx in range(num_gt):
                                if assignment[src_idx] != self.invlid_sidx:
                                    corr_flag[t_idx, src_idx, 1] = 1
                                    azi_error[t_idx, src_idx] = dist_mat_az[src_idx, assignment[src_idx]]

                K_corr = corr_flag.sum(axis=1)
                if 'ele' in ae_mode:
                    acc[b_idx, 0] = K_corr[:, 0].sum(axis=0) / K_gt.sum(axis=0)
                    mdr[b_idx, 0] = (K_gt.sum(axis=0) - K_corr[:, 0].sum(axis=0)) / K_gt.sum(axis=0)
                    far[b_idx, 0] = (K_est.sum(axis=0) - K_corr[:, 0].sum(axis=0)) / K_gt.sum(axis=0)
                if 'azi' in ae_mode:
                    acc[b_idx, 1] = K_corr[:, 1].sum(axis=0) / K_gt.sum(axis=0)
                    mdr[b_idx, 1] = (K_gt.sum(axis=0) - K_corr[:, 1].sum(axis=0)) / K_gt.sum(axis=0)
                    far[b_idx, 1] = (K_est.sum(axis=0) - K_corr[:, 1].sum(axis=0)) / K_gt.sum(axis=0)

                mae_temp = []
                rmse_temp = []
                if 'ele' in ae_mode:
                    mae_temp += [
                        ((ele_error * corr_flag[:, :, 0]).sum(axis=0)).sum() / (K_corr[:, 0].sum(axis=0) + self.eps)]
                    rmse_temp += [torch.sqrt(((ele_error * ele_error * corr_flag[:, :, 0]).sum(axis=0)).sum() / (
                            K_corr[:, 0].sum(axis=0) + self.eps))]
                if 'azi' in ae_mode:
                    mae_temp += [
                        ((azi_error * corr_flag[:, :, 1]).sum(axis=0)).sum() / (K_corr[:, 1].sum(axis=0) + self.eps)]
                    rmse_temp += [torch.sqrt(((azi_error * azi_error * corr_flag[:, :, 1]).sum(axis=0)).sum() / (
                            K_corr[:, 1].sum(axis=0) + self.eps))]
                if 'aziele' in ae_mode:
                    mae_temp += [((aziele_error * corr_flag).sum(axis=0)).sum() / (K_corr.sum(axis=0) + self.eps)]
                    rmse_temp += [torch.sqrt(((aziele_error * aziele_error * corr_flag).sum(axis=0)).sum() / (
                            K_corr.sum(axis=0) + self.eps))]

                mae[b_idx, :] = torch.tensor(mae_temp)
                rmse[b_idx, :] = torch.tensor(rmse_temp)

            metric = {}
            metric['ACC'] = torch.mean(acc, dim=0)
            metric['MDR'] = torch.mean(mdr, dim=0)
            metric['FAR'] = torch.mean(far, dim=0)
            metric['MAE'] = torch.mean(mae, dim=0)
            metric['RMSE'] = torch.mean(rmse, dim=0)

            if metric_unfold:
                metric, key_list = self.unfold_metric(metric)
                return metric, key_list
            else:
                return metric

    def judge_assignment(self, dist_mat, assignment):
        final_assignment = torch.tensor([self.invlid_sidx for i in range(dist_mat.shape[0])])
        for i in range(min(dist_mat.shape[0], dist_mat.shape[1])):
            if dist_mat[assignment[0][i], assignment[1][i]] != self.inf:
                final_assignment[assignment[0][i]] = assignment[1][i]
            else:
                final_assignment[i] = self.invlid_sidx
        return final_assignment

    def angular_error(self, est, gt, ae_mode):
        """ Function: return angular error in degrees
        """
        if ae_mode == 'azi':
            ae = torch.abs((est - gt + 180) % 360 - 180)
        elif ae_mode == 'ele':
            ae = torch.abs(est - gt)
        elif ae_mode == 'aziele':
            ele_gt = gt[0, ...].float() / 180 * np.pi
            azi_gt = gt[1, ...].float() / 180 * np.pi
            ele_est = est[0, ...].float() / 180 * np.pi
            azi_est = est[1, ...].float() / 180 * np.pi
            aux = torch.cos(ele_gt) * torch.cos(ele_est) + torch.sin(ele_gt) * torch.sin(ele_est) * torch.cos(
                azi_gt - azi_est)
            aux[aux.gt(0.99999)] = 0.99999
            aux[aux.lt(-0.99999)] = -0.99999
            ae = torch.abs(torch.acos(aux)) * 180 / np.pi
        else:
            raise Exception('Angle error mode unrecognized')

        return ae

    def unfold_metric(self, metric):
        metric_unfold = []
        for m in metric.keys():
            if metric[m].numel() != 1:
                for n in range(metric[m].numel()):
                    metric_unfold += [metric[m][n].item()]
            else:
                metric_unfold += [metric[m].item()]
        key_list = [i for i in metric.keys()]
        return metric_unfold, key_list


class visDOAreal(nn.Module):
    """ Function: Visualize localization results
    """

    def __init__(self, ):
        super(visDOAreal, self).__init__()

    def forward(self, doa_est, vad_est, vad_TH, time_stamp, doagt=None):
        plt.switch_backend('agg')
        doa_mode = ['Ele', 'Azi']
        range_mode = [[0, 80], [-200, 200]]

        if doagt is not None:  # 正确检查None的方式
            ele_gt = doagt[0]
            azi_gt = doagt[1]
        # 	# vad_gt = doagt[2]
        # 	# 有效性标记处理
        # 	valid_gt = (vad_gt >= vad_TH[0])[:,:, None, :]
        # 	doa_gt_ele = np.where(valid_gt, ele_gt, np.nan)  # 替换为NaN
        # 	doa_gt_azi = np.where(valid_gt, azi_gt, np.nan)  # 替换为NaN

        valid_pred = (vad_est > vad_TH[1])[:, :, None, :].repeat(doa_est.shape[2], axis=2)
        doa_pred_v = np.where(valid_pred, doa_est, np.nan)

        range_doa_pred_ele = doa_pred_v[0, :, 0][~np.isnan(doa_pred_v[0, :, 0])]
        range_doa_pred_azi = doa_pred_v[0, :, 1][~np.isnan(doa_pred_v[0, :, 1])]

        if range_doa_pred_ele != []:
            range_mode[0][0], range_mode[0][1] = int(min(range_doa_pred_ele)) - 5, int(max(range_doa_pred_ele)) + 5

        if range_doa_pred_azi != []:
            range_mode[1][0], range_mode[1][1] = int(min(range_doa_pred_azi)) - 5, int(max(range_doa_pred_azi)) + 5

        # 可视化
        fig, axs = plt.subplots(2, 1, figsize=(12, 8))

        for mode_idx in range(2):
            ax = axs[mode_idx]
            ax.grid(linestyle=":", color="#F0F0F0")

            # 绘制真实数据（所有声源）
            for src in range(1):
                # 有效段
                if doagt is not None:  # 正确检查None的方式
                    h_gt = ax.scatter(
                        time_stamp, ele_gt.repeat(time_stamp.shape[0], axis=0),
                        label='GT (Active)' if src == 0 else None,
                        color='#808080', marker='.', s=30, edgecolor='w', linewidth=0.5
                    )

                    ax.plot(
                        time_stamp, ele_gt.repeat(time_stamp.shape[0], axis=0),
                        color='#808080', linestyle='-', linewidth=3, alpha=0.5
                    )

                    h_gt = ax.scatter(
                        time_stamp, azi_gt.repeat(time_stamp.shape[0], axis=0),
                        label='GT (Active)' if src == 0 else None,
                        color='#808080', marker='.', s=30, edgecolor='w', linewidth=0.5
                    )

                    ax.plot(
                        time_stamp, azi_gt.repeat(time_stamp.shape[0], axis=0),
                        color='#808080', linestyle='-', linewidth=3, alpha=0.5
                    )

            # if doagt != None and mode_idx == 0:
            # 	# 有效段
            # 	h_gt = ax.plot(
            # 		time_stamp, doa_gt_v[0,:, mode_idx, 0],
            # 		label='GT (Active)' ,
            # 		color='#808080', marker='o', s=30, edgecolor='w', linewidth=0.5
            # 	)

            # 绘制预测数据
            for src in range(doa_est.shape[-1]):
                h_pred = ax.scatter(
                    time_stamp, doa_pred_v[0, :, mode_idx, src],
                    label='Predicted' if src == 0 else None,
                    color='#E74C3C', marker='.', s=40, alpha=0.8
                )

                ax.plot(
                    time_stamp, doa_pred_v[0, :, mode_idx, src],
                    color='#E74C3C', linestyle='-', linewidth=3, alpha=0.5
                )

            ax.set(xlabel='Time [s]', ylabel=doa_mode[mode_idx], ylim=range_mode[mode_idx])

        # 统一图例
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles[:3], labels[:3], loc='upper right',
                   bbox_to_anchor=(0.95, 0.9), ncol=3)

        return plt


class visDOA(nn.Module):
    """ Function: Visualize localization results
    """

    def __init__(self, ):
        super(visDOA, self).__init__()

    def forward(self, doa_gt, vad_gt, doa_est, vad_est, vad_TH, time_stamp, doa_invalid=200):
        """ Args:
                doa_gt, doa_est - (nt, 2, ns) in degrees
                vad_gt, vad_est - (nt, ns)
                vad_TH 			- VAD threshold, [gtVAD_TH, estVAD_TH]
            Returns: plt
        """
        # print("-----")
        # print(doa_gt.shape)
        # print(vad_gt.shape)
        # print(doa_est.shape)
        # print(vad_est.shape)
        # print("-----")

        # 实际DOA与预测DOA 实际VAD与预测VAD vad的阈值
        doa_gt = doa_gt.cpu().numpy().squeeze(0)
        vad_gt = vad_gt.cpu().numpy().squeeze(0)
        doa_est = doa_est.cpu().numpy().squeeze(0)
        vad_est = vad_est.cpu().numpy().squeeze(0)

        plt.clf()
        # 适合于生成图像文件而不需要显示图像界面
        plt.switch_backend('agg')
        doa_mode = ['Elevation [º]', 'Azimuth [º]']
        range_mode = [[0, 180], [-180, 180]]

        # 真实声源数量
        num_sources_gt = doa_gt.shape[-1]
        # 估计声源数量
        num_sources_pred = doa_est.shape[-1]
        ndoa_mode = len(doa_mode)

        plt.figure(figsize=(3, 5))
        for doa_mode_idx in range(ndoa_mode):
            # plt.figure(figsize=(3, 5))
            # 生成有效标志，表示VAD的有效性
            valid_flag_all = np.sum(vad_gt, axis=-1) > 0
            # valid_flag_all = valid_flag_all[:, :, np.newaxis,np.newaxis].repeat(doa_gt.shape[2], axis=2).repeat(doa_gt.shape[2], axis=3)
            valid_flag_all = valid_flag_all[:, np.newaxis, np.newaxis].repeat(doa_gt.shape[1], axis=1).repeat(
                doa_gt.shape[2], axis=2)

            # 处理真实VAD ok
            valid_flag_gt = vad_gt > vad_TH[0]
            # valid_flag_gt = valid_flag_gt[:, :, np.newaxis,:].repeat(doa_gt.shape[2], axis=2)
            valid_flag_gt = valid_flag_gt[:, np.newaxis, :].repeat(doa_gt.shape[1], axis=1)

            doa_gt_v = np.where(valid_flag_gt, doa_gt, doa_invalid)
            doa_gt_silence_v = np.where(valid_flag_gt == 0, doa_gt, doa_invalid)

            # 处理估计值VAD ok
            valid_flag_pred = vad_est > vad_TH[1]
            # valid_flag_pred = valid_flag_pred[:, :,np.newaxis,:].repeat(doa_est.shape[2], axis=2)
            valid_flag_pred = valid_flag_pred[:, np.newaxis, :].repeat(doa_est.shape[1], axis=1)

            # [1, 104, 2, 2] & [1, 104, 2, 2]
            doa_pred_v = np.where(valid_flag_pred & valid_flag_all, doa_est, doa_invalid)

            # 绘制每种DOA模式 [方位角，俯仰角]
            plt.subplot(ndoa_mode, 1, doa_mode_idx + 1)
            plt.grid(linestyle=":", color="silver")
            for source_idx in range(num_sources_gt):
                # plt.plot(time_stamp, doa_gt[:, doa_mode_idx, source_idx], label='GT',
                # 		color='lightgray', linewidth=3, linestyle=style[0])
                plt_gt_silence = plt.scatter(time_stamp, doa_gt_silence_v[:, doa_mode_idx, source_idx],
                                             label='GT_silence', c='whitesmoke', marker='.', linewidth=1, zorder=10)

                plt_gt = plt.scatter(time_stamp, doa_gt_v[:, doa_mode_idx, source_idx],
                                     label='GT', c='lightgray', marker='o', linewidth=1.5, zorder=11)

            for source_idx in range(num_sources_pred):
                plt_est = plt.scatter(time_stamp, doa_pred_v[:, doa_mode_idx, source_idx],
                                      label='EST', c='firebrick', marker='.', linewidth=0.5, zorder=12)

            plt.gca().set_prop_cycle(None)
            # plt.legend(handles = [plt_gt_silence, plt_gt, plt_est])
            plt.xlabel('Time [s]')
            ticks = np.linspace(0, 20, 5)
            plt.xticks(ticks)
            plt.xlim(0, 20)

            plt.ylabel(doa_mode[doa_mode_idx])
            ticks = np.linspace(range_mode[doa_mode_idx][0], range_mode[doa_mode_idx][1], 3)
            plt.yticks(ticks)
            plt.ylim(range_mode[doa_mode_idx][0], range_mode[doa_mode_idx][1])
            if doa_mode_idx == 0:
                plt.title("SRP-DNN")
            # plt.title("TFCRNN")
            # 自动调整画图的布局
            plt.tight_layout()
            plt.subplots_adjust(hspace=0.35)
        # plt.show()

        return plt


class visDOA2(nn.Module):
    """ Function: Visualize localization results
    """

    def __init__(self, ):
        super(visDOA2, self).__init__()

    def forward(self, doa_gt, vad_gt, doa_est, vad_est, signal, fs, vad_TH, time_stamp, doa_invalid=200):
        """ Args:
                doa_gt, doa_est - (nt, 2, ns) in degrees
                vad_gt, vad_est - (nt, ns)
                vad_TH 			- VAD threshold, [gtVAD_TH, estVAD_TH]
            Returns: plt
        """
        # plt.clf()
        # plt.switch_backend('agg')
        doa_mode = ['Elevation [º]', 'Azimuth [º]']
        # doa_mode = ['DOA [º]', 'Azimuth [º]']
        range_mode = [[0, 180], [-180, 180]]

        # 真实声源数
        num_sources_gt = doa_gt.shape[-1]
        # 预测声源数
        num_sources_pred = doa_est.shape[-1]
        # 预测模式（方位角、俯仰角）
        ndoa_mode = len(doa_mode)

        fig = plt.figure()

        # 定义一个 7×1的网络布局，用于分隔子图
        gs = fig.add_gridspec(7, 1)

        signal = signal[:, :, 0]
        t = np.arange(signal.shape[1]) / fs
        signal = signal.squeeze()
        t = t.squeeze()

        # 添加第一个子图（显示音频）
        ax = fig.add_subplot(gs[0, 0])
        # # (313025, 1)
        ax.plot(t, signal)  # 绘制音源信号
        plt.xlim(time_stamp[0], time_stamp[-1])  # 设置 x 轴范围
        # 隐藏 x 和 y 轴刻度及标签
        plt.tick_params(axis='both', which='both', bottom=False, labelbottom=False, left=False, labelleft=False)

        # print(doa_gt.shape) 	# (101, 2, 1)
        # print(vad_gt.shape)		# (101, 1)
        # print(doa_est.shape)	# (101, 2, 1)
        # print(vad_est.shape)	# (101, 2, 1)

        # print(doa_gt)

        # 添加第二个子图（显示DOA相关信息）
        ax = fig.add_subplot(gs[1:, 0])

        # 绘制方位角、俯仰角
        for doa_mode_idx in range(ndoa_mode):
            # 绘制声源数
            for source_idx in range(num_sources_gt):
                if doa_mode_idx == 0:
                    color = "#1f77b4"
                else:
                    color = "#ff7f0e"
                # 绘制 DOA 的真值，转换为角度（单位：度）
                ax.plot(time_stamp, doa_gt[:, doa_mode_idx, source_idx], color=color)
                # 绘制 DOA 的预测值
                ax.plot(time_stamp, doa_est[:, doa_mode_idx, source_idx], '--', color=color)

        # 添加图例
        plt.legend(['Elevation', 'Azimuth'], loc='best')
        # 添加 x 轴和 y 轴标签
        plt.xlabel('time [s]')
        plt.ylabel('DOA [º]')

        # 使用 VAD（语音活动检测）信息标记静音段 (101, 1)
        # 判断 vad_gt 是否大于给定的阈值 vad_TH[0]，返回布尔数组
        # valid_flag_gt = vad_gt > vad_TH[0]
        #
        # # 将 valid_flag_gt 的形状从 (batch_size, n_frames) 扩展为 (batch_size, n_mics, n_frames)
        # # 通过在第二个维度上重复，表示每个麦克风对应的有效标志
        # valid_flag_gt = valid_flag_gt[:, np.newaxis, :].repeat(doa_gt.shape[1], axis=1)
        #
        # # 在 valid_flag_gt 为 True 的位置保留 doa_gt 的值，其余位置用 doa_invalid 替代
        # # 这意味着有效的 DOA 被保留，而无效的部分（如静音）被设置为 doa_invalid
        # doa_gt_v = np.where(valid_flag_gt, doa_gt, doa_invalid)
        #
        # # 在 valid_flag_gt 为 False（即静音）的地方保留 doa_gt 的值，其他地方用 doa_invalid 替代
        # # 这样生成的 doa_gt_silence_v 表示静音区域的 DOA，而有效区域为 doa_invalid
        # doa_gt_silence_v = np.where(valid_flag_gt == 0, doa_gt, doa_invalid)
        #
        # print(doa_gt_silence_v.shape) #
        silences = vad_gt < 2 / 3  # 判断静音段（平均值小于 2/3）
        # print("silences",silences.shape)
        silences_idx = silences.nonzero()[0]  # 获取静音段的索引
        start, end = [], []  # 分别存储静音段的起始和结束索引
        for i in silences_idx:
            # 如果当前静音段的前一个帧不是静音段，则记为起始点
            if not i - 1 in silences_idx:
                start.append(i)
            # 如果当前静音段的后一个帧不是静音段，则记为结束点
            if not i + 1 in silences_idx:
                end.append(i)
        # 绘制静音段的灰色背景
        for s, e in zip(start, end):
            plt.axvspan((s - 0.5) * time_stamp[1], (e + 0.5) * time_stamp[1], facecolor='0.5', alpha=0.5)

        # 设置 x 轴范围
        plt.xlim(time_stamp[0], time_stamp[-1])
        # 显示图像
        plt.show()

        #
        # valid_flag_all = np.sum(vad_gt, axis=-1) > 0
        # valid_flag_all = valid_flag_all[:, np.newaxis, np.newaxis].repeat(doa_gt.shape[1], axis=1).repeat(
        # 	doa_gt.shape[2], axis=2)
        #
        # #
        # valid_flag_gt = vad_gt > vad_TH[0]
        # valid_flag_gt = valid_flag_gt[:, np.newaxis, :].repeat(doa_gt.shape[1], axis=1)
        # doa_gt_v = np.where(valid_flag_gt, doa_gt, doa_invalid)
        # doa_gt_silence_v = np.where(valid_flag_gt == 0, doa_gt, doa_invalid)
        #
        # #
        # valid_flag_pred = vad_est > vad_TH[1]
        # valid_flag_pred = valid_flag_pred[:, np.newaxis, :].repeat(doa_est.shape[1], axis=1)
        # doa_pred_v = np.where(valid_flag_pred & valid_flag_all, doa_est, doa_invalid)

        # plt.subplot(ndoa_mode, 1, doa_mode_idx + 1)
        # plt.grid(linestyle=":", color="silver")
        # for source_idx in range(num_sources_gt):
        # 	# 绘制 沉默帧
        # 	plt_gt_silence = plt.scatter(time_stamp, doa_gt_silence_v[:, doa_mode_idx, source_idx],
        # 								 label='GT_silence', c='whitesmoke', marker='.', linewidth=1, zorder=10)
        #
        # 	# 绘制 真实DOA
        # 	plt_gt = plt.scatter(time_stamp, doa_gt_v[:, doa_mode_idx, source_idx],
        # 						 label='GT', c='lightgray', marker='o', linewidth=1.5, zorder=11)
        #
        # for source_idx in range(num_sources_pred):
        # 	# 绘制预测DOA
        # 	plt_est = plt.scatter(time_stamp, doa_pred_v[:, doa_mode_idx, source_idx],
        # 						  label='EST', c='firebrick', marker='.', linewidth=0.8, zorder=12)

        # plt.gca().set_prop_cycle(None)
        # plt.legend(handles=[plt_gt_silence, plt_gt, plt_est])
        # plt.xlabel('Time [s]')
        # plt.ylabel(doa_mode[doa_mode_idx])
        # plt.ylim(range_mode[doa_mode_idx][0], range_mode[doa_mode_idx][1])
        plt.show()

        return plt


class AddChToBatch(nn.Module):
    """ Function: Change dimension from  (nb, nch, ...) to (nb*(nch-1), ...)
    """

    def __init__(self, ch_mode):
        super(AddChToBatch, self).__init__()
        self.ch_mode = ch_mode

    def forward(self, data):
        nb = data.shape[0]
        nch = data.shape[1]

        if self.ch_mode == 'M':
            data_adjust = torch.zeros((nb * (nch - 1), 2) + data.shape[2:], dtype=torch.complex64).to(
                data.device)  # (nb*(nch-1),2,nf,nt)
            for b_idx in range(nb):
                st = b_idx * (nch - 1)
                ed = (b_idx + 1) * (nch - 1)
                data_adjust[st:ed, 0, ...] = data[b_idx, 0: 1, ...].expand((nch - 1,) + data.shape[2:])
                data_adjust[st:ed, 1, ...] = data[b_idx, 1: nch, ...]

        elif self.ch_mode == 'MM':
            data_adjust = torch.zeros((nb * int((nch - 1) * nch / 2), 2) + data.shape[2:], dtype=torch.complex64).to(
                data.device)  # (nb*(nch-1)*nch/2,2,nf,nt)
            # print("data_adjust", data_adjust.shape)
            for b_idx in range(nb):
                for ch_idx in range(nch - 1):
                    st = b_idx * int((nch - 1) * nch / 2) + int((2 * nch - 2 - ch_idx + 1) * ch_idx / 2)
                    ed = b_idx * int((nch - 1) * nch / 2) + int((2 * nch - 2 - ch_idx) * (ch_idx + 1) / 2)
                    data_adjust[st:ed, 0, ...] = data[b_idx, ch_idx:ch_idx + 1, ...].expand(
                        (nch - ch_idx - 1,) + data.shape[2:])
                    data_adjust[st:ed, 1, ...] = data[b_idx, ch_idx + 1:, ...]
        elif self.ch_mode == 'CM50_slim_19':
            core_pairs = [
                (0, 9), (1, 10), (2, 11), (3, 12),
                (4, 13), (5, 14), (6, 15), (7, 16),
                (8, 17), (9, 18), (10, 0), (11, 1),
                (12, 2), (13, 3), (14, 4), (15, 5),
                (16, 6), (17, 7), (18, 8), (0, 8),
                (1, 9), (2, 10), (3, 11), (4, 12),
                (5, 13), (6, 14), (7, 15), (8, 16),
                (9, 17), (10, 18), (11, 0), (12, 1),
                (13, 2), (14, 3), (15, 4), (16, 5),
                (17, 6), (18, 7)
            ]
            data_adjust = torch.zeros((38 * nb, 2) + data.shape[2:], dtype=torch.complex64).to(data.device)
            for b_idx in range(nb):
                for idx, (i, j) in enumerate(core_pairs):
                    idx = b_idx * 38 + idx
                    data_adjust[idx, 0, ...] = data[b_idx, i, ...].squeeze()
                    data_adjust[idx, 1, ...] = data[b_idx, j, ...].squeeze()
        elif self.ch_mode == 'S80':
            core_pairs = [
                (0, 1), (0, 2), (0, 3), (1, 2),
                (1, 3), (2, 3)
            ]
            data_adjust = torch.zeros((6 * nb, 2) + data.shape[2:], dtype=torch.complex64).to(data.device)
            for b_idx in range(nb):
                for idx, (i, j) in enumerate(core_pairs):
                    idx = b_idx * 6 + idx
                    data_adjust[idx, 0, ...] = data[b_idx, i, ...].squeeze()
                    data_adjust[idx, 1, ...] = data[b_idx, j, ...].squeeze()
        elif self.ch_mode == 'CM50_slim_20':
            core_pairs = [
                (0, 9), (1, 10), (2, 11), (3, 12),
                (4, 13), (5, 14), (6, 15), (7, 16),
                (8, 17), (9, 18), (10, 0), (11, 1),
                (12, 2), (13, 3), (14, 4), (15, 5),
                (16, 6), (17, 7), (18, 8), (0, 8),
                (1, 9), (2, 10), (3, 11), (4, 12),
                (5, 13), (6, 14), (7, 15), (8, 16),
                (9, 17), (10, 18), (11, 0), (12, 1),
                (13, 2), (14, 3), (15, 4), (16, 5),
                (17, 6), (18, 7), (0, 7), (1, 8), (2, 9),
                (3, 10), (4, 11), (5, 12), (6, 13), (7, 14),
                (8, 15), (9, 16), (10, 17), (11, 18), (12, 0),
                (13, 1), (14, 2), (15, 3), (16, 4), (17, 5), (18, 6)
            ]
            data_adjust = torch.zeros((57 * nb, 2) + data.shape[2:], dtype=torch.complex64).to(data.device)
            for b_idx in range(nb):
                for idx, (i, j) in enumerate(core_pairs):
                    idx = b_idx * 57 + idx
                    data_adjust[idx, 0, ...] = data[b_idx, i, ...].squeeze()
                    data_adjust[idx, 1, ...] = data[b_idx, j, ...].squeeze()

        return data_adjust.contiguous()


class RemoveChFromBatch(nn.Module):
    """ Function: Change dimension from (nb*nmic, nt, nf) to (nb, nmic, nt, nf)
    """

    def __init__(self, ch_mode):
        super(RemoveChFromBatch, self).__init__()
        self.ch_mode = ch_mode

    def forward(self, data, nb):
        nmic = int(data.shape[0] / nb)
        data_adjust = torch.zeros((nb, nmic) + data.shape[1:], dtype=torch.float32).to(data.device)
        for b_idx in range(nb):
            st = b_idx * nmic
            ed = (b_idx + 1) * nmic
            data_adjust[b_idx, ...] = data[st:ed, ...]
        return data_adjust.contiguous()


import torch


# 假设 dpipd_template 是复数张量，形状为 (ndist, nele, nazi, nf, nmic_pairs)
# 如果是 numpy 数组也类似，把 torch 换成 np 即可。

def compute_neighbor_diff(dpipd_template):
    """
    计算 dpipd_template 在 ndist、nele、nazi 三个维度相邻点之间的平均差异
    Args:
        dpipd_template (torch.Tensor): shape (ndist, nele, nazi, nf, nmic_pairs)，复数型
    Returns:
        dict: {'dist': 值, 'ele': 值, 'azi': 值}
    """
    # 计算复数的幅度或直接用实虚差异均可，这里用复数幅度差
    # 取相邻差值的绝对值再平方平均
    # 差分后会减少一个元素长度，因此 axis 上用切片
    # ndist 差异
    last_rms_dist = 0
    last_rms_ele = 0
    last_rms_azi = 0

    mic = 0
    for i in range(dpipd_template.shape[1]):
        for j in range(dpipd_template.shape[1]):
            # diff_dist = dpipd_template[:, :, i, :, mic] - dpipd_template[:, :, j, :, mic]  # (ndist, nele, nazi, nf, nmic_pairs) (17, 37, 73 , 512, 38)
            # rms_dist = np.abs(diff_dist).mean()

            # nele 差异
            # diff_ele = dpipd_template[i:, :, :, :, mic] - dpipd_template[i+1, :, :, :, mic]
            # rms_ele = np.abs(diff_ele).mean()

            # # nazi 差异
            diff_azi = dpipd_template[:, i, :, :, mic] - dpipd_template[:, j, :, :, mic]
            rms_azi = np.abs(diff_azi).mean()

            # print("rms_dist", np.abs(rms_dist - last_rms_dist))
            # print("rms_ele", np.abs(rms_ele - last_rms_ele))
            print("rms_azi", np.abs(rms_azi - last_rms_azi))

            # last_rms_dist = rms_dist
            # last_rms_ele = rms_ele
            last_rms_azi = rms_azi
            print(f"\n-----第{i}个------\n")




class DPIPD(nn.Module):
    """ Function: Get complex-valued Direct-path inter-channel phase difference
    """

    def __init__(self, ndoa_candidate, mic_location, nf=257, fre_max=24000, ch_mode='M', speed=343.0, field_type='near'):
        super(DPIPD, self).__init__()

        self.ndoa_candidate = ndoa_candidate
        self.mic_location = mic_location
        self.nf = nf
        self.fre_max = fre_max
        self.speed = speed
        self.ch_mode = ch_mode
        self.field_type = field_type
        nmic = mic_location.shape[-2]
        nele = ndoa_candidate[0]
        nazi = ndoa_candidate[1]
        ndist = 10
        ele_candidate = np.linspace(0, np.pi/2, nele)
        azi_candidate = np.linspace(-np.pi, np.pi, nazi)  # -pi ~ pi  360/73
        # dist_candidate = np.array([-100])	# 远场
        dist_candidate = np.linspace(0, 4, ndist)	# 近场

        if self.field_type == 'far':
            # =========== 远场 ===========
            ITD = np.empty((nele, nazi, nmic, nmic))  # Time differences, floats 远场模型（角度，麦克阵列位置）, 近场模型（距离，麦克风位置）
            IPD = np.empty((nele, nazi, nf, nmic, nmic))  # Phase differences
            fre_range = np.linspace(0.0, fre_max, nf)
            for m1 in range(nmic):
                for m2 in range(nmic):
                    r = np.stack([
                        np.outer(np.sin(ele_candidate), np.cos(azi_candidate)),
                        np.outer(np.sin(ele_candidate), np.sin(azi_candidate)),
                        np.tile(np.cos(ele_candidate), [nazi, 1]).T
                    ], axis=2)  # (nele, nazi, 3)
                    ITD[:, :, m1, m2] = np.dot(r, mic_location[m2, :] - mic_location[m1, :]) / speed
                    IPD[:, :, :, m1, m2] = -2 * np.pi * np.tile(fre_range[np.newaxis, np.newaxis, :], [nele, nazi, 1]) * \
                                           np.tile(ITD[:, :, np.newaxis, m1, m2], [1, 1, nf])
            dpipd_template_ori = np.exp(1j * IPD)
            self.dpipd_template = self.data_adjust(
                dpipd_template_ori)  # (nele, nazi, nf, nmic-1) / (nele, nazi, nf, nmic*(nmic-1)/2)
            self.doa_candidate = [ele_candidate, azi_candidate]

        elif self.field_type == 'near':
            print("near")
            # =========== 远场 ===========
            ndist = len(dist_candidate)
            ITD = np.empty((ndist, nele, nazi, nmic, nmic))
            IPD = np.empty((ndist, nele, nazi, nf, nmic, nmic))
            fre_range = np.linspace(0.0, self.fre_max, nf)

            # file_path = f'./dpipd_template_48k_dist{ndist}_ele{nele}_azi{nazi}6.npy'	# 粗扫描 [ndist, nele, nazi] = [1, 40, 120]
            # file_path = f'./dpipd_template_48k_dist{ndist}_ele{nele}_azi{nazi}7.npy'	# 粗扫描 [ndist, nele, nazi] = [10, 20, 60]
            file_path = f'./dpipd_template_48k_dist{ndist}_ele{nele}_azi{nazi}11.npy'	# 粗扫描 [ndist, nele, nazi] = [10, 20, 60]
            # file_path = f'./dpipd_template_48k_dist{ndist}_ele{nele}_azi{nazi}8.npy'	# 粗扫描 [ndist, nele, nazi] = [10, 20, 60]
            if not os.path.exists(file_path):
                print("理论IPD不存在")
                # 生成声源在笛卡尔坐标中的位置
                pos = []
                for r in dist_candidate:  # 16 对应0, 0.25, 0.5
                    px = r * np.outer(np.sin(ele_candidate), np.cos(azi_candidate))
                    py = r * np.outer(np.sin(ele_candidate), np.sin(azi_candidate))
                    pz = r * np.tile(np.cos(ele_candidate), [nazi, 1]).T
                    pos.append(np.stack([px, py, pz], axis=-1))  # (nele, nazi, 3)	# 不同方位角、俯仰角下的 笛卡尔坐标
                pos = np.stack(pos, axis=0)  # (ndist, nele, nazi, 3)	# 对于所有的距离得到的x、y、z坐标。
                # pos = np.transpose(pos, (1, 2, 0, 3))	# (nele, nazi, ndist, 3)	# 生成的坐标看上去挺对的，没有什么问题

                # 生成三维空间点
                points = pos.reshape(-1, 3)
                r = np.linalg.norm(points, axis=1)

                fig = plt.figure()
                ax = fig.add_subplot(111, projection='3d')

                ax.scatter(points[:, 0], points[:, 1], points[:, 2],c=r, cmap='Greens',s=1)

                ax.set_xlabel('X(m)')
                ax.set_ylabel('Y(m)')
                ax.set_zlabel('Z(m)')
                ax.set_title('3D 候选声源坐标')

                plt.show()

                for m1 in range(nmic):
                    for m2 in range(nmic):
                        d1 = np.linalg.norm(pos - mic_location[m1, :], axis=-1)  # (nele, nazi, ndist)
                        d2 = np.linalg.norm(pos - mic_location[m2, :], axis=-1)
                        ITD[..., m1, m2] = (d1 - d2) / speed
                        IPD[:, :, :, :, m1, m2] = -2 * np.pi * np.tile(fre_range[np.newaxis, np.newaxis, np.newaxis, :],
                                                                       [ndist, nele, nazi, 1]) * \
                                                  np.tile(ITD[:, :, :, np.newaxis, m1, m2], [1, 1, 1, nf])
                dpipd_template_ori = np.exp(1j * IPD)

                print("麦对调整")
                self.dpipd_template = self.data_adjust(dpipd_template_ori)  # (ndist, nele, nazi, nf, nmic_pairs) (17, 37, 73 , 512, 38)

                try:
                    print("开始存盘")
                    # ===== 保存缓存（计算完马上存盘） =====
                    np.save(file_path, self.dpipd_template)
                except IndexError as e:  # 未捕获到异常，程序直接报错
                    print("存盘失败")
                    print(e)

            else:
                print("理论IPD存在")
                self.dpipd_template = np.load(file_path, allow_pickle=True)
            self.doa_candidate = [ele_candidate, azi_candidate, dist_candidate]

        del ITD, IPD

    def forward(self, source_doa=None, source_pos=None, mic_pos=None):
        # source_doa: (nb, ntimestep, 2, nsource)
        mic_location = self.mic_location
        source_pos = source_pos.unsqueeze(2).squeeze(-1)
        mic_pos = mic_pos.squeeze(0)
        nf = self.nf
        fre_max = self.fre_max
        speed = self.speed

        source_doa = source_doa.transpose(0, 1, 3, 2)  # (nb, ntimestep, nsource, 2)
        nmic = mic_location.shape[-2]
        nb = source_doa.shape[0]
        nsource = source_doa.shape[-2]
        ntime = source_doa.shape[-3]
        ITD = np.empty((nb, ntime, nsource, nmic, nmic))  # Time differences, floats
        IPD = np.empty((nb, ntime, nsource, nf, nmic, nmic))  # Phase differences
        fre_range = np.linspace(0, fre_max, nf)

        # print("source_pos", source_pos.shape)	# [1, 24, 1, 3]
        # print("mic_pos", mic_pos.shape)	# [19, 3]
        # print("nmic", nmic)

        for m1 in range(nmic):
            for m2 in range(nmic):
                if self.field_type == 'near':
                    d1 = np.linalg.norm(source_pos - mic_pos[m1, :], axis=-1)  # 声源到达m1麦克风的距离
                    d2 = np.linalg.norm(source_pos - mic_pos[m2, :], axis=-1)  # 声源到达m2麦克风的距离
                    ITD[:, :, :, m1, m2] = (d1 - d2) / speed
                else:
                    r = np.stack([np.sin(source_doa[:, :, :, 0]) * np.cos(source_doa[:, :, :, 1]),
                                  np.sin(source_doa[:, :, :, 0]) * np.sin(source_doa[:, :, :, 1]),
                                  np.cos(source_doa[:, :, :, 0])], axis=3)
                    ITD[:, :, :, m1, m2] = np.dot(r, mic_location[m1, :] - mic_location[m2, :]) / speed  # t2- t1
                IPD[:, :, :, :, m1, m2] = -2 * np.pi * np.tile(fre_range[np.newaxis, np.newaxis, np.newaxis, :],
                                                               [nb, ntime, nsource, 1]) * np.tile(
                    ITD[:, :, :, np.newaxis, m1, m2], [1, 1, 1, nf])

        dpipd_ori = np.exp(1j * IPD)  # 将IPD转换为复数单位形式
        dpipd = self.data_adjust(dpipd_ori)  # (nb, ntime, nsource, nf, nmic-1) / (nb, ntime, nsource, nf, nmic*(nmic-1)/2)
        dpipd = dpipd.transpose(0, 1, 3, 4, 2)  # (nb, ntime, nf, nmic-1, nsource)



        return self.dpipd_template, dpipd, self.doa_candidate

    def data_adjust(self, data):
        # change dimension from (..., nmic) to (..., nmic-1)/(..., nmic*(nmic-1)/2)
        if self.ch_mode == 'M':
            data_adjust = data[..., 0, 1:]  # (..., nmic-1)
        elif self.ch_mode == 'MM':
            nmic = data.shape[-1]
            data_adjust = np.empty(data.shape[:-2] + (int(nmic * (nmic - 1) / 2),), dtype=np.complex64)
            for mic_idx in range(nmic - 1):
                st = int((2 * nmic - 2 - mic_idx + 1) * mic_idx / 2)
                ed = int((2 * nmic - 2 - mic_idx) * (mic_idx + 1) / 2)
                data_adjust[..., st:ed] = data[..., mic_idx, (mic_idx + 1):]  # (..., nmic*(nmic-1)/2)
        elif self.ch_mode == 'CM50_slim_19':
            core_pairs = [
                (0, 9), (1, 10), (2, 11), (3, 12),
                (4, 13), (5, 14), (6, 15), (7, 16),
                (8, 17), (9, 18), (10, 0), (11, 1),
                (12, 2), (13, 3), (14, 4), (15, 5),
                (16, 6), (17, 7), (18, 8), (0, 8),
                (1, 9), (2, 10), (3, 11), (4, 12),
                (5, 13), (6, 14), (7, 15), (8, 16),
                (9, 17), (10, 18), (11, 0), (12, 1),
                (13, 2), (14, 3), (15, 4), (16, 5),
                (17, 6), (18, 7)
            ]
            data_adjust = np.zeros(data.shape[:-2] + (38,), dtype=np.complex64)
            for idx, (i, j) in enumerate(core_pairs):
                data_adjust[..., idx] = data[..., i, j]
        elif self.ch_mode == 'S80':
            core_pairs = [
                (0, 1), (0, 2), (0, 3), (1, 2),
                (1, 3), (2, 3)
            ]
            data_adjust = np.zeros(data.shape[:-2] + (6,), dtype=np.complex64)
            for idx, (i, j) in enumerate(core_pairs):
                data_adjust[..., idx] = data[..., i, j]
        elif self.ch_mode == 'CM50_slim_20':
            core_pairs = [
                (0, 9), (1, 10), (2, 11), (3, 12),
                (4, 13), (5, 14), (6, 15), (7, 16),
                (8, 17), (9, 18), (10, 0), (11, 1),
                (12, 2), (13, 3), (14, 4), (15, 5),
                (16, 6), (17, 7), (18, 8), (0, 8),
                (1, 9), (2, 10), (3, 11), (4, 12),
                (5, 13), (6, 14), (7, 15), (8, 16),
                (9, 17), (10, 18), (11, 0), (12, 1),
                (13, 2), (14, 3), (15, 4), (16, 5),
                (17, 6), (18, 7), (0, 7), (1, 8), (2, 9),
                (3, 10), (4, 11), (5, 12), (6, 13), (7, 14),
                (8, 15), (9, 16), (10, 17), (11, 18), (12, 0),
                (13, 1), (14, 2), (15, 3), (16, 4), (17, 5), (18, 6)
            ]
            data_adjust = np.zeros(data.shape[:-2] + (57,), dtype=np.complex64)
            # print("data",data.shape)	# (40, 120, 257, 19, 19)
            # print("data_adjust",data_adjust.shape)	# (38, 2, 257, 19, 19)
            for idx, (i, j) in enumerate(core_pairs):
                data_adjust[..., idx] = data[..., i, j]
        else:
            raise Exception('Microphone channel mode unrecognised')

        return data_adjust

def dpipd_candidate_generate(ele1, ele2, azi1, azi2):
    nmic = np.shape(core_pairs)[0]
    nf = 257
    nfft = 512
    fre_max = 8000
    speed = 343
    fre_range_used = range(1, int(nfft / 2) + 1, 1)
    device = "cuda:2"

    # 候选方位角和俯仰角
    ndist = 12	# 分辨率0.4m
    nele = 80	# 1/16°大小的网格
    nazi = 14	# 1°大小的网格

    dist_candidate = np.linspace(0, -6, ndist)  # 候选距离
    ele_candidate = np.linspace(ele1, ele2, nele)
    azi_candidate = np.linspace(azi1, azi2, nazi)

    # 计算ITD
    ITD = np.empty((ndist, nele, nazi, nmic))
    IPD = np.empty((ndist, nele, nazi, nf, nmic))
    fre_range = np.linspace(0.0, fre_max, nf)
    pos = []

    for r in dist_candidate:  # 16 对应0, 0.25, 0.5
        px = r * np.outer(np.sin(ele_candidate), np.cos(azi_candidate))
        py = r * np.outer(np.sin(ele_candidate), np.sin(azi_candidate))
        pz = r * np.tile(np.cos(ele_candidate), [nazi, 1]).T
        pos.append(np.stack([px, py, pz], axis=-1))
    pos = np.stack(pos, axis=0).squeeze()  # (14, 3)

    # print("core_pairs", np.shape(core_pairs))
    # print("pos", pos.shape)
    # print("mic_location", mic_location.shape)
    # print("ITD", ITD.shape)
    # print("IPD", IPD.shape)

    # 不通过麦对调整，直接生成对应的麦对组合
    for idx , (m1, m2) in enumerate(core_pairs):
        d1 = np.linalg.norm(pos - mic_location[m1, :], axis=-1)  # (nele, nazi, ndist)
        d2 = np.linalg.norm(pos - mic_location[m2, :], axis=-1)	 #
        ITD[:, :, :, idx] = (d1 - d2) / speed
        IPD[:, :, :, :, idx] = -2 * np.pi * np.tile(fre_range[np.newaxis, np.newaxis, np.newaxis, :], [ndist, nele, nazi,  1]) * \
                            np.tile(ITD[:, :, :, np.newaxis, idx], [1, 1, 1, nf])

    # 对应 19 * 19个麦对
    dpipd_template_ori = np.exp(1j * IPD)	# [ndist, nele, nazi, nf, nmic]

    dpipd_template = dpipd_template_ori
    # 候选方向麦对调整
        # [ndist, nele, nazi, nf, nmic]
    # for idx, (i, j) in enumerate(core_pairs):
    # 	dpipd_template[..., idx] = dpipd_template_ori[..., i, j]

    dpipd_template = np.concatenate(
        (dpipd_template.real[:, :, :, fre_range_used, :], dpipd_template.imag[:, :, :, fre_range_used, :]),
        axis=3).astype(
        np.float32)  # (nele, nazi, 2nf, nmic-1)

    return dpipd_template, dist_candidate, ele_candidate, azi_candidate


class SourceDetectLocalize(nn.Module):
    """ Function: Iterative localization and voice-activity dectection
    """

    def __init__(self, max_num_sources, source_num_mode='unkNum', meth_mode='IDL', field_type="near"):
        super(SourceDetectLocalize, self).__init__()
        self.max_num_sources = max_num_sources
        self.source_num_mode = source_num_mode
        self.meth_mode = meth_mode
        self.field_type = field_type

    def forward(self, pred_ipd, dpipd_template, doa_candidate, doa):
        """ Args:
                pred_ipd: (nb, nt, 2nf, nmic_pair)  2nf-[cos, sin]
                 dpipd_template: (nele, nazi, 2nf, nmic_pair)
                doa_candidate: [ele_candiddate, azi_candidate]
        """
        device = pred_ipd.device
        pred_ipd = pred_ipd.detach()

        nb, nt, nf, nmic = pred_ipd.shape

        # pred_ipd = torch.cat([pred_ipd[:, :, 100: 200, :],  # cos 前1024
        # 						  pred_ipd[:, :, 257 + 100: 257 + 200, :]], dim=2)  # sin 前1024
        # dpipd_template = torch.cat([dpipd_template[:, :, :, 100: 200 :],
        # 								dpipd_template[:, :, :, 257 + 100: 257 + 200, :]], dim=3)

        # fre1 = 128
        if self.field_type == "far":
            nele, nazi,  nf, nmic = dpipd_template.shape
            dpipd_template = dpipd_template[np.newaxis, ...].repeat(nb, 1, 1, 1, 1).to(pred_ipd.device)
        else:
            ndist, nele, nazi, nf,  nmic = dpipd_template.shape
            dpipd_template = dpipd_template[np.newaxis, ...].repeat(nb, 1, 1, 1, 1, 1).to(pred_ipd.device)
        ele_candidate = doa_candidate[0]
        azi_candidate = doa_candidate[1]

        pred_DOAs = torch.zeros((nb, nt, 3, self.max_num_sources), dtype=torch.float32, requires_grad=False).to(device)
        pred_VADs = torch.zeros((nb, nt, self.max_num_sources), dtype=torch.float32, requires_grad=False).to(device)

        # print("pred_ipd",pred_ipd.shape)	# [1, 24, 512, 57]
        # print("dpipd_template",dpipd_template.shape)	# [1, 1, 40, 120, 512, 38]

        if self.meth_mode == 'IDL':  # iterative source detection and localization
            for source_idx in range(self.max_num_sources):

                # 粗扫描 网格大小： 41 * 121
                if self.field_type == "far":
                    map_coarse = torch.bmm(
                        pred_ipd.reshape(nb, nt, -1),  # 用 reshape 代替 view
                        dpipd_template.reshape(nb, nele, nazi, -1)  # 先拉平为5维
                        .permute(0, 3, 1, 2).contiguous()  # 调整维度顺序
                        .view(nb, nmic * nf, -1)  # 再拉平为3维
                    ) / (nmic * nf / 2)  # (nb, nt, nele * nazi)

                    map_coarse = map_coarse.view(nb, nt, nele, nazi)  # 三维空间谱

                    # print("map_coarse_size", map_coarse.shape)  # [1, 24, 10, 40, 120]
                    vis = vis_map_2D(map_coarse, 0)
                    result_dir = '/home/cm/vis_map_2D'
                    index = 1
                    while os.path.exists(result_dir + '/' + 'test' + '_' + str(index) + '.png'):
                        index = index + 1

                    savename = result_dir + '/' + 'test' + '_' + str(index)
                    print(savename)
                    vis.savefig(savename)

                    max_flat_idx = map_coarse.reshape((nb, nt, -1)).argmax(2)  # 最大索引
                    ele_max_idx, azi_max_idx = np.unravel_index(max_flat_idx.cpu().numpy(),
                                                                   map_coarse.shape[2:])  # (nb, nt)
                else:
                    map_coarse = torch.bmm(
                        pred_ipd.reshape(nb, nt, -1),  # 用 reshape 代替 view
                        dpipd_template.reshape(nb, ndist, nele, nazi, -1)  # 先拉平为5维
                        .permute(0, 4, 1, 2, 3).contiguous()  # 调整维度顺序
                        .view(nb, nmic * nf, -1)  # 再拉平为3维
                    ) / (nmic * nf / 2)  # (nb, nt, nele * nazi)

                    map_coarse = map_coarse.view(nb, nt, ndist, nele, nazi)  # 三维空间谱

                    # 粗扫描图
                    # # for i in range(map_coarse.shape[1]):
                    # 	# # 空间谱图绘制
                    # # print("map_coarse_size", map_coarse.shape)	# [1, 24, 10, 40, 120]
                    # # vis = vis_map_3D_surface_maxdist(map_coarse, 0)
                    # vis = vis_map_3D(map_coarse, 0)
                    # result_dir = '/home/cm/vis_map_3D'
                    # index = 1
                    # while os.path.exists(result_dir + '/' + 'test' + '_' + str(index) + '.png'):
                    # 	index = index + 1
                    # # print("文件是否存在",os.path.exists(result_dir + '/' + 'test' + '_' + str(index) + '.png'))
                    #
                    # savename = result_dir + '/' + 'test' + '_' + str(index)
                    # print(savename)
                    # vis.savefig(savename)

                    # 输出三维空间谱
                    max_flat_idx = map_coarse.reshape((nb, nt, -1)).argmax(2)  # 最大索引
                    _, ele_max_idx, azi_max_idx = np.unravel_index(max_flat_idx.cpu().numpy(), map_coarse.shape[2:])  # (nb, nt)

                print("-------------粗扫描-----------\n")
                print("俯仰角:", ele_candidate[ele_max_idx] * 180 / np.pi)
                print("方位角:", azi_candidate[azi_max_idx] * 180 / np.pi)

                # 获得粗扫描的方位角、俯仰角范围
                th_ele = 1
                th_azi = 1
                ele1 = ele_max_idx[0, 3] - th_ele if ele_max_idx[0, 3] - th_ele >= 0 else 0
                ele2 = ele_max_idx[0, 3] + th_ele if ele_max_idx[0, 3] + th_ele <= 39 else 39
                azi1 = azi_max_idx[0, 3] - th_azi if azi_max_idx[0, 3] - th_azi >= 0 else 0
                azi2 = azi_max_idx[0, 3] + th_azi if azi_max_idx[0, 3] + th_azi <= 119 else 119

                ele1 = ele_candidate[ele1]
                ele2 = ele_candidate[ele2]
                azi1 = (azi_candidate[azi1])
                azi2 = (azi_candidate[azi2])

                # 细扫描
                dpipd_template_slen, dist_candidate, ele_candidate, azi_candidate = dpipd_candidate_generate(ele1, ele2, azi1, azi2)	# 获得锥形的细扫描范围
                dpipd_template_slen = torch.from_numpy(dpipd_template_slen).to(pred_ipd.device)

                # pred_ipd = torch.cat([pred_ipd[:, :, fre1: fre2, :],  # cos 前1024
                # 			pred_ipd[:, :, 257 + fre1: 257 + fre2, :]], dim=2)  # sin 前1024
                #
                # dpipd_template_slen = torch.cat([dpipd_template_slen[:, :, :, fre1: fre2 :],
                # 					dpipd_template_slen[:, :, :, 257 + fre1: 257 + fre2, :]], dim=3)

                dpipd_template_slen = dpipd_template_slen[np.newaxis, ...].repeat(1, 1, 1, 1, 1, 1).to(pred_ipd.device)

                nb, ndist, nele, nazi,  nf, nmic = dpipd_template_slen.shape

                # print("dpipd_template_slen", dpipd_template_slen.shape)	# [1, 80, 5, 11, 512, 38]

                map_slen = torch.bmm(
                    pred_ipd.reshape(nb, nt, -1),  # 用 reshape 代替 view
                    dpipd_template_slen.reshape(nb, ndist, nele, nazi, -1)  # 先拉平为5维
                    .permute(0, 4, 1, 2, 3).contiguous()  # 调整维度顺序
                    .view(nb, nmic * nf, -1)  # 再拉平为3维
                ) / (nmic * nf / 2)  # (nb, nt, ndist * nele * nazi)

                map_slen = map_slen.view(nb, nt, ndist, nele, nazi)  # 三维空间谱


                # 细扫描图绘制
                # for i in range(map_coarse.shape[1]):
                # # 空间谱图绘制
                # print("map_slen", map_slen.shape)	# [1, 24, 12, 80, 14]
                # vis = vis_map_3D_surface_maxdist_1(map_slen,2, ele1, ele2, azi1, azi2)
                # # vis = vis_map_3D_surface_dist_slice(map_slen,2, ele1, ele2, azi1, azi2)
                # result_dir = '/home/cm/vis_map_3D'
                # index = 1
                # while os.path.exists(result_dir + '/' + 'test' + '_' + str(index) + '.png'):
                #     index = index + 1
                # savename = result_dir + '/' + 'test' + '_' + str(index)
                # print(savename)

                # print("map_slen", map_slen)
                max_flat_idx = map_slen.reshape((nb, nt, -1)).argmax(2)  # 最大索引（一维索引） 每个帧一个索引


                dist_max_idx, ele_max_idx, azi_max_idx = np.unravel_index(max_flat_idx.cpu().numpy(),   # 把一维索引还原成三个轴上的索引
                                                               map_slen.shape[2:])  # (nb, nt)

                # print("dist_max_idx", dist_max_idx)
                # print("ele_max_idx", ele_max_idx)
                # print("azi_max_idx", azi_max_idx)
                pred_ss = map_coarse


                print("-------------细扫描-----------\n")
                print("俯仰角:", ele_candidate[ele_max_idx] * 180 / np.pi)
                print("方位角:", azi_candidate[azi_max_idx] * 180 / np.pi)

                pred_DOA = np.stack((-dist_candidate[dist_max_idx], ele_candidate[ele_max_idx], azi_candidate[azi_max_idx]),axis=-1)  # (nb, nt, 2)

                pred_DOA = torch.from_numpy(pred_DOA).to(device)
                pred_DOAs[:, :, :, source_idx] = pred_DOA

                max_dpipd_template = torch.zeros((nb, nt, nf, nmic), dtype=torch.float32, requires_grad=False).to(device)

                for b_idx in range(nb):
                    for t_idx in range(nt):
                        max_dpipd_template[b_idx, t_idx, :, :] = \
                            dpipd_template_slen[b_idx, dist_max_idx[b_idx, t_idx], ele_max_idx[b_idx, t_idx], azi_max_idx[b_idx, t_idx],
                             :,
                            :] * 1.0  # (nb, nt, 2nf, nmic-1)
                        ratio = torch.sum(
                            max_dpipd_template[b_idx, t_idx, :, :] * pred_ipd[b_idx, t_idx, :, :]) / \
                                torch.sum(
                                    max_dpipd_template[b_idx, t_idx, :, :] * max_dpipd_template[b_idx, t_idx, :, :])

                        max_dpipd_template[b_idx, t_idx, :, :] = ratio * max_dpipd_template[b_idx, t_idx, :, :]
                        if self.source_num_mode == 'kNum':
                            pred_VADs[b_idx, t_idx, source_idx] = 1
                        elif self.source_num_mode == 'unkNum':
                            pred_VADs[b_idx, t_idx, source_idx] = ratio * 1
                pred_ipd = pred_ipd - max_dpipd_template

        return pred_DOAs, pred_VADs, pred_ss


class GCC(nn.Module):
    """ Function: Compute the Generalized Cross Correlation of the inputs.
    In the constructor of the layer, you need to indicate the number of signals (N) and the window length (K).
    You can use tau_max to output only the central part of the GCCs and transform='PHAT' to use the PHAT transform.
    """

    def __init__(self, N, K, tau_max=None, transform=None):
        assert transform is None or transform == 'PHAT', 'Only the \'PHAT\' transform is implemented'
        assert tau_max is None or tau_max <= K // 2
        super(GCC, self).__init__()

        self.K = K
        self.N = N
        self.tau_max = tau_max if tau_max is not None else K // 2
        self.transform = transform

    def forward(self, x):
        x_fft_c = torch.fft.rfft(x)
        x_fft = torch.stack((x_fft_c.real, x_fft_c.imag), -1)

        if self.transform == 'PHAT':
            mod = torch.sqrt(complex_conjugate_multiplication(x_fft, x_fft))[..., 0]
            mod += 1e-12  # To avoid numerical issues
            x_fft /= mod.reshape(tuple(x_fft.shape[:-1]) + (1,))

        gcc = torch.empty(list(x_fft.shape[0:-3]) + [self.N, self.N, 2 * self.tau_max + 1], device=x.device)
        for n in range(self.N):
            gcc_fft_batch = complex_conjugate_multiplication(x_fft[..., n, :, :].unsqueeze(-3), x_fft)
            gcc_fft_batch_c = torch.complex(gcc_fft_batch[..., 0], gcc_fft_batch[..., 1])
            gcc_batch = torch.fft.irfft(gcc_fft_batch_c)

            gcc[..., n, :, 0:self.tau_max + 1] = gcc_batch[..., 0:self.tau_max + 1]
            gcc[..., n, :, -self.tau_max:] = gcc_batch[..., -self.tau_max:]

        return gcc
class SRP_map(nn.Module):
    """ Function: Compute the SRP-PHAT maps from the GCCs taken as input.
    In the constructor of the layer, you need to indicate the number of signals (N) and the window length (K), the
    desired resolution of the maps (resTheta and resPhi), the microphone positions relative to the center of the
    array (rn) and the sampling frequency (fs).
    With normalize=True (default) each map is normalized to ethe range [-1,1] approximately
    """

    def __init__(self, N, K, resTheta, resPhi, rn, fs, c=343.0, normalize=True, thetaMax=np.pi / 2):
        super(SRP_map, self).__init__()

        self.N = N
        self.K = K
        self.resTheta = resTheta
        self.resPhi = resPhi
        self.fs = float(fs)
        self.normalize = normalize

        self.cross_idx = np.stack([np.kron(np.arange(N, dtype='int16'), np.ones((N), dtype='int16')),
                                   np.kron(np.ones((N), dtype='int16'), np.arange(N, dtype='int16'))])

        self.theta = np.linspace(0, thetaMax, resTheta)
        self.phi = np.linspace(-np.pi, np.pi, resPhi + 1)
        self.phi = self.phi[0:-1]

        self.IMTDF = np.empty((resTheta, resPhi, self.N, self.N))  # Time differences, floats
        for k in range(self.N):
            for l in range(self.N):
                r = np.stack(
                    [np.outer(np.sin(self.theta), np.cos(self.phi)), np.outer(np.sin(self.theta), np.sin(self.phi)),
                     np.tile(np.cos(self.theta), [resPhi, 1]).transpose()], axis=2)
                self.IMTDF[:, :, k, l] = np.dot(r, rn[l, :] - rn[k, :]) / c

        tau = np.concatenate([range(0, K // 2 + 1), range(-K // 2 + 1, 0)]) / float(fs)  # Valid discrete values
        self.tau0 = np.zeros_like(self.IMTDF, dtype=np.int)
        for k in range(self.N):
            for l in range(self.N):
                for i in range(resTheta):
                    for j in range(resPhi):
                        self.tau0[i, j, k, l] = int(np.argmin(np.abs(self.IMTDF[i, j, k, l] - tau)))
        self.tau0[self.tau0 > K // 2] -= K
        self.tau0 = self.tau0.transpose([2, 3, 0, 1])

    def forward(self, x):
        tau0 = self.tau0
        tau0[tau0 < 0] += x.shape[-1]
        maps = torch.zeros(list(x.shape[0:-3]) + [self.resTheta, self.resPhi], device=x.device).float()
        for n in range(self.N):
            for m in range(self.N):
                maps += x[..., n, m, tau0[n, m, :, :]]

        if self.normalize:
            maps -= torch.mean(torch.mean(maps, -1, keepdim=True), -2, keepdim=True)
            maps += 1e-12  # To avoid numerical issues
            maps /= torch.max(torch.max(maps, -1, keepdim=True)[0], -2, keepdim=True)[0]

        return maps


def vis_map(map, gt_doa):
    # [1, 104, 37, 73]
    # gt_doa [1, 104, 2, 2]
    # print("map:",map.shape)
    # print("gt_doa",gt_doa.shape)
    map = map.cpu()[0, 10, :, :]
    gt_doa = gt_doa.cpu()[0, 10, :, :]

    source1 = gt_doa[:, 0] * 180 / 3.14
    source2 = gt_doa[:, 1] * 180 / 3.14

    # print(source1)
    # print(source2)
    # 假设你的 data 是形状为 (37, 73) 的二维数据
    # 这里我生成一个随机矩阵作为示例
    # 实际应用中，应该用你的观测数据替代
    data = map

    # 假设 elevation 是 37 个俯仰角值，azimuth 是 73 个方位角值
    elevation = np.linspace(0, 180, 37)  # 俯仰角 [0, 90] 度
    azimuth = np.linspace(-180, 180, 73)  # 方位角 [0, 360] 度

    # 绘制空间谱图（简单的颜色深浅）
    plt.figure(figsize=(12, 6))

    # 使用imshow，cmap='RdYlGn' 从红色到黄色再到绿色，或使用 'Spectral' 调色板
    plt.imshow(data, cmap='jet', aspect='auto', extent=[azimuth[0], azimuth[-1], elevation[0], elevation[-1]],
               vmin=0, vmax=1)

    # 标点
    plt.scatter(source1[1], 180 - source1[0], color='black', marker='x')
    plt.scatter(source2[1], 180 - source2[0], color='black', marker='x')

    # 添加颜色条，范围从 0 到 1
    plt.colorbar(label='Value', ticks=[0, 1])

    # 添加标签
    plt.xlabel('Azimuth (degrees)')
    plt.ylabel('Elevation (degrees)')
    plt.title('Space Spectrum')

    # 显示图像
    # plt.show()

    return plt


def vis_map_2D(map, index):
    # print("map:",map.shape)
    # print("gt_doa",gt_doa.shape)
    # print("map", map.shape)	#[1, 24, 10, 20, 40]
    print("map.shape", map.shape)
    map = map.cpu()[0, index, 0, :, :]
    # gt_doa = gt_doa.cpu()[0,10,:,:]


    data = map

    # 假设 elevation 是 37 个俯仰角值，azimuth 是 73 个方位角值
    elevation = np.linspace(0, 80, 45)  # 俯仰角 [0, 90] 度
    azimuth = np.linspace(-180, 0, 180)  # 方位角 [0, 360] 度

    # 绘制空间谱图（简单的颜色深浅）
    plt.figure(figsize=(12, 6))

    # 使用imshow，cmap='RdYlGn' 从红色到黄色再到绿色，或使用 'Spectral' 调色板
    plt.imshow(data, cmap='jet', aspect='auto', extent=[azimuth[0], azimuth[-1], elevation[0], elevation[-1]],
               vmin=0, vmax=1)

    # 标点
    # plt.scatter(gt_doa, 79, color='red', marker='x')
    # plt.scatter(source2[1], 180-source2[0], color='black', marker='x')

    # 添加颜色条，范围从 0 到 1
    plt.colorbar(label='Value', ticks=[0, 1])

    # 添加标签
    plt.xlabel('Azimuth (degrees)')
    plt.ylabel('Elevation (degrees)')
    plt.title('Space Spectrum')

    # 显示图像
    # plt.show()

    return plt


def vis_map_1D(map, index):
    # print("map:",map.shape)
    # print("gt_doa",gt_doa.shape)
    map = map.cpu()[0, index, :]
    # gt_doa = gt_doa.cpu()[0,10,:,:]

    data = map

    # 假设 elevation 是 37 个俯仰角值，azimuth 是 73 个方位角值
    azimuth = np.linspace(0, 4, 14)  # 方位角 [0, 360] 度

    # 绘制空间谱图（简单的颜色深浅）
    plt.figure(figsize=(12, 6))

    plt.plot(azimuth, data, label='map', color='black', linewidth=2)

    # 添加标签
    plt.xlabel('Azimuth (degrees)')
    plt.ylabel('Elevation (degrees)')
    plt.title('Space Spectrum')

    # plt.show()

    return plt


def vis_map_3D(map_coarse, t_idx,
               azi_range=(-180, 180),
               ele_range=(-90, 90),
               dist_range=(0.5, 5.0),
               thr_ratio=0.3):
    """
    3D 空间谱可视化（scatter 方式）

    Parameters
    ----------
    map_coarse : Tensor or ndarray
        shape = [1, nt, ndist, nele, nazi]
    t_idx : int
        时间帧索引
    azi_range : tuple
        方位角范围（degree）
    ele_range : tuple
        俯仰角范围（degree）
    dist_range : tuple
        距离范围（meter）
    thr_ratio : float
        显示阈值比例（去掉低能量点）
    """

    # -------- 取出当前时间帧 --------
    spec = map_coarse[0, t_idx]    # [ndist, nele, nazi]
    spec = spec.detach().cpu().numpy() if hasattr(spec, "detach") else spec

    ndist, nele, nazi = spec.shape

    # -------- 构造空间坐标 --------
    dist = np.linspace(dist_range[0], dist_range[1], ndist)
    ele  = np.linspace(ele_range[0],  ele_range[1],  nele)
    azi  = np.linspace(azi_range[0],  azi_range[1],  nazi)

    D, E, A = np.meshgrid(dist, ele, azi, indexing='ij')

    # -------- 展平 --------
    values = spec.reshape(-1)
    D = D.reshape(-1)
    E = E.reshape(-1)
    A = A.reshape(-1)

    # -------- 阈值筛选（非常重要，不然点太多） --------
    thr = thr_ratio * np.max(values)
    mask = values > thr

    D = D[mask]
    E = E[mask]
    A = A[mask]
    values = values[mask]

    # -------- 画 3D scatter --------
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')

    sc = ax.scatter(
        A, E, D,
        c=values,
        cmap='jet',
        s=5,
        alpha=0.8
    )

    ax.set_xlabel("Azimuth (deg)")
    ax.set_ylabel("Elevation (deg)")
    ax.set_zlabel("Distance (m)")
    ax.set_title(f"3D Spatial Spectrum (t = {t_idx})")

    fig.colorbar(sc, ax=ax, shrink=0.6, label="Spectrum Value")

    plt.tight_layout()
    plt.show()



import numpy as np
import matplotlib.pyplot as plt


def vis_map_3D_surface_maxdist(map_coarse, t_idx,
                            azi_range=(-180, 180),
                            ele_range=(0, 80),
                            dist_resolution=0.4):


    """
    3D 曲面：z 轴表示「最可能声源距离」
    map_coarse: [1, nt, ndist, nele, nazi]
    """

    # [ndist, nele, nazi]
    spec = map_coarse[0, t_idx]		# 取空间谱

    # 同时取 max 和 argmax（关键）
    values, indices = spec.max(dim=0)   # [nele, nazi]	# 获得空间谱与索引

    # dist index → real distance
    dist_map = indices.float() * dist_resolution	# 每个网格点对应一个距离

    # torch → numpy
    if hasattr(dist_map, "detach"):
        dist_map = dist_map.detach().cpu().numpy()

    nele, nazi = dist_map.shape

    # 坐标轴
    azi = np.linspace(azi_range[0], azi_range[1], nazi)
    ele = np.linspace(ele_range[0], ele_range[1], nele)
    A, E = np.meshgrid(azi, ele)

    # 画 3D 曲面
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')

    surf = ax.plot_surface(
        A, E, dist_map,
        cmap='viridis',
        # cmap='jet',
        linewidth=0,
        antialiased=True
    )

    ax.set_xlabel("Azimuth (deg)")
    ax.set_ylabel("Elevation (deg)")
    ax.set_zlabel("Estimated Distance (m)")
    ax.set_title(f"3D Spatial spectrum")
    # ax.set_title(f"3D 空间谱 (t={t_idx})")

    fig.colorbar(surf, ax=ax, shrink=0.6, label="")

    plt.tight_layout()
    plt.show()


def vis_map_3D_surface_maxdist_1(map_slen, t_idx, ele1, ele2, azi1, azi2,
                            azi_range=(-180, 180),
                            ele_range=(0, 80),
                            dist_resolution=0.5):


    """
    3D 曲面：z 轴表示「最可能声源距离」
    map_coarse: [1, nt, ndist, nele, nazi]
    """

    # print("ele1", ele1 * 180 / np.pi)
    # print("ele2", ele2 * 180 / np.pi)
    # print("azi1", azi1 * 180 / np.pi)
    # print("azi2", azi2 * 180 / np.pi)

    ele1 = ele1 * 180 / np.pi
    ele2 = ele2 * 180 / np.pi
    azi1 = azi1 * 180 / np.pi
    azi2 = azi2 * 180 / np.pi


    # print("map_coarse", map_coarse.shape)   # [1, 24, 12, 80, 14]

    # [ndist, nele, nazi]
    spec = map_slen[0, t_idx]		# 取空间谱

    print("spec", spec)

    # 同时取 max 和 argmax（关键）
    values, indices = spec.max(dim=0)   # [nele, nazi]	# 获得空间谱与索引

    # dist index → real distance
    # dist_map = indices.float() * dist_resolution	# 每个网格点对应一个距离
    dist_map = values

    # torch → numpy
    if hasattr(dist_map, "detach"):
        dist_map = dist_map.detach().cpu().numpy()

    nele, nazi = dist_map.shape

    # 坐标轴
    azi = np.linspace(azi1, azi2, nazi)
    ele = np.linspace(ele1, ele2, nele)
    A, E = np.meshgrid(azi, ele)

    # 画 3D 曲面
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')

    surf = ax.plot_surface(
        A, E, dist_map,
        cmap='viridis',
        # cmap='jet',
        linewidth=0,
        antialiased=True
    )

    ax.set_xlabel("Azimuth (deg)")
    ax.set_ylabel("Elevation (deg)")
    ax.set_zlabel("Estimated Distance (m)")
    ax.set_title(f"3D Spatial spectrum")
    # ax.set_title(f"3D 空间谱 (t={t_idx})")

    fig.colorbar(surf, ax=ax, shrink=0.6, label="")

    plt.tight_layout()
    plt.show()



def vis_map_3D_surface_dist_slice(
        map_slen,
        t_idx,
        dist_idx,
        ele1, ele2,
        azi1, azi2,
        dist_resolution=0.5):

    """
    固定一个距离切片的 3D 曲面
    z 轴 = 空间谱幅值
    map_slen: [1, nt, ndist, nele, nazi]
    """

    # rad → deg
    ele1 = ele1 * 180 / np.pi
    ele2 = ele2 * 180 / np.pi
    azi1 = azi1 * 180 / np.pi
    azi2 = azi2 * 180 / np.pi

    # 取空间谱
    spec = map_slen[0, t_idx]          # [ndist, nele, nazi]
    slice_spec = spec[dist_idx]        # [nele, nazi]

    # torch → numpy
    if hasattr(slice_spec, "detach"):
        slice_spec = slice_spec.detach().cpu().numpy()

    nele, nazi = slice_spec.shape

    # 坐标轴
    azi = np.linspace(azi1, azi2, nazi)
    ele = np.linspace(ele1, ele2, nele)
    A, E = np.meshgrid(azi, ele)

    # 画 3D 曲面
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')

    surf = ax.plot_surface(
        A, E, slice_spec,
        cmap='viridis',
        linewidth=0,
        antialiased=True
    )

    dist_value = dist_idx * dist_resolution

    ax.set_xlabel("Azimuth (deg)")
    ax.set_ylabel("Elevation (deg)")
    ax.set_zlabel("Spatial Spectrum Value")
    ax.set_title(f"Spatial Spectrum Slice @ dist = {dist_value:.2f} m")

    fig.colorbar(surf, ax=ax, shrink=0.6)

    plt.tight_layout()
    plt.show()
