import numpy as np
import torch
from copy import deepcopy
from BaseLearner import Learner
import Module as at_module
from utils import forgetting_norm
import matplotlib.pyplot as plt


class SourceTrackingFromSTFTLearner(Learner):
    """ Learner for models which use STFTs of multiple channels as input
    """
    def __init__(self, model, win_len, win_shift_ratio, nfft, fre_used_ratio, nele, nazi, rn, fs, ch_mode, tar_useVAD, localize_mode, c=343.0, field_type='near'): #, arrayType='planar', cat_maxCoor=False, apply_vad=False):
        """
        fre_used_ratio - the ratio between used frequency and valid frequency
        """
        super().__init__(model)

        self.nele = nele
        self.nazi = nazi

        self.nfft = nfft
        if fre_used_ratio == 1:
            self.fre_range_used = range(1, int(self.nfft/2*fre_used_ratio)+1, 1)	# (1, 1025)
            # self.fre_range_used = range(1, 257, 1)	# (1, 1025)
            # self.fre_range_used = range(512, 768, 1)	# (1, 1025)
        elif fre_used_ratio == 0.5:
            self.fre_range_used = range(0, int(self.nfft/2*fre_used_ratio), 1)
        else:
            raise Exception('Prameter fre_used_ratio unexpected')

        self.conv_stft = at_module.ConvSTFT(win_len=win_len, win_inc=int(win_len * win_shift_ratio), fft_len=nfft, win_type='hann',
                                            feature_type='complex')
        fre_max = fs / 2
        self.ch_mode = ch_mode
        self.field_type = field_type
        self.gerdpipd = at_module.DPIPD(ndoa_candidate=[nele, nazi], mic_location=rn, nf=int(self.nfft/2) + 1, fre_max=fre_max,
                                        ch_mode=self.ch_mode, speed=c, field_type=field_type)
        self.tar_useVAD = tar_useVAD
        self.addbatch = at_module.AddChToBatch(ch_mode=self.ch_mode)
        self.removebatch = at_module.RemoveChFromBatch(ch_mode=self.ch_mode)
        self.sourcelocalize = at_module.SourceDetectLocalize(max_num_sources=int(localize_mode[2]), source_num_mode=localize_mode[1], meth_mode=localize_mode[0])
        self.getmetric = at_module.getMetric(source_mode='multiple')

    def data_preprocess(self, mic_sig_batch=None, gt_batch=None, vad_batch=None, eps=1e-6):

        data = []
        if mic_sig_batch is not None:
            mic_sig_batch = mic_sig_batch.to(self.device)

            stft = self.conv_stft(mic_sig_batch) # (nb,nf,nt,nch)
            stft = stft.permute(0, 3, 1, 2)  # (nb,nch,nf,nt)

            nor_flag = 'online'
            if nor_flag=='offline':
                ## offline normalization
                mag1 = torch.abs(stft[:, 0:1, :, :])
                mean_value = torch.mean(mag1.reshape(mag1.shape[0], -1), dim=1)
                mean_value = mean_value[:, np.newaxis, np.newaxis, np.newaxis].expand(mag1.shape)
                stft = stft/(mean_value+eps)
            elif nor_flag=='online':
                ## online normalization
                mag = torch.abs(stft)
                mean_value = forgetting_norm(mag, num_frame_set=256) # 256 is number of time frames used for training
                mean_value = mean_value.expand(mag.shape)
                stft = stft/(mean_value+eps)

            # print("stft", stft.shape)	# [1, 10, 257, 1141]
            # change batch (nb,nch,nf,nt)→(nb*(nch-1),2,nf,nt)/(nb*(nch-1)*nch/2,2,nf,nt)
            stft_rebatch = self.addbatch(stft)

            # prepare model input
            mag = torch.abs(stft_rebatch)
            mag = torch.log10(mag+eps)
            phase = torch.angle(stft_rebatch) # [-pi/2, pi/2]
            magphase_batch = torch.cat((mag, phase), dim=1) # (nb*(nch-1),4,nf,nt)

            # part_real = stft_rebatch.real
            # part_imag = stft_rebatch.imag
            # magphase_batch = torch.cat((part_real, part_imag), dim=1)
            data += [magphase_batch[:,:,self.fre_range_used,:]]

        if gt_batch is not None:
            DOAw_batch = gt_batch['doa']
            vad_batch = gt_batch['vad_sources']
            source_pos = gt_batch['source_pos']
            mic_pos = gt_batch['mic_pos']

            source_doa = DOAw_batch.cpu().numpy()
            _, ipd_batch, _ = self.gerdpipd(source_doa=source_doa, source_pos=source_pos, mic_pos=mic_pos)	# (1, 18, 257, 38, 1)
            ipd_batch = np.concatenate((ipd_batch.real[:,:, self.fre_range_used,:,:], ipd_batch.imag[:,:, self.fre_range_used,:,:]), axis=2).astype(np.float32) # (nb, ntime, 2nf, nmic-1, nsource)
            ipd_batch = torch.from_numpy(ipd_batch)

            vad_batch = vad_batch.mean(axis=2).float() # (nb,nseg,nsource) # s>2/3

            DOAw_batch = DOAw_batch.to(self.device) # (nb,nseg,2,nsource)
            ipd_batch = ipd_batch.to(self.device)
            vad_batch = vad_batch.to(self.device)

            if self.tar_useVAD:
                nb, nt, nf, nmic, num_source = ipd_batch.shape
                th = 0
                vad_batch_copy = deepcopy(vad_batch)
                vad_batch_copy[vad_batch_copy<=th] = th
                vad_batch_copy[vad_batch_copy>0] = 1
                vad_batch_expand = vad_batch_copy[:, :, np.newaxis, np.newaxis, :].expand(nb, nt, nf, nmic, num_source)
                ipd_batch = ipd_batch * vad_batch_expand
            ipd_batch = torch.sum(ipd_batch, dim=-1)  # (nb,nseg,2nf,nmic-1)

            gt_batch['doa'] = DOAw_batch
            gt_batch['ipd'] = ipd_batch
            gt_batch['vad_sources'] = vad_batch

            data += [gt_batch]

        return data

    def loss(self, pred_batch=None, gt_batch=None):
        """	Function: Traning loss
            Args:
                pred_batch: ipd
                gt_batch: dict{'ipd'}
            Returns:
                loss
        """
        pred_ipd = pred_batch
        gt_ipd = gt_batch['ipd']
        nb, _, nf, _ = gt_ipd.shape # (nb, nt, nf, nmic)
        pred_ipd_rebatch = self.removebatch(pred_ipd, nb).permute(0, 2, 3, 1)

        # 普通loss
        # loss = torch.nn.functional.mse_loss(pred_ipd_rebatch.contiguous(), gt_ipd.contiguous())

        # 高频loss
        b, t, _ = pred_ipd.shape
        pred = pred_ipd.view(b, t, 256, 2)
        gt = gt_ipd.view(b, t, 256, 2)

        # ---------- 1. 基础 Re/Im MSE ----------
        loss_reim = torch.mean((pred - gt) ** 2)

        # ---------- 2. 相位 loss ----------
        pred_phase = torch.atan2(pred[..., 1], pred[..., 0])
        gt_phase = torch.atan2(gt[..., 1], gt[..., 0])

        # 相位差（wrap 到 [-pi, pi]）
        phase_err = torch.angle(torch.exp(1j * (pred_phase - gt_phase)))

        # 可加轻微高频权重（安全）
        freq = torch.linspace(0, 1, 256).to(pred.device)
        freq_weight = (0.5 + 0.5 * freq).view(1, 1, 256)

        loss_phase = torch.mean(freq_weight * phase_err ** 2)

        # ---------- 3. 总 loss ----------
        loss = loss_reim + 0.05 * loss_phase

        return loss

    def predgt2DOA(self, pred_batch=None, gt_batch=None, time_pool_size=None):

        if pred_batch is not None:
            DOAw_batch = gt_batch['doa']
            source_pos = gt_batch['source_pos']
            mic_pos = gt_batch['mic_pos']
            source_doa = DOAw_batch.cpu().numpy()

            pred_ipd = pred_batch.detach()  # [38, 24, 512]


            dpipd_template, ipd_batch, doa_candidate = self.gerdpipd(source_doa= source_doa, source_pos= source_pos, mic_pos= mic_pos) # (nele, nazi, nf, nmic)
            ipd_batch = np.concatenate((ipd_batch.real[..., self.fre_range_used,:,:], ipd_batch.imag[..., self.fre_range_used,:,:]), axis=2).astype(np.float32) # (nb, ntime, 2nf, nmic-1, nsource)
            ipd_batch = torch.from_numpy(ipd_batch)
            ipd_batch = ipd_batch.to(self.device)
            ipd_batch = torch.sum(ipd_batch, dim=-1)


            # gt_ipd = ipd_batch.squeeze(0)  # [1, 24, 512, 38]
            # pred_ipd = gt_ipd.permute(2, 0, 1)
            if self.field_type == 'far':
                _, _, _, nmic = dpipd_template.shape # 远场
            else:
                _, _, _, _, nmic = dpipd_template.shape	# 近场


            nbnmic, nt, nf = pred_ipd.shape
            nb = int(nbnmic/nmic)

            # print("nbmic", nbnmic)
            # print("nmic", nmic)

            # 负数分解，频率范围裁剪，拼接实部虚部
            dpipd_template = np.concatenate((dpipd_template.real[...,self.fre_range_used, :], dpipd_template.imag[... ,self.fre_range_used,:]), axis=3).astype(np.float32) # (nele, nazi, 2nf, nmic-1)
            dpipd_template = torch.from_numpy(dpipd_template).to(self.device) # (ndist, nele, nazi, 2nf, nmic)

            # print("pred_ipd", pred_ipd.shape)

            # rebatch from (nb*nmic, nt, 2nf) to (nb, nt, 2nf, nmic)
            pred_ipd_rebatch = self.removebatch(pred_ipd, nb).permute(0, 2, 3, 1) # (nb, nt, 2nf, nmic)

            array_pos = gt_batch['array_pos'].unsqueeze(0).cpu().numpy().repeat(24, 1).squeeze(0)  # 麦克风阵列 [24, 3]
            source_pos = gt_batch['source_pos'].squeeze(-1).cpu().numpy().squeeze(0)		# 声源的位置 [24, 3]
            dist = np.linalg.norm(array_pos - source_pos, axis=1)

            pred_DOAs, pred_VADs, pred_ss = self.sourcelocalize(pred_ipd=pred_ipd_rebatch, dpipd_template=dpipd_template, doa_candidate=doa_candidate, doa=DOAw_batch)
            pred_batch = {}

            pred_batch['dist'] = pred_DOAs[0, :, 0, 0]
            pred_batch['dist_gt'] = dist
            pred_batch['doa'] = pred_DOAs[ :, :, 1:3, :]
            pred_batch['vad_sources'] = pred_VADs
            pred_batch['spatial_spectrum'] = pred_ss

        if gt_batch is not None:
            for key in gt_batch.keys():
                gt_batch[key] = gt_batch[key].detach()

        return pred_batch, gt_batch

    def evaluate(self, pred, gt, metric_setting={'ae_mode':['ele','azi'], 'ae_TH': 5, 'useVAD':False, 'vad_TH':[2/3, 0.3], 'metric_unfold': False} ):
        """ Function: Evaluate DOA estimation results
            Args:
                pred 	- dict{'doa', 'vad_sources'}
                gt 		- dict{'doa', 'vad_sources'}
                            doa (nb, nt, 2, nsources) in radians
                            vad (nb, nt, nsources) binary values
            Returns:
                metric	- dict or list
        """
        # 角度
        doa_gt = gt['doa'].detach().cpu().numpy() * 180 / np.pi
        doa_pred = pred['doa'].detach().cpu().numpy() * 180 / np.pi

        # 距离
        dist_gt = pred['dist_gt']
        dist_pred = pred['dist']
        dist_pred = dist_pred.detach().cpu().numpy()

        # vad
        vad_gt = gt['vad_sources'].detach().cpu().numpy()
        vad_gt_dist = np.where(vad_gt > 0.5, 1, 0).squeeze()	# 距离
        vad_gt_doa = np.where(vad_gt > 0.5, 1, 0)

        # print("实际俯仰角", doa_gt[:, :, 0, :])
        # print("实际方位角", doa_gt[:, :, 1, :])
        # print("预测方位角", doa_gt[:, :, 1, :])
        # print("预测俯仰角", doa_gt[:, :, 1, :])


        # print("实际角度", doa_gt.shape)	   # (1, 24, 2, 1)
        # print("预测角度", doa_pred.shape)	   # (1, 24, 2, 1)
        # print("实际距离", dist_gt.shape)	   # (24,)
        # print("预测距离", dist_pred.shape)   # (24,)

        # plot_3d_doa_distance(
        #     doa_gt,  # (1, T, 2, 1)
        #     doa_pred,  # (1, T, 2, 1)
        #     dist_gt,  # (T,)
        #     dist_pred,  # (T,)
        #     degree=True
        # )

        # DOA指标计算
        mae_ele = np.abs(doa_pred[:, :, 0, :] - doa_gt[:, :, 0, :])
        cor_ele = np.where(mae_ele * vad_gt_doa> 2, 1, 0)
        MAE_ele = np.sum(mae_ele * vad_gt_doa) / np.sum(vad_gt_doa)
        ACC_ele = 1 - np.sum(cor_ele) / np.sum(vad_gt_doa)

        # 方位角
        mae_azi = np.abs(doa_pred[:, :, 1, :] - doa_gt[:, :, 1, :])
        cor_azi = np.where(mae_azi * vad_gt_doa> 2, 1, 0)
        MAE_azi = np.sum(mae_azi * vad_gt_doa) / np.sum(vad_gt_doa)
        ACC_azi = 1 - np.sum(cor_azi) / np.sum(vad_gt_doa)


        # print("vad_gt.shape", vad_gt.shape)	  # (24,)
        # print("mae_doa.shape", mae_doa.shape)	  # (24,)
        # print("vad_gt_doa.shape", vad_gt_doa.shape)	  # (24,)
        # print("vad_gt_doa.shape", (mae_doa * vad_gt_doa).shape)	  # (24,)
        # print("np.sum(cor_doa)", np.sum(cor_doa))   # (1, 24, 2, 1)
        # print("np.sum(vad_gt_dist)", np.sum(vad_gt_dist))   # (1, 24, 2, 1)

        # 距离指标计算
        mae_dist = np.abs(dist_pred - dist_gt)
        cor_dist = np.where(mae_dist * vad_gt_dist > 1, 1, 0)
        MAE_dist = np.sum(mae_dist * vad_gt_dist) / np.sum(vad_gt_dist)
        ACC_dist = 1 - np.sum(cor_dist) / np.sum(vad_gt_dist)

        # print("vad_gt.shape", vad_gt.shape)	  # (24,)
        # print("mae_dist.shape", mae_dist.shape) # (1, 24, 2, 1)

        print("MAE_ele", MAE_ele)
        print("ACC_ele", ACC_ele)
        print("MAE_azi", MAE_azi)
        print("ACC_azi", ACC_azi)

        print("MAE_dist", MAE_dist)
        print("ACC_dist", ACC_dist)
        print("gt_dist", dist_gt[0])
        print("dist_pred", dist_pred * vad_gt_dist)

        # print("dist_pred", dist_pred.shape)
        # print("vad_gt_doa", vad_gt_doa.shape)
        # print("vad_gt_dist", vad_gt_dist.shape)
        # print("doa_gt", doa_gt)
        # print("doa_pred", doa_pred)
        # print("dist_gt", dist_gt * vad_gt)
        # print("dist_pred", dist_pred * vad_gt)

        # return ACC_dist, MAE_dist
        return ACC_ele, MAE_ele, ACC_azi, MAE_azi, ACC_dist, MAE_dist, dist_gt[0]


def plot_3d_doa_distance(doa_gt, doa_pred, dist_gt, dist_pred, degree=True):
    """
    Parameters
    ----------
    doa_gt   : np.ndarray, shape (1, T, 2, 1)
    doa_pred : np.ndarray, shape (1, T, 2, 1)
               DOA format: [azimuth, elevation]
    dist_gt  : np.ndarray, shape (T,)
    dist_pred: np.ndarray, shape (T,)
    degree   : bool, whether DOA is in degree
    """

    # ========= 1. 数据整理 =========
    doa_gt = doa_gt.squeeze(0).squeeze(-1)       # (T, 2)  实际角度
    doa_pred = doa_pred.squeeze(0).squeeze(-1)   # (T, 2)  预测角度

    az_gt, el_gt = doa_gt[:, 0], doa_gt[:, 1]	    # 实际方位角和实际俯仰角
    az_pr, el_pr = doa_pred[:, 0], doa_pred[:, 1]	# 预测方位角和预测俯仰角

    if degree:      # 将角度转为弧度
        az_gt = np.deg2rad(az_gt)
        el_gt = np.deg2rad(el_gt)
        az_pr = np.deg2rad(az_pr)
        el_pr = np.deg2rad(el_pr)

    # ========= 2. 球坐标 → 笛卡尔坐标 =========
    def sph2cart(r, az, el):
        x = r * np.cos(el) * np.cos(az)
        y = r * np.cos(el) * np.sin(az)
        z = r * np.sin(el)
        return x, y, z

    x_gt, y_gt, z_gt = sph2cart(dist_gt, az_gt, el_gt)  # 球坐标
    x_pr, y_pr, z_pr = sph2cart(dist_pred, az_pr, el_pr)# 球坐标


    print("\n--------实际----------\n")
    print("x_gt", x_gt)
    print("y_gt", y_gt)
    print("z_gt", z_gt)
    print("\n------------------\n")


    print("\n--------预测----------\n")
    print("x_pr", x_pr)
    print("y_pr", y_pr)
    print("z_pr", z_pr)
    print("\n------------------\n")


    # ========= 3. 绘图 =========
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    ax.scatter(x_gt, y_gt, z_gt, marker='o', label='Ground Truth')
    ax.scatter(x_pr, y_pr, z_pr, marker='^', label='Prediction')

    ax.set_xlim([-4, 4])
    ax.set_ylim([-5, 5])
    ax.set_zlim([-2.5, 2.5])  # 若只考虑阵列上方
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('3D Sound Source Localization')
    ax.legend()

    plt.tight_layout()
    plt.show()