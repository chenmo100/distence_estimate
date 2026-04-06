import numpy as np
from numpy.lib.utils import source
import matplotlib.pyplot as plt
import Module as at_module
import torch

# 麦克风坐标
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
	))

mic_pos = np.array((
    (3.807919979095459, 4.7947516441345215, 2.875380039215088),		# 3.55291993 4.79475171 2.87538004
    (3.7941033840179443, 4.87755012512207, 2.875380039215088),
    (3.754150867462158, 4.951375961303711, 2.875380039215088),
    (3.6923916339874268, 5.0082292556762695, 2.875380039215088),
    (3.615518808364868, 5.0419487953186035, 2.875380039215088),
    (3.531862258911133, 5.048880577087402, 2.875380039215088),
    (3.4504876136779785, 5.028274059295654, 2.875380039215088),
    (3.3802132606506348, 4.982361316680908, 2.875380039215088),
    (3.3286540508270264, 4.916118144989014, 2.875380039215088),
    (3.3013978004455566, 4.836723327636719, 2.875380039215088),
    (3.3013978004455566, 4.752779960632324, 2.875380039215088),
    (3.3286540508270264, 4.673385143280029, 2.875380039215088),
    (3.3802132606506348, 4.607141971588135, 2.875380039215088),
    (3.4504876136779785, 4.561229705810547, 2.875380039215088),
    (3.531862258911133, 4.540622711181641, 2.875380039215088),
    (3.615518808364868, 4.5475544929504395, 2.875380039215088),
    (3.6923916339874268, 4.581274509429932, 2.875380039215088),
    (3.754150867462158, 4.638127326965332, 2.875380039215088),
    (3.7941033840179443, 4.711953163146973, 2.875380039215088),
))


# 麦克风对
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

# print("11",mic_pos - mic_location)

# 初始参数设置
nmic = mic_location.shape[-2]
nf = 257
nb = 1
nsource = 1
nfft = 512
fre_max = 8000
speed = 343
fre_range_used = range(1, int(nfft/2)+1, 1)
device = "cuda:0"


# 获得候选距离
ndist = 10
nele = 80
nazi = 5
dist_candidate = np.linspace(0, -2, ndist)   # 候选距离
# ele_candidate = np.linspace(np.pi * 73 / 180, np.pi * 77 / 180, nele)
# azi_candidate = np.linspace(np.pi * 31 / 180, np.pi * 35 / 180, nazi)
# azi_candidate = np.linspace(- np.pi * 97 / 180, -np.pi * 93 / 180, nazi)

# 点在上方的情况
ele_candidate = np.linspace(np.pi * 33 / 180, np.pi * 37 / 180, nele)
azi_candidate = np.linspace(-np.pi * 97 / 180, -np.pi * 93 / 180, nazi)

# 点在下方的情况


# ele_candidate = np.linspace(np.pi * 40 / 180, np.pi * 80 / 180, nele)
# azi_candidate = np.linspace(0, np.pi, nazi)
# ndist = 2
# nele = 40
# nazi = 120
# dist_candidate = np.linspace(0, 2, ndist)
# ele_candidate = np.linspace(0, np.pi * 4 / 9, nele)
# azi_candidate = np.linspace(-np.pi, np.pi, nazi)

# ele_candidate = np.linspace(np.pi * 38 / 180, np.pi * 42 / 180, nele)
# azi_candidate = np.linspace(-np.pi * 2 / 180, np.pi * 2 / 180, nazi)

# print("ele_candidate", ele_candidate)
# print("azi_candidate", azi_candidate)

# 计算ITD
ITD = np.empty((ndist, nele, nazi, nmic, nmic))
IPD = np.empty((ndist, nele, nazi, nf, nmic, nmic))
fre_range = np.linspace(0.0, fre_max, nf)
pos = []


for r in dist_candidate:  # 16 对应0, 0.25, 0.5
	px = r * np.outer(np.sin(ele_candidate), np.cos(azi_candidate))
	py = r * np.outer(np.sin(ele_candidate), np.sin(azi_candidate))
	pz = r * np.tile(np.cos(ele_candidate), [nazi, 1]).T
	pos.append(np.stack([px, py, pz], axis=-1))
pos = np.stack(pos, axis=0).squeeze()  # (14, 3)


for m1 in range(nmic):
	for m2 in range(nmic):
		d1 = np.linalg.norm(pos - mic_location[m1, :], axis=-1)  # (nele, nazi, ndist)
		d2 = np.linalg.norm(pos - mic_location[m2, :], axis=-1)
		ITD[:, :, :, m1, m2] = (d1 - d2) / speed
		IPD[:, :, :, :, m1, m2] = -2 * np.pi * np.tile(fre_range[np.newaxis, np.newaxis, np.newaxis, :],
													   [ndist, nele, nazi, 1]) * \
								  np.tile(ITD[:, :, :, np.newaxis, m1, m2], [1, 1, 1, nf])


# 对应 19 * 19个麦对
dpipd_template_ori = np.exp(1j * IPD)
dpipd_template = np.zeros(dpipd_template_ori.shape[:-2] + (38,), dtype=np.complex64)
for idx, (i, j) in enumerate(core_pairs):
	dpipd_template[..., idx] = dpipd_template_ori[..., i, j]



# 测试坐标生成
# dist_candidate_1 = np.linspace(0, 4, ndist)
# ele_candidate = np.pi * 35 / 180
# azi_candidate = 85 / 180 * np.pi
# 
# # print("ele_candidate", ele_candidate)
# # print("azi_candidate", azi_candidate)
# 
# 
# pos_test = []
# for r in dist_candidate_1:  # 16 对应0, 0.25, 0.5
# 	px = r * np.outer(np.sin(ele_candidate), np.cos(azi_candidate))
# 	py = r * np.outer(np.sin(ele_candidate), np.sin(azi_candidate))
# 	pz = r * np.tile(np.cos(ele_candidate), [1, 1]).T
# 	pos_test.append(np.stack([px, py, pz], axis=-1))
# pos_test = np.stack(pos_test, axis=0).squeeze()

# 候选IPD预处理
dpipd_template = np.concatenate(
	(dpipd_template.real[:, :, :, fre_range_used, :], dpipd_template.imag[:, :, :, fre_range_used, :]), axis=3).astype(
	np.float32)  # (nele, nazi, 2nf, nmic-1)
dpipd_template = torch.from_numpy(dpipd_template).to(device)  # (ndist, 2nf, nmic)

dpipd_template = dpipd_template.unsqueeze(0).unsqueeze(1)  # [nb , nt,  ndist, 2nf, nmic]


MAE_avg = 0

for k in range(1):
	# source_pos = pos_test[k, :]
	source_pos = np.array([ 0.06577581, 0.72354024, -1.03289461])	# 3.55291993 4.79475171 2.87538004
	source_pos = source_pos + np.array([3.55291993, 4.79475171, 2.87538004])
	# source_pos = np.array([0.06577581,  0.72354024, 1.03289461])
	print("source_pos")	       #  [ 0.06577581  0.72354024 -1.03289461]
	nmic = mic_location.shape[-2]
	nf = 257

	# 预测相位差生成
	ITD_pred = np.empty((nmic, nmic))  # Time differences, floats
	IPD_pred = np.empty((nf, nmic, nmic))  # Phase differences

	for m1 in range(nmic):
		for m2 in range(nmic):
			d1 = np.linalg.norm(source_pos - mic_pos[m1, :], axis=-1)  # 声源到达m1麦克风的距离
			d2 = np.linalg.norm(source_pos - mic_pos[m2, :], axis=-1)  # 声源到达m2麦克风的距离
			ITD_pred[m1, m2] = (d1 - d2) / speed
			IPD_pred[:, m1, m2]  = -2 * np.pi * np.tile(fre_range,[1]) * \
											  np.tile(ITD_pred[np.newaxis, m1, m2], [nf])

	dpipd_ori = np.exp(1j * IPD_pred)
	pred_ipd = np.zeros(dpipd_ori.shape[:-2] + (38,), dtype=np.complex64)
	for idx, (i, j) in enumerate(core_pairs):
		pred_ipd[..., idx] = dpipd_ori[..., i, j]



	# 预测IPD预处理
	pred_ipd = np.concatenate((pred_ipd.real[fre_range_used, :], pred_ipd.imag[fre_range_used, :]), axis=0).astype(np.float32)  # [2nf, nmic]
	pred_ipd = torch.from_numpy(pred_ipd).to(device)

	# print("pred_ipd", pred_ipd.shape)	#
	# print("dpipd_template", dpipd_template.shape)	# [1, 1, 41, 3, 3, 512, 38]

	pred_ipd = pred_ipd.unsqueeze(0).unsqueeze(1) # [nb, nt, 2nf, nmic]
	nb, nt, nf, nmic = pred_ipd.shape


	# 锥形区域空间谱预测
	map = torch.bmm(
		pred_ipd.reshape(nb, nt, -1),  # 用 reshape 代替 view
		dpipd_template.reshape(nb, ndist, nele, nazi,  -1)  # 先拉平为5维
		.permute(0, 4, 1, 2, 3).contiguous()  # 调整维度顺序
		.view(nb, nmic * nf, -1)  # 再拉平为3维
	) / (nmic * nf / 2)  # (nb, nt, ndist * nele * nazi)

	map = map.view(nb, nt, ndist, nele, nazi)  # 三维空间谱
	max_flat_idx = map.reshape((nb, nt, -1)).argmax(2)  # 最大索引
	dist_max_idx1, ele_max_idx, azi_max_idx = np.unravel_index(max_flat_idx.cpu().numpy(),
															  map.shape[2:])


	MAE_avg = MAE_avg + np.abs(np.linalg.norm(source_pos, axis=-1) - dist_candidate[dist_max_idx1][0])



	print("dist", np.linalg.norm(source_pos- mic_pos[0,:], axis=-1))
	print("dist_pred = ", dist_candidate[dist_max_idx1])
	print("ele_pred = ", ele_candidate[ele_max_idx] * 180 / np.pi)
	print("azi_pred = ", azi_candidate[azi_max_idx] * 180 / np.pi)
	print("MAE", np.linalg.norm(source_pos - mic_pos[0,:], axis=-1) - dist_candidate[dist_max_idx1][0])

MAE_avg = MAE_avg / ndist
print("MAE_avg", MAE_avg)
