# 相位差测试
import numpy as np
import os

mic_pos=np.array(( # Actural position is mic_scale*mic_pos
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




nele = 37
nazi = 73
ndist = 8
nf = 512
fre_max = 8000
nmic = 19

ele_candidate = np.linspace(0, np.pi * 4 / 9, nele)
azi_candidate = np.linspace(-np.pi, np.pi, nazi)  # -pi ~ pi  360/73
dist_candidate = np.linspace(0, 4, ndist)

ndist = len(dist_candidate)
ITD = np.empty((ndist, nele, nazi, 19, 19))
IPD = np.empty((ndist, nele, nazi, nf, 19, 19))
fre_range = np.linspace(0.0, fre_max, nf)

pos = []
for r in dist_candidate:	# 16 对应0, 0.25, 0.5
    px = r * np.outer(np.sin(ele_candidate), np.cos(azi_candidate))
    py = r * np.outer(np.sin(ele_candidate), np.sin(azi_candidate))
    pz = r * np.tile(np.cos(ele_candidate), [nazi, 1]).T
    pos.append(np.stack([px, py, pz], axis=-1))  # (nele, nazi, 3)	# 不同方位角、俯仰角下的 笛卡尔坐标
pos = np.stack(pos, axis=0)  # (ndist, nele, nazi, 3)	# 对于所有的距离得到的x、y、z坐标。

for m1 in range(nmic):
    for m2 in range(nmic):
        d1 = np.linalg.norm(pos - mic_location[m1, :], axis=-1)  # (ndist, nele, nazi)
        d2 = np.linalg.norm(pos - mic_location[m2, :], axis=-1)
        ITD[..., m1, m2] = (d1 - d2) / speed
        IPD[:, :, :, :, m1, m2] = -2 * np.pi * np.tile(fre_range[np.newaxis, np.newaxis, np.newaxis, :], [ndist, nele, nazi, 1]) * \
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

