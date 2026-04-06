import numpy as np
from numpy.lib.utils import source
import matplotlib.pyplot as plt
import Module as at_module
import torch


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


ndist = 3

dist_candidate_1 = np.linspace(0, -1.2628175685535366, ndist)
ele_candidate = np.pi * 35 / 180
azi_candidate = -95 / 180 * np.pi
# azi_candidate = 85 / 180 * np.pi


pos_test = []
for r in dist_candidate_1:  # 16 对应0, 0.25, 0.5
	px = r * np.outer(np.sin(ele_candidate), np.cos(azi_candidate))
	py = r * np.outer(np.sin(ele_candidate), np.sin(azi_candidate))
	pz = r * np.tile(np.cos(ele_candidate), [1, 1]).T
	pos_test.append(np.stack([px, py, pz], axis=-1))
pos_test = np.stack(pos_test, axis=0).squeeze()

# pos_test = np.array([ 0.06577581,  0.72354024, -1.03289461])
# pos_test = pos_test[np.newaxis, :]
# pos_test = np.array([3.6186957359313965, 5.51829195022583, 2.8753800378564453])
print("pos_test", pos_test.shape)
print("pos_test", pos_test)

# 绘制三维图
fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(111, projection='3d')

# 绘制麦克风位置
ax.scatter(mic_location[:, 0], mic_location[:, 1], mic_location[:, 2],
           c='b', marker='o', label="Microphones")

# 绘制声源位置
ax.scatter(pos_test[:, 0], pos_test[:, 1], pos_test[:, 2],
           c='r', marker='^', s=100, label="Source")

# 标注麦克风编号
for i, (x, y, z) in enumerate(mic_location):
    ax.text(x, y, z, str(i), fontsize=8, color="blue")

# 设置坐标轴标签
ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_zlabel("Z (m)")
ax.set_title("Microphone Array and Source Location")
ax.legend()

# === 保证xyz三轴比例一致 ===
x_lim = ax.get_xlim3d()
y_lim = ax.get_ylim3d()
z_lim = ax.get_zlim3d()

x_range = x_lim[1] - x_lim[0]
y_range = y_lim[1] - y_lim[0]
z_range = z_lim[1] - z_lim[0]

max_range = max(x_range, y_range, z_range) / 2.0

x_middle = np.mean(x_lim)
y_middle = np.mean(y_lim)
z_middle = np.mean(z_lim)

ax.set_xlim3d([x_middle - max_range, x_middle + max_range])
ax.set_ylim3d([y_middle - max_range, y_middle + max_range])
ax.set_zlim3d([z_middle - max_range, z_middle + max_range])

plt.show()