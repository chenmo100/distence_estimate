""" 
	Function:   Generate data
	Usage: 		Need to specify stage(etrain, train, test), gpu-id, sources, source_state, data-op, data-val
"""

import os
import argparse
import tqdm
import numpy as np
import sys
parser = argparse.ArgumentParser(description='Generating multi-channel audio signals')
parser.add_argument('--stage', type=str, default='train', metavar='Stage',
					help='stage that generated data used for (default: Pretrain)')  # ['pretrain', 'preval', 'train', 'val', 'test']
parser.add_argument('--gpu-id', type=str, default='0', metavar='GPU', help='GPU ID (default: 7)')
parser.add_argument('--sources', type=int, nargs='+', default=[1], metavar='Sources',
					help='number of sources (default: 1, 2)')
parser.add_argument('--source-state', type=str, default='Mobile', metavar='SourceState',
					help='state of sources (default: Mobile、static)')
parser.add_argument('--data-op', type=str, default='save_sig', metavar='DataOp',
					help='operation for generated data (default: Save signal)')  # ['save_sig', 'save_RIR', 'read_sig', 'read_RIR']
args = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

sys.path.append("..")
from OptSRPDNN import opt
from utils import set_seed
from Dataset4 import Parameter
import Dataset4 as at_dataset
import  soundfile
import random
opts = opt()
dirs = opts.dir()

def save_file(mic_signal, sig_path, acoustic_scene=None, acous_path=None):
	if sig_path is not None:
		soundfile.write(sig_path, mic_signal, 16000)

	if acous_path is not None:
		np.savez_compressed(acous_path, **acoustic_scene)

def save_RIR(RIRs, rir_path):
		RIRs = RIRs.squeeze(0).T
		soundfile.write(rir_path, RIRs, 16000)

def generate_abs_weights(glass_prob=0.3, carpet_prob=0.7, ceiling_abs_prob=0.6):
    """
    生成会议室场景下六面墙的吸声系数列表 [x0,x1,y0,y1,z0,z1]。
    glass_prob: 玻璃墙概率 (30%)
    carpet_prob: 地毯概率 (70%)
    ceiling_abs_prob: 吸音天花概率 (60%)
    """
    # 四面墙 (x0,x1,y0,y1)：决定玻璃墙数量
    if random.random() < glass_prob:
        # 触发时，约有 1/3 概率出现两面玻璃，其余为一面
        num_glass = 2 if random.random() < 0.33 else 1
    else:
        num_glass = 0
    glass_indices = random.sample(range(4), num_glass) if num_glass > 0 else []
    walls = []
    for i in range(4):
        if i in glass_indices:
            # 玻璃墙吸声系数 ~0.02–0.08
            walls.append(random.uniform(0.02, 0.08))
        else:
            # 普通墙吸声系数 ~0.02–0.10
            walls.append(random.uniform(0.02, 0.10))
    # 地面 (z0)
    if random.random() < carpet_prob:
        # 地毯地面吸声系数 ~0.20–0.50
        floor_abs = random.uniform(0.20, 0.50)
    else:
        # 硬地面吸声系数 ~0.02–0.10
        floor_abs = random.uniform(0.02, 0.10)
    # 天花 (z1)
    if random.random() < ceiling_abs_prob:
        # 吸音吊顶吸声系数 ~0.50–0.90
        ceiling_abs = random.uniform(0.50, 0.90)
    else:
        # 普通天花吸声系数 ~0.05–0.20
        ceiling_abs = random.uniform(0.05, 0.20)
    return walls + [floor_abs, ceiling_abs]


# %% Dataset
if args.stage == 'train':
	data_num = 36000 * 4
	stage = 'train'
	set_seed(100)
elif args.stage == 'val':
	data_num = 2000
	stage = 'val'
	set_seed(101)
elif args.stage == 'test':
	data_num = 2000
	stage = 'test'
	set_seed(102)
else:
	raise Exception('Stage unrecognized!')

speed = 343.0
fs = 16000
T = 4.79
traj_points = 50

# Array
array_setup = at_dataset.s80_array_setup
# Source signal
sourceDataset = at_dataset.LibriSpeechDataset(
	path=dirs['sousig_' + args.stage],
	T=T,
	fs=fs,
	num_source=max(args.sources),
	return_vad=True,
	clean_silence=True)

# Noise signal
noiseDataset = at_dataset.NoiseDataset(
	T=T,
	fs=fs,
	nmic=array_setup.mic_pos.shape[0],
	noise_type=Parameter(['spatial_white','diffuse', 'burst'], discrete=True),
	noise_path=dirs['noisig_' + args.stage],
	c=speed)

win_len = 512
nfft = 512
win_shift_ratio = 0.5
fre_used_ratio = 1

seg_fra_ratio = 12 # one estimate per segment (namely seg_fra_ratio frames)
seg_len = int(win_len*win_shift_ratio*(seg_fra_ratio+1))
seg_shift = int(win_len*win_shift_ratio*seg_fra_ratio)

segmenting = at_dataset.Segmenting_SRPDNN(K=seg_len, step=seg_shift, window=None)

# Room acoustics
dataset = at_dataset.RandomRIRSigDataset(
	sourceDataset=sourceDataset,
	num_source=Parameter(args.sources, discrete=True),
	source_state=args.source_state,
	room_sz=Parameter([3, 3, 3], [8, 10, 5]),
	T60=Parameter(0.2, 1.3),
	abs_weights=Parameter([0.1] * 6, [1.0] * 6),
	array_setup=array_setup,
	array_pos=Parameter([0.15, 0.15, 0.95], [0.85, 0.85, 0.99]),
	noiseDataset=noiseDataset,
	SNR=Parameter(-5, 15),
	nb_points=traj_points,
	min_dis = Parameter(1,2),
	delay=[0.00, 0.2],   # 参考值
	peak=Parameter(1.5, 3),
	spkr_pattern='card',
	c=speed,
	transforms=[segmenting],
)


# Data generation
save_dir = dirs['sensig_'+stage]
print('save dir: ' + save_dir)
exist_temp = os.path.exists(save_dir)
if exist_temp==False:
	os.makedirs(save_dir)
	print('make dir: ' + save_dir)
print(data_num)


for idx in tqdm.tqdm(range(data_num)):
	mic_signals, _, acoustic_scene = dataset[idx]
	tmp_json = {}
	sig_path = save_dir + '/' + str(idx) + '.wav'
	tmp_json['doa'] = acoustic_scene.DOAw.astype(np.float32)
	tmp_json['vad_sources'] = acoustic_scene.mic_vad_sources.astype(np.float32)
	tmp_json['dis'] = acoustic_scene.dis.astype(np.float32)
	acous_path = save_dir + '/' + str(idx) + '.npz'
	save_file(mic_signals, sig_path, tmp_json, acous_path)
	# save_RIR(RIRs, rir_path)