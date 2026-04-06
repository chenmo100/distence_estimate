""" 
	Function:   Generate data
	Usage: 		Need to specify stage(etrain, train, test), gpu-id, sources, source_state, data-op, data-val
"""

import os
import argparse
import tqdm
import numpy as np
parser = argparse.ArgumentParser(description='Generating multi-channel audio signals')
parser.add_argument('--stage', type=str, default='test', metavar='Stage',
					help='stage that generated data used for (default: Pretrain)')  # ['pretrain', 'preval', 'train', 'val', 'test']
parser.add_argument('--gpu-id', type=str, default='1', metavar='GPU', help='GPU ID (default: 7)')
parser.add_argument('--sources', type=int, nargs='+', default=[1], metavar='Sources',
					help='number of sources (default: 1, 2)')
parser.add_argument('--source-state', type=str, default='static', metavar='SourceState',
					help='state of sources (default: Mobile、static)')
parser.add_argument('--data-op', type=str, default='save_sig', metavar='DataOp',
					help='operation for generated data (default: Save signal)')  # ['save_sig', 'save_RIR', 'read_sig', 'read_RIR']
args = parser.parse_args()

os.environ["CUDA_VISIBLE_DEVICES"] = str('1')

from OptSRPDNN import opt
from utils import set_seed
# from Dataset3 import Parameter
# import Dataset3 as at_dataset

from Dataset3 import Parameter
import Dataset3 as at_dataset
from multiprocessing import Pool, cpu_count
import  soundfile

opts = opt()
dirs = opts.dir()

def save_file(mic_signal, sig_path, acoustic_scene=None, acous_path=None):
	if sig_path is not None:
		soundfile.write(sig_path, mic_signal, 16000)

	if acous_path is not None:
		np.savez_compressed(acous_path, **acoustic_scene)

# %% Dataset
if args.stage == 'train':
	data_num = 36000
	stage = 'train'
	set_seed(100)
elif args.stage == 'val':
	data_num = 1000
	stage = 'val'
	set_seed(101)
elif args.stage == 'test':
	data_num = 100
	stage = 'test'
	set_seed(102)
else:
	raise Exception('Stage unrecognized!')

speed = 343.0
fs = 16000
T = 4.79
traj_points = 50

# Array
array_setup = at_dataset.cm50_array_setup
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
	noise_type=Parameter(['spatial_white', 'diffuse'], discrete=True),
	noise_path=dirs['noisig_' + args.stage],
	c=speed)

win_len = 512  # 512
nfft = 512
hop_len = 256
win_shift_ratio = 0.5
fre_used_ratio = 1

seg_fra_ratio = 12 # one estimate per segment (namely seg_fra_ratio frames)
seg_len = int(hop_len*(seg_fra_ratio+1))
seg_shift = int(hop_len*seg_fra_ratio)

segmenting = at_dataset.Segmenting_SRPDNN(K=seg_len, step=seg_shift, window=None)

# Room acoustics
dataset = at_dataset.RandomRIRSigDataset(
	sourceDataset=sourceDataset,
	num_source=Parameter(args.sources, discrete=True),
	source_state=args.source_state,
	room_sz=Parameter([4, 5, 3], [8, 10, 5]),
	T60=Parameter(1.25),
	abs_weights=Parameter([0.1] * 6, [1.0] * 6),
	array_setup=array_setup,
	array_pos=Parameter([0.15, 0.15, 0.85], [0.85, 0.85, 0.99]),
	noiseDataset=noiseDataset,
	SNR=Parameter(30),
	nb_points=traj_points,
	min_dis = Parameter(1,2),
	delay=[0.00, 0.2],   # 参考值
	peak=Parameter(1.5, 3),
	RIR_type='gpuRIR',
	spkr_pattern='omni',
	c=speed,
	transforms=[segmenting]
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
	mic_signals, acoustic_scene = dataset[idx]
	tmp_json = {}
	sig_path = save_dir + '/' + str(idx) + '.wav'
	tmp_json['doa'] = acoustic_scene.DOAw.astype(np.float32)
	tmp_json['source_pos'] = acoustic_scene.LOCw.astype(np.float32)	# [24, 3, 1]
	tmp_json['mic_pos'] = acoustic_scene.mic_pos.astype(np.float32)	# [19, 3]
	tmp_json['array_pos'] = acoustic_scene.array_pos.astype(np.float32)	# [3,]
	tmp_json['vad_sources'] = acoustic_scene.mic_vad_sources.astype(np.float32)
	acous_path = save_dir + '/' + str(idx) + '.npz'
	save_file(mic_signals, sig_path, tmp_json, acous_path)