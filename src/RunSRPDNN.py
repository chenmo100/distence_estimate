"""
	Function: Run training and test processes for source source localization on simulated dataset

	Reference: Bing Yang, Hong Liu, and Xiaofei Li, “SRP-DNN: Learning Direct-Path Phase Difference for Multiple Moving Sound Source Localization,”
	IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), 2022, pp. 721–725.
	Author:    Bing Yang
	Copyright Bing Yang
"""


import os
from OptSRPDNN import opt

opts = opt()
args = opts.parse()
dirs = opts.dir()
import time

# time.sleep(2 * 60 * 60)

os.environ["OMP_NUM_THREADS"] = str(8) # limit the threads to reduce cpu overloads, will speed up when there are lots of CPU cores on the running machine
os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

import torch.utils.data as Data
import torch
torch.backends.cuda.matmul.allow_tf32 = True  # The flag below controls whether to allow TF32 on matmul. This flag defaults to False in PyTorch 1.12 and later.
torch.backends.cudnn.allow_tf32 = True  # The flag below controls whether to allow TF32 on cuDNN. This flag defaults to True.

import numpy as np
import random
import Dataset3 as at_dataset
import LearnerSRPDNN as at_learner
import ModelSRPDNN as at_model
from utils import set_seed, set_random_seed, set_learning_rate
import time


def seed_worker(worker_id):
	worker_seed = torch.initial_seed() % 2**32
	np.random.seed(worker_seed)
	random.seed(worker_seed)

if __name__ == "__main__":

	use_cuda = not args.no_cuda and torch.cuda.is_available()
	device = torch.device("cuda" if use_cuda else "cpu")
	set_seed(args.seed)

	os.makedirs(dirs['log'], exist_ok=True)

	# %% Dataset
	speed = 343.0
	fs = 16000
	T = 4.79
	if args.source_state == 'static':
		traj_points = 1 # number of RIRs per trajectory
	elif args.source_state == 'Mobile':
		traj_points = 50 # number of RIRs per trajectory
	else:
		print('Source state model unrecognized~')

	g = torch.Generator()
	g.manual_seed(0)

	# Array
	array = '19ch'
	if array == '2ch':
		array_setup = at_dataset.dualch_array_setup
		array_locata_name = 'dicit'
	elif array == '19ch':
		array_setup = at_dataset.cm50_array_setup
	elif array == '4ch':
		array_setup = at_dataset.s80_array_setup

	# Segmenting, STFT parameters
	win_len = 512
	nfft = 512
	win_shift_ratio = 0.5
	fre_used_ratio = 1
	if args.source_state == 'static':
		seg_len = T*fs
		seg_shift = 1
	elif args.source_state == 'Mobile':
		seg_fra_ratio = 12
		seg_len = int(win_len * win_shift_ratio * (seg_fra_ratio + 1))
		seg_shift = int(win_len * win_shift_ratio * seg_fra_ratio)
	else:
		print('Source state model unrecognized~')



	dataset_train = Data.DataLoader(
		dataset=at_dataset.DoaDataset(('/home/cm/doa_data/imformal/cm50_omni_near_50h_16k/train',),fs),
		batch_size=1,
		shuffle=True,
		num_workers=16,
		pin_memory=False,
		worker_init_fn=seed_worker,
		generator=g,
	)

	dataset_val = Data.DataLoader(
		# dataset=at_dataset.DoaDataset(('/home/cm/doa_data/imformal/cm50_omni_near_50h_16k_snr30_t025/test',),fs),
		# dataset=at_dataset.DoaDataset(('/home/cm/doa_data/imformal/cm50_omni_near_50h_16k_snr30_t05/test',),fs),
		# dataset=at_dataset.DoaDataset(('/home/cm/doa_data/imformal/cm50_omni_near_50h_16k_snr30_t075/test',),fs),
		# dataset=at_dataset.DoaDataset(('/home/cm/doa_data/imformal/cm50_omni_near_50h_16k_snr30_t1/test',),fs),
		dataset=at_dataset.DoaDataset(('/home/cm/doa_data/imformal/cm50_omni_near_50h_16k_snr30_t125/test',),fs),
		batch_size=1,
		shuffle=True,
		num_workers=16,
		pin_memory=False,
		worker_init_fn=seed_worker,
		generator=g,
	)

	# %% Network declaration, learner declaration
	tar_useVAD = True
	ch_mode = 'CM50_slim_20'
	res_the = 40 # Maps resolution (elevation) 37  55
	res_phi = 120 # Maps resolution (azimuth)  73  110
	field_type = 'near'
	net = at_model.CRNN_TCM_cm(max_num_sources=int(args.localize_mode[2]))

	print('# Parameters:', sum(param.numel() for param in net.parameters())/1000000, 'M')

	learner = at_learner.SourceTrackingFromSTFTLearner(net, win_len=win_len, win_shift_ratio=win_shift_ratio, nfft=nfft, fre_used_ratio=fre_used_ratio,
				nele=res_the, nazi=res_phi, rn=array_setup.mic_pos, fs=fs, ch_mode = ch_mode, tar_useVAD = tar_useVAD, localize_mode = args.localize_mode, field_type = field_type)

	if use_cuda:
		if len(args.gpu_id)>1:
			learner.mul_gpu()
		learner.cuda()
	else:
		learner.cpu()

	if args.use_amp:
		learner.amp()
	if args.gen_on_the_fly:
		args.workers = 0

	kwargs = {'num_workers': args.workers, 'pin_memory': True}  if use_cuda else {}

	print("save_path:", dirs['log'])
	if (args.train):
		print('Training Stage!')

		if args.checkpoint_start:
			learner.resume_checkpoint(checkpoints_dir=dirs['log'], from_latest=True) # Train from latest checkpoints

		# %% Network training
		nepoch = args.epochs

		for epoch in range(learner.start_epoch, nepoch+1, 1):
			print('\nEpoch {}/{}:'.format(epoch, nepoch))

			# 带1的是大的，不带1的是小的
			# 12ch
			lr = args.lr
			print("lr：",lr)

			set_random_seed(epoch)
			loss_train = learner.train_epoch(dataset_train, lr=lr, epoch=epoch, return_metric=False)
			set_random_seed(args.seed)
			learner.save_checkpoint(epoch=epoch, checkpoints_dir=dirs['log'], is_best_epoch=True)
			print("loss：", loss_train)

		print('\nTraining finished\n')

	elif (args.test):

		print('Test Stage!')
		dataset_mode = args.eval_mode[0]
		method_mode = args.localize_mode[0]
		source_num_mode = args.localize_mode[1]

		# Metric
		metric_setting = {'ae_mode': ['azi'], 'ae_TH': 3, 'useVAD': True, 'vad_TH': [2 / 3, 0.3],
						  'metric_unfold': True}
		nmetric = 3 + len(metric_setting['ae_mode']) * 2

		for i in range(14, 15):
			learner.resume_checkpoint(checkpoints_dir=dirs['log'], from_latest=True, index=i)
			if dataset_mode == 'simulate':
				loss_val, metric_val = learner.test_epoch(dataset_val, return_metric=True)