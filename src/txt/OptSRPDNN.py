""" 
    Function:   Define some optional arguments and configurations
"""

import argparse
import time
import os

class opt():
    def __init__(self):
        time_stamp = time.time()
        local_time = time.localtime(time_stamp)
        self.time = time.strftime('%m%d%H%M', local_time)
        
    def parse(self):
        """ Function: Define optional arguments
        """
        parser = argparse.ArgumentParser(description='Self-supervised learing for multi-channel audio processing')

        # for both training and test stages
        parser.add_argument('--gpu-id', type=str, default='3', metavar='GPU', help='GPU ID (default: 7)')
        parser.add_argument('--workers', type=int, default=0, metavar='Worker', help='number of workers (default: 0)')
        parser.add_argument('--no-cuda', action='store_true', default=False, help='disables CUDA training (default: False)')
        parser.add_argument('--use-amp', action='store_true', default=False, help='Use automatic mixed precision training (default: False)')
        parser.add_argument('--seed', type=int, default=1, metavar='Seed', help='random seed (default: 1)')
        parser.add_argument('--train', action='store_true', default=True, help='change to train stage (default: False)')
        parser.add_argument('--test', action='store_true',default=False, help='change to test stage (default: False)')
        parser.add_argument('--checkpoint-start', action='store_true', default=False, help='train model from saved checkpoints (default: False)')
        parser.add_argument('--time', type=str, default=self.time, metavar='Time', help='time flag')
    
        parser.add_argument('--sources', type=int, nargs='+', default=[1], metavar='Sources', help='Number of sources (default: 1, 2)')
        parser.add_argument('--source-state', type=str, default='Mobile', metavar='SourceState', help='State of sources (default: Mobile)')
        parser.add_argument('--localize-mode', type=str, nargs='+', default=['IDL','kNum', 1], metavar='LocalizeMode', help='Mode for localization (default: Iterative detection and localization method, Unknown source number, Maximum source number is 2)')
        parser.add_argument('--eval-mode', type=str, nargs='+', default=['simulate', 'all'], metavar='EvaluationMode', help='Mode for evaluation (default: LOCATA dataset, Predcition, Evaluation)')
        parser.add_argument('--gen-on-the-fly', action='store_true', default=False, help='Generate microphone signals on-the-fly (default: False)')

        # for training stage
        parser.add_argument('--bs', type=int, nargs='+', default=[2,2,2], metavar='TrainValTestBatch', help='batch size for training, validation and test (default: 1, 1, 1)')
        parser.add_argument('--epochs', type=int, default=20, metavar='Epoch', help='number of epochs to train (default: 18)')
        parser.add_argument('--lr', type=float, default=0.001, metavar='LR', help='learning rate (default:0.001)')
                   
        args = parser.parse_args()
        self.time = args.time

        if (args.train + args.test)!=1:
            raise Exception('Stage of train or test is unrecognized')

        return args
        
    def dir(self):
        """ Function: Get directories of code, data and experimental results
        """
        work_dir = r'/home/cm/'
        dirs = {}

        # dirs['code'] = work_dir + '/SRP-DNN/code'
        # dirs['gerdata'] = work_dir + '/SRP-DNN/data'
        dirs['data'] = '/data/rd-1-alg/huangxr-audio/train_code/DOA/FN-SSL/FN-SSL/data'
        # dirs['data'] = '/home/cm/dataset'
        dirs['exp'] = '/data/rd-1-alg/cm-audio/experiment_new/exp'

        # signal data
        dirs['sousig_train'] = dirs['data'] + '/LibriSpeech/train-clean-100/train-clean-100'
        dirs['sousig_val'] = dirs['data'] + '/LibriSpeech/dev-clean/dev-clean'
        dirs['sousig_test'] = dirs['data'] + '/LibriSpeech/test-clean/test-clean'
        dirs['sensig_locata'] = dirs['data'] + '/LibriSpeech/LOCATA'

        # cm50 19麦数据
        # 训练数据
        # dirs['sensig_train'] = '/data/rd-1-alg/huangxr-audio/dataset/doa_data/doa_cm50_50h_hxr/train'
        # dirs['sensig_val'] = '/data/rd-1-alg/huangxr-audio/dataset/doa_data/doa_cm50_50h_hxr/dev'
        # dirs['sensig_test'] = '/data/rd-1-alg/huangxr-audio/dataset/doa_data/doa_cm50_50h_hxr/test'
        # dirs['sensig_test'] = dirs['data'] + '/data/datasets/doa_data/doa_data_136h_cm/test'
        # dirs['sensig_test'] = '/data/rd-1-alg/huangxr-audio/train_code/DOA/venus_ai_train_dpipd/wav_cm50_10'
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_direction_50h_cm/train'  # 'omni'
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_directionall_50h_cm/train' # 'card' (数据错误)
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_direction_card_50h_cm/train' # 'card' 所有轨迹为同一朝向
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_direction_traj_card_50h_cm/train' # 'card' 不同轨迹点朝向不同
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_direction_subcard_50h_cm/train' # 'subcard' 所有轨迹为同一朝向
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_direction_hypcard_50h_cm/train' # 'hypcard' 所有轨迹为同一朝向
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_direction_card_burst_50h_cm/train' # 'card' 所有轨迹为同一朝向,  带突发噪声
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_direction_card_xT60_50h_cm/train' # 'card' 小混响， 所有轨迹为同一朝向 T60 = 0.2 - 0.6s
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_direction_burst_50h_cm/train' # 'omni' 带突发噪声
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_4direction_200h_cm/train' # 'card' 总共四个方向，带突发噪声。
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_4direction_xT60_200h_cm/train' # 'card' 总共四个方向，带突发噪声。小混响数据
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_direction_traj_card_burst_50h_cm/train' # 'card' 不同轨迹朝向不同, 不带突发噪声
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_direction_traj_card_burst_50h_cm/train' # 'card' 不同轨迹朝向不同, 不带突发噪声
        # dirs['sensig_val'] = '/data/datasets/doa_data/imformal/doa_data_direction_50h_cm/dev'


        # 新训练数据集
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_cm50_card_burst_50h/train'
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_cm50_omni_50h/train'
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_cm50_card_burst_fft320_50h/train'       # fft 320 win_len 320 hop 160


        # 新训练数据集
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_cm50_card_burst_nowhite_50h/train'  # 扩散+突发、指向
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_cm50_card_nowhite_50h/train'        # 扩散、指向
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_cm50_omni_burst_nowhite_50h/train'  # 扩散+突发、全向
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_cm50_omni_nowhite_50h/train'        # 扩散、全向


        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_cm50_card_burst_nowhite_FRAM_50h/train'        # 扩散+突发、指向(FRAM_RIR)
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_cm50_card_nowhite_FRAM_50h/train'        # 扩散、指向(FRAM_RIR)



        # static强RIR
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_static_50h_scm/train'
        # dirs['sensig_val'] = '/data/datasets/doa_data/imformal/doa_data_static_50h_cm/dev'
        # dirs['sensig_test'] = '/data/datasets/doa_data/imformal/doa_data_static_50h_cm/test'
        # mobile强RIR
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_mobile_50h_scm/train'
        # dirs['sensig_val'] = '/data/datasets/doa_data/imformal/doa_data_mobile_50h_cm/dev'
        # dirs['sensig_test'] = '/data/datasets/doa_data/imformal/doa_data_mobile_50h_cm/test'
        # test强RIR
        # dirs['sensig_test'] = '/data/datasets/doa_data/imformal/doa_data_static_1h_cm/T08'
        # dirs['sensig_test'] = '/data/datasets/doa_data/imformal/doa_data_test_50h_cm/test'
        # dirs['sensig_test'] = '/data/datasets/doa_data/imformal/test'


        # 20麦数据
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_omni_50h_cm/train'  # 'omni'
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_omni_burst_50h_cm/train'  # 'omni' 带突发噪声
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_card_burst_50h_cm/train'  # 'card' 所有轨迹为同一朝向 带突发噪声

        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_s80_omni_wall1_200h/train'
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_s80_card_wall1_200h/train'
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_s80_card_wall1_400h/train'
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_s80_card_burst_wall1_400h/train'
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_s80_card_burst_wall1_200h/train'
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_s80_card_all_wall1_200h/train'
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_s80_card_all_burst_wall1_200h/train'

        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_s80_card_newburst_200h/train'   # fft 480 hop 160
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_s80_card_noise1_200h/train'   # 白噪 + 突发(1-3个噪点)
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_s80_card_noise2_200h/train'   # 白噪 + 扩散 + 突发(1-3个噪点)
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_s80_card_noise3_200h/train'   # 扩散 + 突发(1-3个噪点)
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_s80_card_noise4_200h/train'     # 突发(1-3个噪点)


        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_s80_card_noise5_200h/train'   # 扩散 + 突发(一个噪点)
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_s80_card_homni_200h/train'   # 半全向麦克风 白噪 + 扩散 + 突发(一个噪点)
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_s80_card_homni_true_200h/train'   # 半全向麦克风 白噪 + 扩散 + 突发(一个噪点)
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_s80_card_homni_true_200h/train'   # 半全向麦克风 白噪 + 扩散 + 突发(一个噪点)


        # 正式数据
        # dirs['sensig_train'] = '/data/datasets/doa_data/formal/s80_data_200h_v1/train'   # 扩散+突发、指向
        # dirs['sensig_val'] = '/data/datasets/doa_data/formal/s80_data_200h_v1/val'   # 扩散+突发、指向

        # dirs['sensig_train'] = '/data/datasets/doa_data/formal/cm50_data_50h_v1/train'
        # dirs['sensig_val'] = '/data/datasets/doa_data/formal/cm50_data_50h_v1/val'

        # cm50 数据  非pro所用
        # dirs['sensig_train'] = '/data/datasets/doa_data/formal/cm50_data_card_burst_frames2_50h/train'  # fft_len=512 win_len=480 hop_len=160 frames=2
        # dirs['sensig_train'] = '/data/datasets/doa_data/formal/cm50_data_omni_frames2_50h/train'        # fft_len=512 win_len=480 hop_len=160 frames=2
        # dirs['sensig_val'] = '/data/datasets/doa_data/formal/cm50_data_omni_frames2_50h/val'              # fft_len=512 win_len=480 hop_len=160 frames=2

        # dirs['sensig_val'] = '/data/datasets/doa_data/formal/cm50_data_omni_frames2_50h/val'              # fft_len=512 win_len=480 hop_len=160 frames=2
        # dirs['sensig_val'] = '/data/datasets/doa_data/formal/cm50_data_omni_frames2_50h/val'              # fft_len=512 win_len=480 hop_len=160 frames=2

        # dirs['sensig_val'] = '/data/datasets/doa_data/formal/cm50_data_card_burst_frames2_50h/val'        # fft_len=512 win_len=480 hop_len=160 frames=2

        # dirs['sensig_test'] = '/data/datasets/doa_data/imformal/doa_data_s80_omni_wall1_50h/test'
        # dirs['sensig_test'] = '/data/datasets/doa_data/imformal/doa_data_s80_card_wall1_50h/test'

        # S80数据 声源位置重新生成
        # dirs['sensig_train'] = '/data/datasets/doa_data/formal/s80_data_card_200h_newlocation/train'   # 扩散+突发、指向
        # dirs['sensig_val'] = '/data/datasets/doa_data/formal/s80_data_card_200h_newlocation/val'       # 扩散+突发、指向

        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/s80_data_card_burst_200h_filter/train'       # 扩散+突发、指向


        # CM50数据 声源位置重新生成
        # dirs['sensig_train'] = '/data/datasets/doa_data/formal/cm50_data_omni_50h_newlocation/train'    #
        # dirs['sensig_train'] = '/data/datasets/doa_data/formal/cm50_data_card_burst_50h_newlocation/train'


        # CM50数据 一帧
        # dirs['sensig_train'] = '/data/datasets/doa_data/formal/cm50_data_omni_burst_50h_1frame/train'
        # dirs['sensig_train'] = '/data/datasets/doa_data/formal/cm50_data_direction_50h_1frame/train'
        # dirs['sensig_test'] = '/data/datasets/doa_data/formal/cm50_data_omni_burst_50h_1frame/test'


        # CM50数据 snr调整
        # dirs['sensig_train'] = '/data/datasets/doa_data/formal/cm50_data_omni_burst_50h_snr15/train'
        # dirs['sensig_train'] = '/data/datasets/doa_data/formal/cm50_data_omni_burst_50h_snr15/train'


        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/cm50_data_omni_50h_snr_newlocation/train'    # -10-10dB
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/cm50_data_card_burst_50h_snr_newlocation/train'    # -10-10dB


        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/cm50_data_omni_50h_snr/train'    # -10-10dB
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/cm50_data_omni_burst_50h_snr/train'    # -10-10dB


        # CM50数据 两帧
        dirs['sensig_train'] = '/data/datasets/doa_data/formal/cm50_data_omni_burst_50h_2frame/train'
        dirs['sensig_train'] = '/data/datasets/doa_data/formal/cm50_data_direction_50h_2frame/train'
        dirs['sensig_test'] = '/data/datasets/doa_data/formal/cm50_data_omni_burst_50h_2frame/test'


        # noise data
        dirs['noisig_train'] = '/data/rd-1-alg/huangxr-audio/dataset/train/train_noise/doa_noise/'
        dirs['noisig_val'] ='/data/rd-1-alg/huangxr-audio/dataset/train/train_noise/doa_noise/'
        dirs['noisig_test'] = '/data/rd-1-alg/huangxr-audio/dataset/train/train_noise/doa_noise/'

        # experimental data
        # dirs['log'] = dirs['exp'] + '/baseline'  # 卷积 + RNN
        # dirs['log'] = dirs['exp'] + '/DFCRNNSNR030Num2'   # 频率动态卷积 + RNN
        # dirs['log'] = dirs['exp'] + '/CRNNTCNSNR530Num2'  # 卷积 + TCN + RNN
        # dirs['log'] = dirs['exp'] + '/FACRNNConformer31SNR530Num2best' # 频域动态卷积 + TCN + RNN

        # dirs['log'] = dirs['exp'] + '/test'   # test  fcAttention 5s
        # dirs['log'] = dirs['exp'] + '/basline'   # 5到30dB，白噪声



        # dirs['log'] = dirs['exp'] + '/basline1'   # -5到15dB，白噪声
        # dirs['log'] = dirs['exp'] + '/basline2'   # -5到15dB，白噪声
        # dirs['log'] = dirs['exp'] + '/basline3'   # -5到15dB，白噪声，TFCRNN
        # dirs['log'] = dirs['exp'] + '/basline4'   # -5到15dB，白噪声，CRNN
        # dirs['log'] = dirs['exp'] + '/basline5'   # -5到15dB，稳态噪声，TFCRNN, cm50_hxr_50h, 12epoch, 12后则是微调数据
        # dirs['log'] = dirs['exp'] + '/basline6'   # -5到15dB，稳态噪声，TFCRNN, cm50_rir_static_cm_50h
        # dirs['log'] = dirs['exp'] + '/basline7'   # -5到15dB，稳态噪声，TFCRNN, cm50_rir_mobile_cm_50h
        # dirs['log'] = dirs['exp'] + '/basline8'   # -5到15dB，稳态噪声，TFCRNN, cm50_rir_mobile_direct_cm_50h(不全)
        # dirs['log'] = dirs['exp'] + '/basline9'   # -5到15dB，稳态噪声，TFCRNN, cm50_rir_mobile_direct_cm_50h（全）omni
        # dirs['log'] = dirs['exp'] + '/basline10'    # -5到15dB，稳态噪声，TFCRNN, cm50_rir_mobile_directall_cm_50h（不全）  card
        # dirs['log'] = dirs['exp'] + '/basline11'    # -5到15dB，稳态噪声，TFCRNN, cm50_rir_mobile_direct_card_cm_50h（不全）3:1  card 数据正确
        # dirs['log'] = dirs['exp'] + '/basline12'    # -5到15dB，稳态噪声，TFCRNN, cm50_rir_mobile_direct_card_cm_50h（不全）1:3  card 数据正确
        # dirs['log'] = dirs['exp'] + '/basline13'    # -5到15dB，稳态噪声，TFCRNN, cm50_rir_mobile_direct_card_cm_50h（不全） 1:1  card 数据正确
        # dirs['log'] = dirs['exp'] + '/basline14'    # -5到15dB，稳态噪声，TFCRNN, cm50_rir_mobile_direct_card_cm_50h（不全） 3:1  card 数据正确 俯仰角范围80°
        # dirs['log'] = dirs['exp'] + '/basline15'    # -5到15dB，稳态噪声，TFCRNN, cm50_rir_mobile_direct_card_cm_50h（全） card 数据正确 俯仰角范围80°
        # dirs['log'] = dirs['exp'] + '/basline16'    # -5到15dB，稳态噪声，TFCRNN, doa_data_direction_traj_card_50h_cm（不全） 3:1 card 数据正确 轨迹朝向不同 俯仰角范围80°
        # dirs['log'] = dirs['exp'] + '/basline17'    # -5到15dB，稳态噪声，TFCRNN, doa_data_direction_traj_card_50h_cm（全） card 数据正确 轨迹朝向不同 俯仰角范围80°
        # dirs['log'] = dirs['exp'] + '/basline18'    # -5到15dB，稳态噪声，TFCRNN, 动态生成数据 保留0、90、180、270指向，轨迹点朝向相同 俯仰角范围80°
        # dirs['log'] = dirs['exp'] + '/basline19'      # -5到15dB，稳态噪声，TFCRNN, 平稳噪声：突发噪声 52000:20000 轨迹点朝向不同数据 card 数据正确 俯仰角范围80°
        # dirs['log'] = dirs['exp'] + '/basline20'    # -5到15dB，稳态噪声，TFCRNN, doa_data_direction_subcard_50h_cm（全） card 数据正确 轨迹朝向不同 俯仰角范围80°
        # dirs['log'] = dirs['exp'] + '/basline21'    # -5到15dB，稳态噪声，TFCRNN, doa_data_direction_card_burst_50h_cm（全） card 数据正确 轨迹朝向相同 俯仰角范围80°
        # dirs['log'] = dirs['exp'] + '/basline22'    # batch=1 -5到15dB，稳态噪声，TFCRNN, doa_data_direction_traj_card_burst_50h_cm（全） card 数据正确 轨迹朝向不同 俯仰角范围80°
        # dirs['log'] = dirs['exp'] + '/basline23'    # batch=2 -5到15dB，稳态噪声，TFCRNN, doa_data_direction_traj_card_burst_50h_cm（全） card 数据正确 轨迹朝向不同 俯仰角范围80°
        # dirs['log'] = dirs['exp'] + '/basline24'    # batch=2 -5到15dB，稳态噪声，TFCRNN, 3:1 doa_data_direction_50h_cm与doa_data_direction_card_burst_50h_cm（全） card 数据正确 轨迹朝向相同 俯仰角范围80°

        # dirs['log'] = dirs['exp'] + '/basline25'    #   batch=2 -5到15dB，稳态噪声，TFCRNN_TCM, 3:1 doa_data_direction_50h_cm与doa_data_direction_burst_50h_cm（全） card 数据正确 轨迹朝向不同 俯仰角范围80°

        # dirs['log'] = dirs['exp'] + '/basline26'    #   batch=2 -5到15dB，稳态噪声，TFCRNN, 3:1 doa_data_direction_50h_cm与doa_data_direction_burst_50h_cm（全） omni 数据正确 俯仰角范围80°
        # dirs['log'] = dirs['exp'] + '/basline27'    #   batch=2 -5到15dB，稳态噪声， hxr CRNN_TCM, 3:1 doa_data_direction_50h_cm与doa_data_direction_card_burst_50h_cm（全） omni 数据正确 俯仰角范围80°

       # dirs['log'] = dirs['exp'] + '/basline28'    #   batch=2 -5到15dB，稳态噪声，TFCRNN_TCM, 3:1 doa_data_direction_50h_cm与doa_data_direction_card_burst_50h_cm（全） omni 数据正确 俯仰角范围80°

        # dirs['log'] = dirs['exp'] + '/basline29'    #   batch=2 -5到15dB，稳态噪声，hxr CRNN_TCM, doa_data_4direction_200h_cm（不全） card 数据正确 俯仰角范围80°
        # dirs['log'] = dirs['exp'] + '/basline30'    #   batch=2 -5到15dB，稳态噪声，TFCRNN_TCM, doa_data_direction_burst_50h_cm（全） card 数据正确 俯仰角范围80°
        # dirs['log'] = dirs['exp'] + '/basline31'    #   batch=2 -5到15dB，稳态噪声 40麦对，TFCRNN_TCM, 3:1 doa_data_direction_50h_cm与doa_data_direction_card_burst_50h_cm（全） card 数据正确 俯仰角范围80°
        # dirs['log'] = dirs['exp'] + '/basline32'      #   batch=2 -5到15dB，+预处理 稳态噪声，TFCRNN_TCM+conformer, doa_data_direction_50h_cm与doa_data_direction_card_burst_50h_cm card  俯仰角范围80°
        # dirs['log'] = dirs['exp'] + '/basline33'      #   batch=2 -5到15dB，+麦对 稳态噪声，TFCRNN_TCM, doa_data_direction_50h_cm与doa_data_direction_card_burst_50h_cm card  俯仰角范围80°
        # dirs['log'] = dirs['exp'] + '/basline34'      #   batch=2 -5到15dB，+稳态噪声，TFCRNN_TCM, doa_data_direction_50h_cm与doa_data_direction_card_burst_50h_cm card  俯仰角范围80°
        # dirs['log'] = dirs['exp'] + '/basline35'      #   batch=2 -5到15dB，+稳态噪声，TFCRNN_TCM, doa_data_4direction_xT60_200h_cm  俯仰角范围80°
        # dirs['log'] = dirs['exp'] + '/basline36'      #   card   batch=2 -5到15dB，+稳态噪声，TFCRNN_TCM, doa_data_4direction_xT60_200h_cm  俯仰角范围80°  不能用
        # dirs['log'] = dirs['exp'] + '/basline37'      #   omni    不能用
        # dirs['log'] = dirs['exp'] + '/basline38'      #   omni  57麦对（包括圆心） TFCRNN——TCM   STFT实虚部
        # dirs['log'] = dirs['exp'] + '/basline39'      #   card  57麦对（包括圆心） TFCRNN--TCM   STFT实虚部
        # dirs['log'] = dirs['exp'] + '/basline40'      #   card  38麦对 TFCRNN--TCM  doa_data_direction_card_xT60_50h_cm




        # S80

        # dirs['log'] = dirs['exp'] + '/basline41'      #    TFCRNN--TCM doa_data_s80_card_50h      已跑      s80都不太对劲
        # dirs['log'] = dirs['exp'] + '/basline42'      #    TFCRNN--TCM doa_data_s80_omni_burst_50h
        # dirs['log'] = dirs['exp'] + '/basline43'      #    TFCRNN--TCM doa_data_s80_omni_50h      已跑
        # dirs['log'] = dirs['exp'] + '/basline44'      #    TFCRNN--TCM doa_data_s80_card_burst_50h
        # dirs['log'] = dirs['exp'] + '/basline45'      #    TFCRNN--TCM doa_data_s80_omni_50h：doa_data_s80_card_50h = 3:1    已跑
        # dirs['log'] = dirs['exp'] + '/basline46'      #    TFCRNN--TCM c  已跑

        # dirs['log'] = dirs['exp'] + '/basline45'      #     omni  57麦对（包括圆心） TFCRNN——TCM   幅度谱相位谱
        # dirs['log'] = dirs['exp'] + '/basline46'      #   card  57麦对（包括圆心） TFCRNN--TCM   幅度谱相位谱


        # dirs['log'] = dirs['exp'] + '/basline47'      #     omni  57麦对（不包括圆心） TFCRNN——TCM   幅度谱相位谱
        # dirs['log'] = dirs['exp'] + '/basline48'      #     card  57麦对（不包括圆心） TFCRNN--TCM   幅度谱相位谱
        # dirs['log'] = dirs['exp'] + '/basline49'      #       57麦对（不包括圆心） TFCRNN--TCM   幅度谱相位谱   doa_data_direction_50h_cm

        # dirs['log'] = dirs['exp'] + '/basline50'      #     omni  57麦对（不包括圆心） TFCRNN——TCM   幅度谱相位谱  对应于47
        # dirs['log'] = dirs['exp'] + '/basline51'      #     card  57麦对（不包括圆心） TFCRNN--TCM   幅度谱相位谱  对应于48


        # dirs['log'] = dirs['exp'] + '/basline52'      #     TFCRNN--TCM doa_data_s80_omni_wall2_50h：doa_data_s80_card_burst_wall2_50h = 3:1
        # dirs['log'] = dirs['exp'] + '/basline53'      #     TFCRNN--TCM doa_data_s80_omni_wall2_50h：doa_data_s80_card_wall2_50h = 3:1
        # dirs['log'] = dirs['exp'] + '/basline54'      #     TFCRNN--TCM doa_data_s80_omni_wall2_50h
        # dirs['log'] = dirs['exp'] + '/basline55'      #     TFCRNN--TCM doa_data_s80_card_wall2_50h

        # dirs['log'] = dirs['exp'] + '/basline56'      #     TFCRNN--TCM doa_data_s80_omni_wall2_50h：doa_data_s80_card_burst_wall2_50h = 1:1

        # dirs['log'] = dirs['exp'] + '/basline57'        #     TFCRNN--TCM doa_data_s80_omni_wall1_50h：doa_data_s80_card_burst_wall1_50h = 3:1
        # dirs['log'] = dirs['exp'] + '/basline58'      #     TFCRNN--TCM doa_data_s80_omni_wall1_50h：doa_data_s80_card_wall1_50h = 3:1
        # dirs['log'] = dirs['exp'] + '/basline59'      #     TFCRNN--TCM doa_data_s80_omni_wall1_50h
        # dirs['log'] = dirs['exp'] + '/basline60'      #     TFCRNN--TCM doa_data_s80_card_wall1_50h

        # dirs['log'] = dirs['exp'] + '/basline61'      #     TFCRNN--TCM doa_data_s80_omni_wall1_50h lr 0.8988
        # dirs['log'] = dirs['exp'] + '/basline62'      #     TFCRNN--TCM doa_data_s80_card_wall1_50h lr 0.8988
        # dirs['log'] = dirs['exp'] + '/basline63'      #     TFCRNN--TCM doa_data_s80_card_wall1_50h lr 0.8988  网格 1 * 120

        # dirs['log'] = dirs['exp'] + '/basline64'      #     TFCRNN--TCM doa_data_s80_omni_wall1_50h  网格 麦对更换

        # dirs['log'] = dirs['exp'] + '/basline65'      #     CRNN--TCM doa_data_s80_omni_wall1_50h
        # dirs['log'] = dirs['exp'] + '/basline66'      #     CRNN--TCM doa_data_s80_card_wall1_50h
        # dirs['log'] = dirs['exp'] + '/basline67'      #     CRNN--TCM doa_data_s80_omni_wall1_50h：doa_data_s80_card_wall1_50h = 1:1


        # dirs['log'] = dirs['exp'] + '/basline68'      #     CRNN--TCM doa_data_s80_omni_wall1_200h     4 batch
        # dirs['log'] = dirs['exp'] + '/basline69'      #     CRNN--TCM doa_data_s80_card_wall1_200h     4 batch


        # dirs['log'] = dirs['exp'] + '/basline70'      #     CRNN--TCM doa_data_s80_omni_wall1_200h     16 batch
        # dirs['log'] = dirs['exp'] + '/basline71'      #     CRNN--TCM doa_data_s80_card_wall1_200h     16 batch


        # dirs['log'] = dirs['exp'] + '/basline72'      #     TFCRNN--TCM doa_data_s80_omni_wall1_200h     4 batch
        # dirs['log'] = dirs['exp'] + '/basline73'      #     TFCRNN--TCM doa_data_s80_card_wall1_200h     4 batch


        # dirs['log'] = dirs['exp'] + '/basline74'      #     TFCRNN--TCM doa_data_s80_card_burst_wall1_200h   4 batch
        # dirs['log'] = dirs['exp'] + '/basline75'      #     TFCRNN--TCM doa_data_s80_card_wall1_200h:doa_data_s80_card_burst_wall1_200h = 3:1   4 batch


        # dirs['log'] = dirs['exp'] + '/basline76'      #     TFCRNN--TCM doa_data_s80_card_burst_wall1_400h   8 batch
        # dirs['log'] = dirs['exp'] + '/basline77'      #     TFCRNN--TCM doa_data_s80_card_wall1_400h:doa_data_s80_card_burst_wall1_400h = 3:1   4 batch


        # dirs['log'] = dirs['exp'] + '/basline78'      #     TFCRNN--TCM doa_data_s80_card_newburst_wall1_200h 新的噪声数据库


        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_s80_card_noise1_200h/train'   # 白噪 + 突发
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_s80_card_noise2_200h/train'   # 白噪 + 扩散 + 突发
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_s80_card_noise3_200h/train'   # 扩散 + 突发
        # dirs['sensig_train'] = '/data/datasets/doa_data/imformal/doa_data_s80_card_noise4_200h/train'   # 突发


        # dirs['log'] = dirs['exp'] + '/basline79'      #     TFCRNN--TCM doa_data_s80_card_noise1_200h  白噪 + 突发
        # dirs['log'] = dirs['exp'] + '/basline80'      #     TFCRNN--TCM doa_data_s80_card_noise2_200h  白噪 + 扩散 + 突发
        # dirs['log'] = dirs['exp'] + '/basline81'      #     TFCRNN--TCM doa_data_s80_card_noise3_200h  扩散 + 突发
        # dirs['log'] = dirs['exp'] + '/basline82'      #     TFCRNN--TCM doa_data_s80_card_noise4_200h    突发
        # dirs['log'] = dirs['exp'] + '/basline83'      #     TFCRNN--TCM doa_data_s80_card_noise5_200h    突发

        # dirs['log'] = dirs['exp'] + '/basline84'        #     TFCRNN--TCM doa_data_s80_card_homni_200h

        # dirs['log'] = dirs['exp'] + '/basline85'        #     CRNN_S80_SLIM     doa_data_s80_card_burst_wall1_200h
        # dirs['log'] = dirs['exp'] + '/basline86'        #     CRNN_S80_v1       doa_data_s80_card_burst_wall1_200h
        # dirs['log'] = dirs['exp'] + '/basline87'        #     CRNN_S80_v2       doa_data_s80_card_burst_wall1_200h


        # dirs['log'] = dirs['exp'] + '/basline88'        #     CRNN_S80_v2       doa_data_s80_card_burst_wall1_200h
        # dirs['log'] = dirs['exp'] + '/basline89'        #     CRNN_TCM_cm  6麦对      doa_data_cm50_omni_nowhite_50h:doa_data_cm50_card_burst_nowhite_50h 3:1
        # dirs['log'] = dirs['exp'] + '/basline90'        #     CRNN_TCM_cm  38麦对     doa_data_cm50_omni_nowhite_50h:doa_data_cm50_card_burst_nowhite_50h 3:1
        # dirs['log'] = dirs['exp'] + '/basline91'        #     CRNN_TCM_cm  38麦对     doa_data_direction_50h_cm:doa_data_direction_card_burst_50h_cm 3:1
        # dirs['log'] = dirs['exp'] + '/basline92'        #     CRNN_TCM_cm  6麦对     s80_data_card_200h_newlocation

        dirs['log'] = dirs['exp'] + '/basline93'        #     CRNN_TCM_cm  6麦对     S80分辨率、以及分辨率范围修改， CRNN_TCM_cm
        dirs['log'] = dirs['exp'] + '/basline94'        #     CRNN_TCM_cm  6麦对     S80分辨率、以及分辨率范围修改， CRNN_TCM_cm


        # dirs['log'] = dirs['exp'] + '/test'      #   card  cm50六麦对（包括圆心） TFCRNN--TCM   幅度谱相位谱

        return dirs

if __name__ == '__main__':
    opts = opt()
    args = opts().parse()
    dirs = opts().dir()


