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
        parser.add_argument('--gpu-id', type=str, default='1', metavar='GPU', help='GPU ID (default: 7)')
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
        dirs = {}

        dirs['data'] = '/home/cm/dataset'
        dirs['exp'] = '/home/cm/doa/distence_estimate/exp'

        # signal data
        dirs['sousig_train'] = dirs['data'] + '/LibriSpeech/train-clean-100/'
        # dirs['sousig_train'] = '/data/rd-1-alg/cm-audio/EARS'
        dirs['sousig_val'] = dirs['data'] + '/LibriSpeech/dev-clean/'
        dirs['sousig_test'] = dirs['data'] + '/LibriSpeech/test-clean/'

        # noise data
        # dirs['noisig_train'] = '/data/rd-1-alg/huangxr-audio/dataset/train/train_noise/doa_noise/'
        # dirs['noisig_train'] = '/data/rd-1-alg/huangxr-audio/dataset/train/train_noise/brv3s'
        dirs['noisig_train'] = '/home/cm/dataset/NoiseX-92'
        dirs['noisig_val'] = '/home/cm/dataset/NoiseX-92'
        dirs['noisig_test'] = '/home/cm/dataset/NoiseX-92'

        # CM50 16k测距数据生成
        # dirs['sensig_train'] = '/home/cm/doa_data/imformal/cm50_omni_near_50h_16k/train' # CM50 16k训练数据
        # dirs['sensig_test'] = '/home/cm/doa_data/imformal/cm50_omni_near_50h_16k/test' # CM50 16k 带噪测试数据
        # dirs['sensig_test'] = '/home/cm/doa_data/imformal/cm50_omni_near_50h_16k_snr5-30/test' # CM50 16k 带噪测试数据 5,30
        # dirs['sensig_test'] = '/home/cm/doa_data/imformal/cm50_omni_near_50h_16k_snr30/test' # CM50 干净测试数据

        # 不同信噪比数据
        # SNR=5dB
        dirs['sensig_test'] = '/home/cm/doa_data/imformal/cm50_omni_near_50h_16k_snr5_t025/test'  # CM50 SNR=5dB T=0.25
        # dirs['sensig_test'] = '/home/cm/doa_data/imformal/cm50_omni_near_50h_16k_snr5_t05/test'  # CM50 SNR=5dB  T=0.5
        # dirs['sensig_test'] = '/home/cm/doa_data/imformal/cm50_omni_near_50h_16k_snr5_t075/test'  # CM50 SNR=5dB T=0.75
        # dirs['sensig_test'] = '/home/cm/doa_data/imformal/cm50_omni_near_50h_16k_snr5_t1/test'  # CM50 SNR=5dB   T=1.0
        # dirs['sensig_test'] = '/home/cm/doa_data/imformal/cm50_omni_near_50h_16k_snr5_t125/test'  # CM50 SNR=5dB T=1.25

        # SNR=15dB
        # dirs['sensig_test'] = '/home/cm/doa_data/imformal/cm50_omni_near_50h_16k_snr15_t025/test'  # CM50 SNR=15dB T=0.25
        # dirs['sensig_test'] = '/home/cm/doa_data/imformal/cm50_omni_near_50h_16k_snr15_t05/test'  # CM50 SNR=15dB  T=0.5
        # dirs['sensig_test'] = '/home/cm/doa_data/imformal/cm50_omni_near_50h_16k_snr15_t075/test'  # CM50 SNR=15dB T=0.75
        # dirs['sensig_test'] = '/home/cm/doa_data/imformal/cm50_omni_near_50h_16k_snr15_t1/test'  # CM50 SNR=15dB   T=1.0
        # dirs['sensig_test'] = '/home/cm/doa_data/imformal/cm50_omni_near_50h_16k_snr15_t125/test'  # CM50 SNR=15dB T=1.25

        # SNR=30dB
        # dirs['sensig_test'] = '/home/cm/doa_data/imformal/cm50_omni_near_50h_16k_snr30_t025/test'  # CM50 SNR=30dB T=0.25
        # dirs['sensig_test'] = '/home/cm/doa_data/imformal/cm50_omni_near_50h_16k_snr30_t05/test'  # CM50 SNR=30dB  T=0.5
        # dirs['sensig_test'] = '/home/cm/doa_data/imformal/cm50_omni_near_50h_16k_snr30_t075/test'  # CM50 SNR=30dB T=0.75
        # dirs['sensig_test'] = '/home/cm/doa_data/imformal/cm50_omni_near_50h_16k_snr30_t1/test'  # CM50 SNR=30dB   T=1.0
        # dirs['sensig_test'] = '/home/cm/doa_data/imformal/cm50_omni_near_50h_16k_snr30_t125/test'  # CM50 SNR=30dB T=1.25

        dirs['log'] = dirs['exp'] + '/basline1'       # CRNN 16k 三维空间谱测距 20个麦
        # dirs['log'] = dirs['exp'] + '/basline2'       # CRNN 16k 三维空间谱测距 20个麦
        # dirs['log'] = dirs['exp'] + '/basline3'         # CRNN 16k 三维空间谱测距 20个麦



        return dirs

if __name__ == '__main__':
    opts = opt()
    args = opts().parse()
    dirs = opts().dir()


