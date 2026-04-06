import os
import argparse
import tqdm
from OptSRPDNN import opt
from utils import set_seed, save_file, load_file
import soundfile

audio_path = ""
audio_files = os.listdir(audio_path)
audio_num = len(audio_files)
pbar = tqdm.tqdm(audio_files, desc='Processing audio files')

for audio_files in pbar:

    file_path = os.path.join(audio_path, audio_files)
    tmp_json = {}

    mic_signals, fs = soundfile.read(file_path)
    tmp_json['doa'] = doa.astype(np.float32)
    tmp_json['vad_sources'] = vad.astype(np.float32)
    sig_path = save_dir + '/' + str(idx) + '.wav'

    save_file(mic_signals, tmp_json, sig_path)

save_dir = dirs['sensig_' + args.stage]
exist_temp = os.path.exists(save_dir)
if exist_temp == False:
    os.makedirs(save_dir)
    print('make dir: ' + save_dir)




