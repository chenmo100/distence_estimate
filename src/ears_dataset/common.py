import numpy as np
import os
import random
import librosa
import math


EPS = np.finfo(np.float32).eps

def gain_rms(audio, target_level=-25):

    rms = (audio ** 2).mean() ** 0.5
    scalar = 10 ** (target_level / 20) / (rms+EPS)
    audio = audio * scalar

    return audio

def get_target_audio(data, target_rms_dB):
    aduio_sample_rms = get_sample_rms(data)
    if aduio_sample_rms != 0.:
        gain_scalar = get_target_gain_scalar(aduio_sample_rms, target_rms_dB)
    else:
        gain_scalar = 1.   
    return gain_scalar * data

def get_snr(signal, noise):

    signal_db = get_sample_rms_dB(signal)
    noise_db = get_sample_rms_dB(noise)
    
    return signal_db - noise_db

def get_sample_rms(audio):
    return (audio ** 2).mean() ** 0.5

def get_sample_rms_dB(audio):

    rms = get_sample_rms(audio)
    if rms == 0:
        return 0
    
    return 20 * np.log10(rms / 1.)

def match_rms(audio_a, audio_b):
    rms_a_dB = get_sample_rms_dB(audio_a)
    rms_b_dB = get_sample_rms_dB(audio_b)
    diff_db = rms_b_dB - rms_a_dB
    adjusted_audio_a = audio_a * (10 ** (diff_db / 20))

    return adjusted_audio_a

def get_target_gain_scalar(rms, target_rms_dB):
    gain_scalar = 10 ** (target_rms_dB / 20)  / (rms + 1e-9)
    return gain_scalar

def peak_detection(clean_sample):
    clean_peak = np.max(np.abs(clean_sample))
    if clean_peak > 1.:
        gain_scalar_peak = 1. / clean_peak
    else:
        gain_scalar_peak = 1

    clean_sample = clean_sample  * gain_scalar_peak
    return clean_sample, gain_scalar_peak

def get_distance(x1, y1, z1, x2, y2, z2):

    distance = math.sqrt((x2 - x1)**2 + (y2 - y1)**2 + (z2 - z1)**2)

    return distance

def add_gap(sample, former, latter):

    sample = np.append(np.zeros(former), sample)
    sample = np.append(sample, np.zeros(latter))

    return sample
