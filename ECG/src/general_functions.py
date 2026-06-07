import h5py
import numpy as np
from scipy.signal import butter, filtfilt

class Filters():
    def filter_butterworth(signal, fs, cuttoff_frequency, filter_order, nyquist_factor = 0.5, filter_type = "low", analog = False, axis = 0):
        nyquist = nyquist_factor * fs
        normal_cuttoff = cuttoff_frequency / nyquist
        b, a = butter(filter_order, normal_cuttoff, btype=filter_type, analog=analog) ## Disseny del filtre        
        filtered_signal = filtfilt(b, a, signal, axis = axis) ## Filtrat
        return filtered_signal


class FormatFunctions():
    def ecg_h5_to_array(h5_file_path):
        with h5py.File(h5_file_path, 'r') as f:
        
            # Ver dispositivos disponibles
            print("Devices:", list(f.keys()))
            
            device = list(f.keys())[0]   # normalmente solo hay uno
            
            # Ver estructura interna
            print("Inside device:", list(f[device].keys()))
            
            # Acceder a los datos raw
            raw_group = f[f"{device}/raw"]
            print("Channels:", list(raw_group.keys()))
            
            # Elegimos el canal ECG (ajusta el número si es necesario)
            ecg = raw_group["channel_3"][:]   # ← cambiar si tu ECG está en otro canal
            
        return np.array(ecg)
    
    def convert_to_millivolts(raw_signal, n_bits=16, Vcc=3.0, gain=1019):
        mV = ((raw_signal - 2**(n_bits-1)) * Vcc) / (gain * 2**n_bits) * 1000
        return mV
    
    def find_fs(h5_file_path):
        with h5py.File(h5_file_path, 'r') as f: 
            device = list(f.keys())[0]
            fs = f[device].attrs['sampling rate']
            print("Sampling frequency:", fs)
        return fs
    
    
    def find_h5_information(h5_file_path):
        with h5py.File(h5_file_path, 'r') as f:
            device = list(f.keys())[0]
            attributes = f[device].attrs.keys()
            
            raw_group = f[f"{device}/raw"]
            atr_by_ch = {}
            for ch in raw_group.keys():
                atr_by_ch[f"{ch} attrs"] = raw_group[ch].attrs.keys()
                
            return attributes, atr_by_ch