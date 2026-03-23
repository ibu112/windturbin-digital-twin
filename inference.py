"""
EQUINOX TWIN - Inference Script
Sampling Rate: 40000 Hz (from PDF)
"""

import numpy as np
import json
import joblib
import tensorflow as tf
from scipy.fft import fft, fftfreq
from scipy.stats import kurtosis, skew

class GearboxMonitor:
    def __init__(self, model_dir='equinox_twin_models'):
        self.autoencoder = tf.keras.models.load_model(f'{model_dir}/autoencoder.keras')
        self.pinn = tf.keras.models.load_model(f'{model_dir}/pinn.keras')
        self.scaler = joblib.load(f'{model_dir}/scaler.joblib')
        with open(f'{model_dir}/config.json') as f:
            self.config = json.load(f)
        self.sampling_rate = self.config['sampling_rate']
        self.threshold = self.config['threshold']
    
    def extract_features(self, window_data):
        features = {}
        for s in range(window_data.shape[1]):
            sig = window_data[:, s]
            p = f's{s}'
            features[f'{p}_mean'] = np.mean(sig)
            features[f'{p}_rms'] = np.sqrt(np.mean(sig**2))
            features[f'{p}_std'] = np.std(sig)
            features[f'{p}_var'] = np.var(sig)
            features[f'{p}_peak'] = np.max(np.abs(sig))
            features[f'{p}_p2p'] = np.max(sig) - np.min(sig)
            features[f'{p}_crest'] = features[f'{p}_peak'] / (features[f'{p}_rms'] + 1e-10)
            features[f'{p}_shape'] = features[f'{p}_rms'] / (np.mean(np.abs(sig)) + 1e-10)
            features[f'{p}_impulse'] = features[f'{p}_peak'] / (np.mean(np.abs(sig)) + 1e-10)
            features[f'{p}_kurtosis'] = kurtosis(sig)
            features[f'{p}_skewness'] = skew(sig)
            n = len(sig)
            fft_vals = np.abs(fft(sig))[:n//2]
            fft_freq = fftfreq(n, 1/self.sampling_rate)[:n//2]
            psd = fft_vals**2
            tp = np.sum(psd) + 1e-10
            features[f'{p}_spec_mean'] = np.mean(psd)
            features[f'{p}_spec_std'] = np.std(psd)
            features[f'{p}_spec_max'] = np.max(psd)
            features[f'{p}_spec_centroid'] = np.sum(fft_freq * psd) / tp
            features[f'{p}_spec_spread'] = np.sqrt(np.sum(((fft_freq - features[f'{p}_spec_centroid'])**2) * psd) / tp)
            features[f'{p}_dom_freq'] = fft_freq[np.argmax(psd)]
            features[f'{p}_energy_0_1k'] = np.sum(psd[fft_freq < 1000]) / tp
            features[f'{p}_energy_1k_4k'] = np.sum(psd[(fft_freq >= 1000) & (fft_freq < 4000)]) / tp
            features[f'{p}_energy_4k_10k'] = np.sum(psd[(fft_freq >= 4000) & (fft_freq < 10000)]) / tp
            features[f'{p}_energy_10k_plus'] = np.sum(psd[fft_freq >= 10000]) / tp
        return features
    
    def predict(self, vibration_data):
        features = self.extract_features(vibration_data)
        X = np.array([list(features.values())])
        X_scaled = self.scaler.transform(X)
        degradation = float(self.pinn.predict(X_scaled, verbose=0)[0, 0])
        rul = 1.0 - degradation
        if degradation < 0.3: status = "HEALTHY"
        elif degradation < 0.6: status = "WARNING"
        else: status = "CRITICAL"
        return {'status': status, 'degradation': degradation, 'rul_percent': rul*100}

if __name__ == "__main__":
    monitor = GearboxMonitor()
    test = np.random.randn(4096, 8)
    print(monitor.predict(test))
