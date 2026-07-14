"""
build_xgboost_features.py
Extracts 23 time/frequency/connectivity features from DEAP EEG data.
"""
import numpy as np
import pandas as pd
import pickle
from scipy import signal as scipy_signal
from scipy.stats import skew, kurtosis
import os

# Constants
DATA_PATH = "C:/Users/VISHAL/OneDrive/Desktop/DEAP_Pro/s01.dat"
FS = 128
BASELINE_SEC = 3.0
BASELINE_SAMPLES = int(BASELINE_SEC * FS)

WINDOW_SEC = 2.0
OVERLAP_SEC = 0.5
WINDOW_SAMPLES = int(WINDOW_SEC * FS)
STEP_SAMPLES = int((WINDOW_SEC - OVERLAP_SEC) * FS)

BANDS = {
    'Theta': (4, 8),
    'Alpha': (8, 12),
    'Beta': (12, 30),
    'Gamma': (30, 45)
}

def _band_power(psd, freqs, low, high):
    mask = (freqs >= low) & (freqs <= high)
    return float(np.mean(psd[mask])) if np.any(mask) else 0.0

def compute_window_features(fp1, fp2, fs=FS):
    eps = 1e-30
    features = {}
    
    for ch_name, segment in [('Fp1', fp1), ('Fp2', fp2)]:
        # Time-Domain
        features[f'{ch_name}_Mean'] = np.mean(segment)
        features[f'{ch_name}_Var'] = np.var(segment)
        features[f'{ch_name}_Skew'] = skew(segment)
        features[f'{ch_name}_Kurt'] = kurtosis(segment)
        
        # Hjorth Parameters
        diff1 = np.diff(segment)
        diff2 = np.diff(diff1)
        var_zero = np.var(segment) + eps
        var_d1 = np.var(diff1) + eps
        var_d2 = np.var(diff2) + eps
        
        activity = var_zero
        mobility = np.sqrt(var_d1 / var_zero)
        complexity = np.sqrt(var_d2 / var_d1) / mobility
        
        features[f'{ch_name}_Activity'] = activity
        features[f'{ch_name}_Mobility'] = mobility
        features[f'{ch_name}_Complexity'] = complexity
        
        # Frequency-Domain
        freqs, psd = scipy_signal.welch(segment, fs, nperseg=len(segment))
        for band_name, (low, high) in BANDS.items():
            features[f'{ch_name}_{band_name}'] = _band_power(psd, freqs, low, high)
            
    # Connectivity (Phase Coherence / Correlation)
    sync = np.corrcoef(fp1, fp2)[0, 1]
    features['Phase_Coherence'] = sync if not np.isnan(sync) else 0.0
    
    return features

def process_subject():
    print(f"Loading data from {DATA_PATH}...")
    with open(DATA_PATH, 'rb') as f:
        data = pickle.load(f, encoding='latin1')
        
    labels = data['labels']
    raw_data = data['data']
    
    # Extract Fp1 (ch 0), Fp2 (ch 1)
    fp1_trials = raw_data[:, 0, :]
    fp2_trials = raw_data[:, 1, :]
    
    # Arousal is column 1 (Valence is 0, Arousal 1, Dominance 2, Liking 3)
    arousal_labels = labels[:, 1]
    
    # Target Processing: Z-score standardisation
    arousal_mean = np.mean(arousal_labels)
    arousal_std = np.std(arousal_labels)
    arousal_z = (arousal_labels - arousal_mean) / (arousal_std + 1e-8)
    
    # Target Processing: Causal EMA smoothing (span=15)
    arousal_smoothed = pd.Series(arousal_z).ewm(span=15, adjust=False).mean().values
    
    all_features = []
    n_trials = fp1_trials.shape[0]
    
    for trial_idx in range(n_trials):
        # Slice off the 3-second baseline
        fp1_active = fp1_trials[trial_idx, BASELINE_SAMPLES:]
        fp2_active = fp2_trials[trial_idx, BASELINE_SAMPLES:]
        
        start = 0
        n_active = fp1_active.shape[0]
        
        while start + WINDOW_SAMPLES <= n_active:
            end = start + WINDOW_SAMPLES
            w_fp1 = fp1_active[start:end]
            w_fp2 = fp2_active[start:end]
            
            feats = compute_window_features(w_fp1, w_fp2)
            feats['Arousal'] = arousal_smoothed[trial_idx]
            feats['Trial'] = trial_idx + 1
            
            all_features.append(feats)
            start += STEP_SAMPLES
            
    df = pd.DataFrame(all_features)
    
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, 'xgboost_features_s01.csv')
    df.to_csv(out_path, index=False)
    
    print(f"Extraction complete! Saved to {out_path}")
    print(f"Shape: {df.shape}")

if __name__ == "__main__":
    process_subject()
