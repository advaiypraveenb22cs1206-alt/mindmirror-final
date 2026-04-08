import pandas as pd
import numpy as np
import os
import gc
import scipy.signal as sps

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

try:
    import tensorflow as tf
    from tf_keras.models import Sequential
    from tf_keras.layers import Conv1D, LSTM, Dense, Dropout, BatchNormalization
except Exception as e:
    print("[ERROR] TensorFlow/Keras not found. Run: pip install tensorflow-cpu tf-keras")
    exit(1)

print("--- MindMirror: SQI Gating Brain Architect ---")

if not os.path.exists("training_data.csv"):
    print("[ERROR] No 'training_data.csv' found.")
    exit(1)

# Helper for CHROM calculation
def calculate_chrom(seq_rgb, fs=30):
    try:
        r_arr, g_arr, b_arr = seq_rgb[:, 0], seq_rgb[:, 1], seq_rgb[:, 2]
        Xs = 3.0 * r_arr - 2.0 * g_arr
        Ys = 1.5 * r_arr + g_arr - 1.5 * b_arr
        Xs = (Xs - Xs.mean()) / (Xs.std() + 1e-8)
        Ys = (Ys - Ys.mean()) / (Ys.std() + 1e-8)
        Xs, Ys = sps.detrend(Xs), sps.detrend(Ys)
        S = Xs - (np.std(Xs) / (np.std(Ys) + 1e-8)) * Ys
        f, Pxx = sps.welch(S, fs=fs, nperseg=min(256, len(S)))
        idx = np.where((f >= 45/60.0) & (f <= 180/60.0))[0]
        if idx.size > 0:
            return f[idx[np.argmax(Pxx[idx])]] * 60.0
    except: pass
    return None

print("Loading raw optical training frames...")
df = pd.read_csv("training_data.csv", names=["ts", "r", "g", "b", "hr"])

SEQ_LEN = 150
X, y_quality = [], []

r_vals, g_vals, b_vals, hr_vals = df['r'].values, df['g'].values, df['b'].values, df['hr'].values

print("Analyzing signal quality (CHROM vs Physical HR)...")
for i in range(0, len(df) - SEQ_LEN, 30): # Jump by 1 second steps to speed up training prep
    seq_rgb = np.column_stack((r_vals[i:i+SEQ_LEN], g_vals[i:i+SEQ_LEN], b_vals[i:i+SEQ_LEN]))
    physical_hr = hr_vals[i+SEQ_LEN]
    
    # Calculate CHROM error
    chrom_hr = calculate_chrom(seq_rgb)
    if chrom_hr is None:
        quality_score = 0.0
    else:
        error = abs(chrom_hr - physical_hr)
        # Quality = 1.0 (Low error) to 0.0 (High error / Noise)
        quality_score = np.exp(-error / 15.0) 
    
    # Normalize sequence for training
    seq_std = seq_rgb.std(axis=0) + 1e-8
    seq_norm = (seq_rgb - seq_rgb.mean(axis=0)) / seq_std
    
    X.append(seq_norm)
    y_quality.append(quality_score)

X = np.array(X)
y_quality = np.array(y_quality)

print(f"Matrix Assembled: Training on {len(X)} signal sequences.")

model = Sequential([
    Conv1D(filters=32, kernel_size=5, activation='relu', input_shape=(SEQ_LEN, 3)),
    BatchNormalization(),
    Conv1D(filters=64, kernel_size=3, activation='relu'),
    BatchNormalization(),
    LSTM(64, return_sequences=True),
    LSTM(32),
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid') # Sigmoid squashes output to 0.0 - 1.0 (Quality Factor)
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])
print(model.summary())

print("\n--- INITIATING QUALITY ANALYSIS TRAINING ---")
model.fit(X, y_quality, epochs=20, batch_size=32, validation_split=0.15)

print("\n[SUCCESS] Signal Quality Model Trained!")
model.save("mindmirror_sqi_bouncer.h5")
print("\n--> Brain saved to 'mindmirror_sqi_bouncer.h5'")
print("--> The app will now use this to detect and block variance-heavy segments.")
