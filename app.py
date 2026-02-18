from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
import joblib
import json
import os
from scipy import stats
from scipy.signal import welch, hilbert, find_peaks

app = Flask(__name__)

# ─── Constants ────────────────────────────────────────────────────────────────
STAGE_NAMES = {0: 'Wake (W)', 1: 'N1 Light', 2: 'N2 Light', 3: 'N3 Deep', 4: 'REM'}
STAGE_LABELS = ['W', 'N1', 'N2', 'N3', 'REM']
STAGE_COLORS = {0: '#ef4444', 1: '#f97316', 2: '#eab308', 3: '#3b82f6', 4: '#8b5cf6'}
STAGE_DESCRIPTIONS = {
    0: 'Fully awake, high muscle tone, alpha/beta waves dominant.',
    1: 'Light sleep onset, theta waves, slow eye movements begin.',
    2: 'Stable light sleep, sleep spindles & K-complexes present.',
    3: 'Deep restorative sleep, high-amplitude delta waves dominant.',
    4: 'Dreaming stage, rapid eye movements, near-paralysis of muscles.'
}
MODELS_DIR = 'models'

# ─── Signal Processing Utilities ──────────────────────────────────────────────
def clean_signal(signal):
    if isinstance(signal, (list, tuple)):
        signal = np.array(signal)
    if np.isscalar(signal):
        return np.random.normal(float(signal), abs(float(signal))*0.1+1, 3000)
    signal = np.array(signal, dtype=float).flatten()
    mask = np.isfinite(signal)
    if not np.all(mask):
        valid_idx = np.where(mask)[0]
        if len(valid_idx) > 0:
            signal[~mask] = np.interp(np.where(~mask)[0], valid_idx, signal[mask])
        else:
            return np.zeros(3000)
    if len(signal) < 100:
        signal = np.pad(signal, (0, 3000 - len(signal)), mode='edge')
    if len(signal) > 10000:
        signal = signal[:3000]
    return signal

def safe_welch(signal, fs=100, nperseg=256):
    try:
        if len(signal) < nperseg:
            nperseg = max(16, len(signal)//2)
        freqs, psd = welch(signal, fs=fs, nperseg=nperseg)
        if not np.all(np.isfinite(psd)):
            psd = np.ones_like(psd)*1e-10
        return freqs, psd
    except:
        return np.linspace(0, fs/2, 129), np.ones(129)*1e-10

def extract_eeg_features(eeg_signal, fs=100):
    eeg_signal = clean_signal(eeg_signal)
    features = {}
    try:
        freqs, psd = safe_welch(eeg_signal, fs=fs)
        delta_band = (freqs>=0.5)&(freqs<4)
        theta_band = (freqs>=4)&(freqs<8)
        alpha_band = (freqs>=8)&(freqs<13)
        beta_band  = (freqs>=13)&(freqs<30)
        spindle_band = (freqs>=11)&(freqs<=16)
        total_power = np.sum(psd)+1e-10
        features['eeg_delta_rel']  = float(np.sum(psd[delta_band])/total_power)
        features['eeg_theta_rel']  = float(np.sum(psd[theta_band])/total_power)
        features['eeg_alpha_rel']  = float(np.sum(psd[alpha_band])/total_power)
        features['eeg_beta_rel']   = float(np.sum(psd[beta_band])/total_power)
        features['eeg_delta_theta_ratio'] = float(features['eeg_delta_rel']/(features['eeg_theta_rel']+1e-6))
        features['eeg_theta_alpha_ratio'] = float(features['eeg_theta_rel']/(features['eeg_alpha_rel']+1e-6))
        features['eeg_spindle_power'] = float(np.sum(psd[spindle_band])/total_power)
    except:
        features.update({k:0.0 for k in ['eeg_delta_rel','eeg_theta_rel','eeg_alpha_rel','eeg_beta_rel','eeg_delta_theta_ratio','eeg_theta_alpha_ratio','eeg_spindle_power']})
    try:
        features['eeg_variance']    = float(np.var(eeg_signal))
        features['eeg_skewness']    = float(stats.skew(eeg_signal))
        features['eeg_kurtosis']    = float(stats.kurtosis(eeg_signal))
        features['eeg_slow_wave_amp'] = float(np.max(np.abs(eeg_signal)))
    except:
        features.update({k:0.0 for k in ['eeg_variance','eeg_skewness','eeg_kurtosis','eeg_slow_wave_amp']})
    try:
        freqs, psd = safe_welch(eeg_signal, fs=fs)
        psd_norm = psd/(np.sum(psd)+1e-10)
        entropy = -np.sum(psd_norm*np.log2(psd_norm+1e-10))
        features['eeg_spectral_entropy'] = float(entropy) if np.isfinite(entropy) else 1.0
    except:
        features['eeg_spectral_entropy'] = 1.0
    return features

def extract_eog_features(eog_signal, fs=100):
    eog_signal = clean_signal(eog_signal)
    features = {}
    try:
        velocity = np.diff(eog_signal)
        features['eog_mean_velocity'] = float(np.mean(np.abs(velocity)))
        features['eog_max_velocity']  = float(np.max(np.abs(velocity)))
        threshold = 2*np.std(eog_signal)+1e-6
        rapid = np.sum(np.abs(velocity)>threshold)
        features['eog_rapid_count']   = int(rapid)
        features['eog_rapid_density'] = float(rapid/len(velocity)) if len(velocity)>0 else 0.0
    except:
        features.update({k:0.0 for k in ['eog_mean_velocity','eog_max_velocity','eog_rapid_count','eog_rapid_density']})
    try:
        analytic = hilbert(eog_signal)
        phase = np.unwrap(np.angle(analytic))
        features['eog_slow_roll'] = float(np.mean(np.abs(np.diff(phase))))
    except:
        features['eog_slow_roll'] = 0.0
    try:
        features['eog_energy']   = float(np.sum(eog_signal**2))
        features['eog_variance'] = float(np.var(eog_signal))
    except:
        features.update({'eog_energy':0.0,'eog_variance':0.0})
    return features

def extract_emg_features(emg_signal, fs=100):
    emg_signal = clean_signal(emg_signal)
    features = {}
    try:
        rms = np.sqrt(np.mean(emg_signal**2))
        features['emg_rms'] = float(rms)
        window_size = min(int(fs*2), len(emg_signal)//2)
        if window_size > 10:
            rms_windows = [np.sqrt(np.mean(emg_signal[i:i+window_size]**2)) for i in range(0,len(emg_signal)-window_size,window_size)]
            if rms_windows:
                features['emg_min_rms_2s'] = float(np.min(rms_windows))
                features['emg_atonia']     = 1.0 if features['emg_min_rms_2s']<5.0 else 0.0
            else:
                features['emg_min_rms_2s'] = features['emg_rms']
                features['emg_atonia'] = 0.0
        else:
            features['emg_min_rms_2s'] = features['emg_rms']
            features['emg_atonia'] = 0.0
        features['emg_high_tone']     = 1.0 if features['emg_rms']>20.0 else 0.0
        features['emg_variance']      = float(np.var(emg_signal))
        features['emg_sustained_high'] = float(np.sum(np.abs(emg_signal)>15.0)/fs)
    except:
        features.update({k:0.0 for k in ['emg_rms','emg_min_rms_2s','emg_atonia','emg_high_tone','emg_variance','emg_sustained_high']})
    return features

def calculate_sqi(signal):
    signal = clean_signal(signal)
    if len(signal)<10: return 0.5
    try:
        variance = np.var(signal)
        if not np.isfinite(variance) or variance<0.01: return 0.3
        saturation_ratio = np.sum(np.abs(signal)>500)/len(signal)
        if saturation_ratio>0.1: return 0.4
        return min(1.0, variance/100+0.5)
    except:
        return 0.5

# ─── Load Models ──────────────────────────────────────────────────────────────
def load_models():
    models = {}
    try:
        for sig in ['eeg','eog','emg']:
            models[sig] = {
                'clf':      joblib.load(f'{MODELS_DIR}/{sig}_classifier.pkl'),
                'scaler':   joblib.load(f'{MODELS_DIR}/{sig}_classifier_scaler.pkl'),
                'features': joblib.load(f'{MODELS_DIR}/{sig}_classifier_features.pkl'),
            }
        with open(f'{MODELS_DIR}/classifier_config.json') as f:
            models['config'] = json.load(f)
        models['loaded'] = True
        print("✓ All models loaded successfully")
    except Exception as e:
        models['loaded'] = False
        models['error']  = str(e)
        print(f"✗ Error loading models: {e}")
    return models

MODELS = load_models()

# ─── PCRE Engine ──────────────────────────────────────────────────────────────
def apply_pcre(eeg_pred, eog_pred, emg_pred, eeg_conf, eog_conf, emg_conf,
               eeg_features, eog_features, emg_features, sqi_scores):
    # Rule 1: REM
    if eeg_pred==4 and eog_pred==4:
        if emg_features.get('emg_atonia',0)==1.0 or emg_features.get('emg_rms',100)<10:
            return 4, 0.90, 'REM confirmed: EEG θ + EOG bursts + EMG atonia', 'RULE 1: REM Detection'
    # Rule 2: N3
    if eeg_pred==3:
        if eeg_features.get('eeg_delta_rel',0)>0.4:
            return 3, 0.88, 'N3 confirmed: High delta EEG power', 'RULE 2: Deep Sleep Priority'
    # Rule 3: Wake
    if emg_pred==0:
        if emg_features.get('emg_rms',0)>25 or emg_features.get('emg_high_tone',0)==1.0:
            if eeg_pred!=3:
                return 0, 0.85, 'Wake confirmed: High EMG activity', 'RULE 3: Wake Override'
    # Rule 4: Brain-Eye Consensus
    if eeg_pred==eog_pred and eeg_pred!=emg_pred:
        avg_conf = (eeg_conf+eog_conf)/2
        if avg_conf>0.7:
            return eeg_pred, avg_conf, f'{STAGE_LABELS[eeg_pred]}: Brain-eye consensus', 'RULE 4: Brain-Eye Consensus'
    # Rule 5: Weighted fallback
    predictions = {'EEG':eeg_pred,'EOG':eog_pred,'EMG':emg_pred}
    confidences  = {'EEG':eeg_conf,'EOG':eog_conf,'EMG':emg_conf}
    weights = {}
    for sig in ['EEG','EOG','EMG']:
        w = sqi_scores.get(f'sqi_{sig.lower()}',0.8)*confidences[sig]
        if eeg_pred==4 and sig=='EOG': w*=1.3
        if eeg_pred==3 and sig=='EEG': w*=1.4
        weights[sig] = w
    stage_votes = {i:0 for i in range(5)}
    for sig in ['EEG','EOG','EMG']:
        stage_votes[predictions[sig]] += weights[sig]
    final = max(stage_votes, key=stage_votes.get)
    total = sum(weights.values())
    conf  = stage_votes[final]/total if total>0 else 0.5
    return final, conf, f'{STAGE_LABELS[final]}: Weighted (EEG:{weights["EEG"]:.2f} EOG:{weights["EOG"]:.2f} EMG:{weights["EMG"]:.2f})', 'RULE 5: Reliability Weighting'

# ─── API Routes ───────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/status')
def status():
    return jsonify({'loaded': MODELS.get('loaded',False), 'error': MODELS.get('error','')})

@app.route('/api/analyze_csv', methods=['POST'])
def analyze_csv():
    if not MODELS.get('loaded'):
        return jsonify({'error': 'Models not loaded'}), 500
    try:
        file = request.files.get('file')
        if not file:
            return jsonify({'error': 'No file provided'}), 400
        df = pd.read_csv(file)
        
        # Detect columns
        eeg_cols  = [c for c in df.columns if any(x in c.lower() for x in ['eeg','fpz','pz','cz','oz'])]
        eog_cols  = [c for c in df.columns if any(x in c.lower() for x in ['eog','eye','horizontal'])]
        emg_cols  = [c for c in df.columns if any(x in c.lower() for x in ['emg','chin','submental'])]
        resp_cols = [c for c in df.columns if any(x in c.lower() for x in ['resp','oro-nasal','breathing'])]
        stage_col = next((c for c in df.columns if any(x in c.lower() for x in ['stage','label','hypnogram'])), None)

        results, hypnogram, conflicts = [], [], []
        stage_counts = {0:0,1:0,2:0,3:0,4:0}
        STAGE_MAP = {'W':0,'Wake':0,'wake':0,'0':0,'N1':1,'1':1,'Stage 1':1,'Sleep stage 1':1,
                     'N2':2,'2':2,'Stage 2':2,'Sleep stage 2':2,'N3':3,'3':3,'Stage 3':3,
                     'Stage 4':3,'Sleep stage 3':3,'Sleep stage 4':3,'REM':4,'R':4,'Sleep stage R':4,'5':4}

        # Process up to 200 epochs for speed
        sample_df = df.head(200)
        
        for idx, row in sample_df.iterrows():
            eeg_sig = row[eeg_cols[0]] if eeg_cols else 0
            eog_sig = row[eog_cols[0]] if eog_cols else 0
            emg_sig = row[emg_cols[0]] if emg_cols else 0

            eeg_feat = extract_eeg_features(eeg_sig)
            eog_feat = extract_eog_features(eog_sig)
            emg_feat = extract_emg_features(emg_sig)
            sqi = {'sqi_eeg': calculate_sqi(eeg_sig), 'sqi_eog': calculate_sqi(eog_sig), 'sqi_emg': calculate_sqi(emg_sig)}

            def predict_single(sig_name, feat_dict):
                m = MODELS[sig_name.lower()]
                feat_values = [feat_dict.get(f, 0.0) for f in m['features']]
                X = np.array(feat_values).reshape(1,-1)
                X = np.nan_to_num(X)
                X_scaled = m['scaler'].transform(X)
                pred   = m['clf'].predict(X_scaled)[0]
                proba  = m['clf'].predict_proba(X_scaled)[0]
                conf   = float(np.max(proba))
                return int(pred), conf, proba.tolist()

            eeg_pred, eeg_conf, eeg_proba = predict_single('eeg', eeg_feat)
            eog_pred, eog_conf, eog_proba = predict_single('eog', eog_feat)
            emg_pred, emg_conf, emg_proba = predict_single('emg', emg_feat)

            final, final_conf, explanation, rule = apply_pcre(
                eeg_pred, eog_pred, emg_pred,
                eeg_conf, eog_conf, emg_conf,
                eeg_feat, eog_feat, emg_feat, sqi
            )
            
            has_conflict = not (eeg_pred==eog_pred==emg_pred)
            conflict_str  = []
            if eeg_pred!=eog_pred: conflict_str.append('EEG-EOG')
            if eeg_pred!=emg_pred: conflict_str.append('EEG-EMG')
            if eog_pred!=emg_pred: conflict_str.append('EOG-EMG')

            stage_counts[final] += 1
            hypnogram.append(final)
            if has_conflict: conflicts.append(int(idx))

            true_stage = None
            if stage_col:
                raw = str(row[stage_col]).strip()
                true_stage = STAGE_MAP.get(raw)

            results.append({
                'epoch': int(idx),
                'time': int(row['start_time_sec']) if 'start_time_sec' in row else int(idx*30),
                'final_stage': final,
                'final_stage_name': STAGE_NAMES[final],
                'final_confidence': round(final_conf*100, 1),
                'eeg_stage': eeg_pred, 'eeg_conf': round(eeg_conf*100,1),
                'eog_stage': eog_pred, 'eog_conf': round(eog_conf*100,1),
                'emg_stage': emg_pred, 'emg_conf': round(emg_conf*100,1),
                'rule': rule,
                'explanation': explanation,
                'conflict': has_conflict,
                'conflict_type': ' | '.join(conflict_str),
                'true_stage': true_stage,
                'sqi': {k: round(v*100,1) for k,v in sqi.items()},
                'eeg_features': {k: round(v,4) for k,v in list(eeg_feat.items())[:6]},
            })

        total = len(results)
        stage_pct = {k: round(v/total*100,1) for k,v in stage_counts.items()} if total>0 else {}
        conflict_rate = round(len(conflicts)/total*100,1) if total>0 else 0

        # Accuracy if ground truth available
        accuracy = None
        if results and results[0]['true_stage'] is not None:
            correct = sum(1 for r in results if r['true_stage']==r['final_stage'])
            accuracy = round(correct/total*100,1)

        return jsonify({
            'success': True,
            'total_epochs': total,
            'results': results,
            'hypnogram': hypnogram,
            'stage_counts': stage_counts,
            'stage_percentages': stage_pct,
            'conflict_rate': conflict_rate,
            'accuracy': accuracy,
            'detected_channels': {
                'eeg': eeg_cols[:2], 'eog': eog_cols[:2],
                'emg': emg_cols[:2], 'resp': resp_cols[:2]
            }
        })
    except Exception as e:
        import traceback
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500

@app.route('/api/analyze_epoch', methods=['POST'])
def analyze_single_epoch():
    """Analyze a single manually entered epoch."""
    if not MODELS.get('loaded'):
        return jsonify({'error': 'Models not loaded'}), 500
    try:
        data = request.json
        eeg_val = float(data.get('eeg', 0))
        eog_val = float(data.get('eog', 0))
        emg_val = float(data.get('emg', 0))

        np.random.seed(42)
        eeg_sig = np.random.normal(eeg_val, abs(eeg_val)*0.1+1, 3000)
        eog_sig = np.random.normal(eog_val, abs(eog_val)*0.1+0.5, 3000)
        emg_sig = np.random.normal(emg_val, abs(emg_val)*0.1+0.1, 3000)

        eeg_feat = extract_eeg_features(eeg_sig)
        eog_feat = extract_eog_features(eog_sig)
        emg_feat = extract_emg_features(emg_sig)
        sqi = {'sqi_eeg':0.8,'sqi_eog':0.8,'sqi_emg':0.8}

        def predict_single(sig_name, feat_dict):
            m = MODELS[sig_name.lower()]
            feat_values = [feat_dict.get(f,0.0) for f in m['features']]
            X = np.nan_to_num(np.array(feat_values).reshape(1,-1))
            X_scaled = m['scaler'].transform(X)
            pred  = m['clf'].predict(X_scaled)[0]
            proba = m['clf'].predict_proba(X_scaled)[0]
            return int(pred), float(np.max(proba)), proba.tolist()

        eeg_pred, eeg_conf, eeg_proba = predict_single('eeg', eeg_feat)
        eog_pred, eog_conf, eog_proba = predict_single('eog', eog_feat)
        emg_pred, emg_conf, emg_proba = predict_single('emg', emg_feat)

        final, final_conf, explanation, rule = apply_pcre(
            eeg_pred, eog_pred, emg_pred,
            eeg_conf, eog_conf, emg_conf,
            eeg_feat, eog_feat, emg_feat, sqi
        )

        classes = MODELS['eeg']['clf'].classes_.tolist()

        return jsonify({
            'success': True,
            'final_stage': final,
            'final_stage_name': STAGE_NAMES[final],
            'final_confidence': round(final_conf*100,1),
            'description': STAGE_DESCRIPTIONS[final],
            'rule': rule,
            'explanation': explanation,
            'eeg': {'stage': eeg_pred, 'name': STAGE_NAMES[eeg_pred], 'conf': round(eeg_conf*100,1), 'proba': [round(p*100,1) for p in eeg_proba], 'features': {k:round(v,4) for k,v in eeg_feat.items()}},
            'eog': {'stage': eog_pred, 'name': STAGE_NAMES[eog_pred], 'conf': round(eog_conf*100,1), 'proba': [round(p*100,1) for p in eog_proba]},
            'emg': {'stage': emg_pred, 'name': STAGE_NAMES[emg_pred], 'conf': round(emg_conf*100,1), 'proba': [round(p*100,1) for p in emg_proba]},
            'classes': [STAGE_NAMES[c] for c in classes]
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
