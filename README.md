# 🧠 SleepSense AI — Sleep Stage Classification GUI

A beautiful web-based GUI for the Sleep Stage Classification system using multimodal biosignals (EEG, EOG, EMG) with MLP neural networks and Physiological Conflict Resolution Engine (PCRE).

---

## 📁 Project Structure

```
sleep_gui/
├── app.py                  # Flask backend
├── requirements.txt        # Python dependencies
├── templates/
│   └── index.html          # Frontend GUI
├── models/                 # Pre-trained model files
│   ├── eeg_classifier.pkl
│   ├── eeg_classifier_scaler.pkl
│   ├── eeg_classifier_features.pkl
│   ├── eog_classifier.pkl
│   ├── eog_classifier_scaler.pkl
│   ├── eog_classifier_features.pkl
│   ├── emg_classifier.pkl
│   ├── emg_classifier_scaler.pkl
│   ├── emg_classifier_features.pkl
│   └── classifier_config.json
└── README.md
```

---

## ⚡ Quick Start (VS Code)

### Step 1 — Prerequisites

Make sure you have Python 3.9+ installed. Check with:
```bash
python --version
```
If not installed, download from https://python.org

### Step 2 — Open the Project in VS Code

1. Open VS Code
2. Go to **File → Open Folder** 
3. Select the `sleep_gui` folder

### Step 3 — Create a Virtual Environment

Open the integrated terminal in VS Code (**Ctrl + `** or **Terminal → New Terminal**):

```bash
# Create virtual environment
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

You should see `(venv)` in your terminal prompt.

### Step 4 — Install Dependencies

```bash
pip install -r requirements.txt
```

This installs Flask, NumPy, Pandas, scikit-learn, and SciPy.

### Step 5 — Verify Models Are Present

```bash
# Check model files exist
ls models/
# Should show: eeg_classifier.pkl, eog_classifier.pkl, emg_classifier.pkl, etc.
```

### Step 6 — Run the Application

```bash
python app.py
```

You should see:
```
 * Running on http://127.0.0.1:5000
 * Debug mode: on
```

### Step 7 — Open in Browser

Go to: **http://localhost:5000**

---

## 🖥️ Using the GUI

### CSV Analysis Tab
1. Drop your CSV file (e.g., `Copy_of_sleep-cassette_recording_1.csv`) onto the upload zone
2. Click **▶ Analyze**
3. View the hypnogram, stage distribution, accuracy metrics, and epoch-by-epoch table

### Single Epoch Tab
1. Adjust EEG, EOG, and EMG amplitude sliders
2. Use presets (Wake / REM / N3) for quick testing
3. Click **🔍 Classify Epoch**
4. See individual signal predictions and PCRE rule applied

---

## 🚀 Deployment Guide

### Option A — Deploy on Render (Free, Recommended)

1. **Push to GitHub**
   ```bash
   git init
   git add .
   git commit -m "Initial commit"
   git remote add origin https://github.com/YOUR_USERNAME/sleep-gui.git
   git push -u origin main
   ```

2. **Sign up at** https://render.com

3. **Create a Web Service:**
   - Connect your GitHub repo
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `gunicorn app:app`
   - Environment: Python 3
   - Free tier is sufficient for demos

4. Your app will be live at `https://sleep-gui-xxxx.onrender.com`

---

### Option B — Deploy on Railway

1. Install Railway CLI:
   ```bash
   npm install -g @railway/cli
   railway login
   ```

2. Deploy:
   ```bash
   railway init
   railway up
   ```

3. Add a `Procfile`:
   ```
   web: gunicorn app:app
   ```

---

### Option C — Deploy on Heroku

1. Install Heroku CLI, then:
   ```bash
   heroku login
   heroku create sleep-stage-classifier
   ```

2. Add a `Procfile`:
   ```
   web: gunicorn app:app --workers 1 --timeout 120
   ```

3. Deploy:
   ```bash
   git push heroku main
   ```

---

### Option D — Docker Deployment

Create a `Dockerfile`:
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 5000
CMD ["gunicorn", "app:app", "--bind", "0.0.0.0:5000"]
```

Build and run:
```bash
docker build -t sleep-gui .
docker run -p 5000:5000 sleep-gui
```

---

## 🔧 Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: flask` | Run `pip install -r requirements.txt` with venv active |
| `Models not loaded` badge | Ensure all `.pkl` files are in the `models/` folder |
| Port 5000 in use | Change `app.run(port=5001)` in app.py |
| CSV not recognized | Ensure columns include `EEG`, `EOG`, `EMG`, `sleep_stage` |
| Slow analysis | Normal — up to 200 epochs analyzed per request |

---

## 📊 Expected CSV Format

Your CSV should have columns like:
```
EEG Fpz-Cz, EEG Pz-Oz, EOG horizontal, EMG submental, Resp oro-nasal, sleep_stage
0.408756,   -0.31017,   -0.263317,      3.49846,        138239845,      W
```

Sleep stage labels accepted: `W`, `Wake`, `N1`, `N2`, `N3`, `REM`, `R`, or numeric `0-4`

---

## 🧪 Tech Stack

- **Backend:** Python, Flask, scikit-learn, NumPy, SciPy
- **Frontend:** Vanilla HTML/CSS/JS, Chart.js
- **ML Models:** MLP Neural Networks (sklearn)
- **PCRE Engine:** Custom physiological rule-based resolution
