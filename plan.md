# TrackFit AI — Complete Project Guide
### AI-Based Fitness Tracker System Using Machine Learning

---

## Overview

This guide walks you through every phase of the TrackFit AI project — from cloning the repository to completing each task and delivering a polished presentation. Follow each phase in order.

---

# PHASE 1 — Environment Setup & Cloning

## Step 1.1 — Prerequisites (Install These First)

Before cloning anything, make sure your machine has the following installed:

| Tool | Purpose | Download |
|------|---------|---------|
| Python 3.8+ | Core language | python.org |
| Anaconda / Miniconda | Environment management | anaconda.com |
| Git | Cloning the repo | git-scm.com |
| VS Code or Jupyter | Code editor / notebooks | code.visualstudio.com |

To check if Python and Git are already installed, open your terminal (Command Prompt or PowerShell on Windows) and type:

```bash
python --version
git --version
```

If both return version numbers, you're good to proceed.

---

## Step 1.2 — Clone the Repository

Open your terminal and run these commands one by one:

```bash
# 1. Navigate to where you want the project folder
cd Desktop

# 2. Clone the GitHub repository
git clone https://github.com/YashsTiwari/TrackFit-AI.git

# 3. Enter the project directory
cd TrackFit-AI
```

You should now see a folder called `TrackFit-AI` on your Desktop.

---

## Step 1.3 — Set Up the Python Environment

The project provides an `environment.yml` file for Conda. This is the **recommended** method because it installs all dependencies at the correct versions automatically.

```bash
# Create the environment from the provided file
conda env create -f environment.yml

# Activate the environment (do this every time you work on the project)
conda activate trackfit-ai
```

> ⚠️ **If conda env create fails**, try the pip method instead:
> ```bash
> pip install -r requirements.txt
> ```

**Core libraries that will be installed:**

- `numpy` — Numerical operations
- `pandas` — Data manipulation
- `scikit-learn` — ML algorithms
- `matplotlib` — Visualizations
- `scipy` — Signal processing (filtering, peak detection)

---

## Step 1.4 — Verify the Project Structure

After cloning, confirm all folders are present:

```
TrackFit-AI/
├── data/
│   ├── raw/MetaMotion/          ← Raw sensor CSV files go here
│   ├── interim/                 ← Auto-generated processed files
│   └── processed/               ← Final ML-ready data
├── src/
│   ├── data/make_dataset.py     ← Step 1 script
│   ├── features/
│   │   ├── build_features.py    ← Step 2 script
│   │   ├── remove_outliers.py
│   │   ├── count_repetitions.py ← Step 4 script
│   │   └── DataTransformation.py
│   ├── models/
│   │   └── train_model.py       ← Step 3 script
│   └── visualization/
│       └── visualize.py         ← Step 5 script
├── environment.yml
├── requirements.txt
└── README.md
```

> ✅ If all these files and folders are present, your setup is complete.

---

# PHASE 2 — Data Preparation

## Step 2.1 — Understanding the Dataset

The project uses sensor data from **MbientLab's MetaMotion wristband**, which records:

- **Accelerometer data** — measures linear movement (x, y, z axes)
- **Gyroscope data** — measures rotational movement (x, y, z axes)

The 5 exercises captured in the dataset are:

| Exercise | Label in Data |
|----------|--------------|
| Squat | `squat` |
| Bench Press | `bench` |
| Deadlift | `dead` |
| Overhead Press | `ohp` |
| Barbell Row | `row` |

The raw CSV files inside `data/raw/MetaMotion/` follow a naming pattern like:
```
A-bench-heavy2-rpe8_MetaWear_2019-01-11T16.10.08.270_C42732BE255C_Accelerometer_12.500Hz_1.4.4.csv
```

Breaking this name down:
- `A` = Participant ID
- `bench` = Exercise type
- `heavy2` = Set
- `rpe8` = Intensity level
- `Accelerometer` = Sensor type

---

## Step 2.2 — Run the Data Processing Script

This script reads all raw CSV files, merges accelerometer and gyroscope data, and saves a clean processed file.

```bash
# Make sure your conda environment is active
conda activate trackfit-ai

# Run the dataset creation script
python src/data/make_dataset.py
```

**What this script does:**
1. Reads all CSV files from `data/raw/MetaMotion/`
2. Extracts exercise labels from filenames
3. Merges accelerometer + gyroscope readings by timestamp
4. Resamples data to a consistent frequency (200ms intervals)
5. Saves output to `data/interim/01_data_processed.pkl`

**Expected output:** You should see print statements showing files being loaded, and a new file `01_data_processed.pkl` appearing in `data/interim/`.

---

## Step 2.3 — Inspect the Processed Data

Open Jupyter Notebook to verify the data:

```bash
jupyter notebook
```

Then create a new notebook and run:

```python
import pandas as pd

df = pd.read_pickle("data/interim/01_data_processed.pkl")
print(df.shape)         # Check dimensions
print(df.head())        # View first 5 rows
print(df['label'].value_counts())  # Check exercise distribution
print(df.isnull().sum()) # Check for missing values
```

You should see 6 columns (acc_x, acc_y, acc_z, gyr_x, gyr_y, gyr_z) plus a label column with the 5 exercise categories.

---

# PHASE 3 — Outlier Removal

## Step 3.1 — Understanding Outliers in Sensor Data

Sensor data can contain bad readings due to:
- Device disconnections mid-exercise
- Sudden jerky non-exercise movements
- Hardware noise spikes

The project uses **three different outlier detection methods**:

| Method | How It Works | Best For |
|--------|-------------|----------|
| IQR (Interquartile Range) | Removes values outside 1.5× the middle 50% range | Simple extreme values |
| Chauvenet's Criterion | Uses statistical probability to flag unlikely values | Normally distributed noise |
| Local Outlier Factor (LOF) | Detects isolated points in multi-dimensional space | Complex clustered noise |

---

## Step 3.2 — Run Outlier Removal

```bash
python src/features/remove_outliers.py
```

This reads `01_data_processed.pkl` and saves `02_outliers_removed_chauvenets.pkl` to `data/interim/`.

**To visualize what was removed**, add this to a notebook:

```python
import pandas as pd
import matplotlib.pyplot as plt

before = pd.read_pickle("data/interim/01_data_processed.pkl")
after = pd.read_pickle("data/interim/02_outliers_removed_chauvenets.pkl")

print(f"Before: {len(before)} rows")
print(f"After:  {len(after)} rows")
print(f"Removed: {len(before) - len(after)} rows ({(len(before)-len(after))/len(before)*100:.1f}%)")

# Plot before vs after for one column
plt.figure(figsize=(12, 4))
plt.plot(before['acc_y'].reset_index(drop=True)[:500], label='Before', alpha=0.6)
plt.plot(after['acc_y'].reset_index(drop=True)[:500], label='After', alpha=0.6)
plt.legend()
plt.title("Outlier Removal Effect on Accelerometer Y-axis")
plt.show()
```

---

# PHASE 4 — Feature Engineering

## Step 4.1 — Why Feature Engineering Matters

Raw accelerometer/gyroscope values alone are not enough for a model to classify exercises. You need to transform the signal into features that capture patterns unique to each exercise.

The features extracted include:

**Time-domain features:**
- Mean, standard deviation, min, max per window
- Correlations between axes

**Frequency-domain features (via Fourier Transform):**
- Dominant frequency of movement
- Power spectrum components
- Helps identify repetitive cyclic patterns

**PCA (Principal Component Analysis):**
- Reduces 6 axes into 3 principal components
- Removes redundancy while keeping the most variance

**Low-pass filtering:**
- Removes high-frequency noise (vibration, electrical interference)
- Keeps the smooth movement signal

---

## Step 4.2 — Run Feature Engineering

```bash
python src/features/build_features.py
```

This reads `02_outliers_removed_chauvenets.pkl` and saves `03_data_features.pkl` to `data/interim/`.

**Verify features were created:**

```python
df = pd.read_pickle("data/interim/03_data_features.pkl")
print(f"Number of features: {df.shape[1]}")
print(df.columns.tolist())
```

You should see 50+ feature columns, far more than the original 6 sensor columns.

---

# PHASE 5 — Model Training

## Step 5.1 — Understanding the ML Models

The project trains and compares multiple classification algorithms:

| Model | Strengths | Expected Performance |
|-------|----------|---------------------|
| Decision Tree | Interpretable, fast | Moderate |
| K-Nearest Neighbors | Simple, no training time | Moderate |
| Support Vector Machine (SVM) | Good on high-dimensional data | High |
| Random Forest | Ensemble, handles noise well | Very High |
| Neural Network (MLP) | Learns complex patterns | Very High |

The best model is selected using **cross-validation** and **grid search hyperparameter tuning**.

---

## Step 5.2 — Run Model Training

```bash
python src/models/train_model.py
```

This is the most time-consuming step — it may take **10–30 minutes** depending on your machine because it's testing many hyperparameter combinations.

**What it does:**
1. Loads feature data from `03_data_features.pkl`
2. Splits data into training (80%) and testing (20%) sets
3. Trains all 5 model types with Grid Search cross-validation
4. Evaluates each model on the test set
5. Prints accuracy scores and confusion matrix
6. Saves the best model

**Expected output:**
```
Random Forest Accuracy: 0.9724
SVM Accuracy: 0.9512
Neural Network Accuracy: 0.9688
...
Best Model: Random Forest (~97% accuracy)
```

---

## Step 5.3 — Evaluate Model Performance in Notebook

```python
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

# Load your predictions (adjust variable names as needed based on train_model.py output)
# Plot confusion matrix
labels = ['bench', 'dead', 'ohp', 'row', 'squat']

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels, cmap='Blues')
plt.title("Confusion Matrix — Exercise Classification")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("reports/figures/confusion_matrix.png", dpi=150)
plt.show()

print(classification_report(y_test, y_pred, target_names=labels))
```

---

# PHASE 6 — Repetition Counting

## Step 6.1 — How Rep Counting Works

Each exercise produces a cyclic wave pattern in the sensor data. For example, a squat going down and up creates one complete wave cycle. The algorithm:

1. Applies a **low-pass filter** to smooth the signal
2. Uses **peak detection** to find the top of each cycle
3. Counts peaks = counts repetitions

---

## Step 6.2 — Run Repetition Counting

```bash
python src/features/count_repetitions.py
```

**Visualize rep counting manually in a notebook:**

```python
from scipy.signal import find_peaks, argrelextrema
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_pickle("data/interim/03_data_features.pkl")

# Filter for one exercise set (e.g., squat)
subset = df[df['label'] == 'squat'].reset_index(drop=True)

# Use acc_r (magnitude) for peak detection
# acc_r = sqrt(acc_x² + acc_y² + acc_z²)
subset['acc_r'] = np.sqrt(subset['acc_x']**2 + subset['acc_y']**2 + subset['acc_z']**2)

# Smooth the signal
from scipy.ndimage import uniform_filter1d
smoothed = uniform_filter1d(subset['acc_r'], size=10)

# Find peaks
peaks, _ = find_peaks(smoothed, distance=50, prominence=0.3)

plt.figure(figsize=(14, 4))
plt.plot(smoothed, label='Smoothed Signal')
plt.plot(peaks, smoothed[peaks], 'x', color='red', markersize=10, label=f'Peaks ({len(peaks)} reps)')
plt.title("Repetition Detection — Squat")
plt.legend()
plt.tight_layout()
plt.savefig("reports/figures/rep_counting.png", dpi=150)
plt.show()

print(f"Detected reps: {len(peaks)}")
```

---

# PHASE 7 — Visualization

## Step 7.1 — Generate All Visualizations

```bash
python src/visualization/visualize.py
```

This generates charts in `reports/figures/`.

**Additional key plots to create for your report:**

```python
# 1. Raw sensor data plot for each exercise
fig, axes = plt.subplots(5, 1, figsize=(14, 16))
exercises = ['bench', 'dead', 'ohp', 'row', 'squat']

for i, ex in enumerate(exercises):
    subset = df[df['label'] == ex].reset_index(drop=True)[:200]
    axes[i].plot(subset['acc_x'], label='X')
    axes[i].plot(subset['acc_y'], label='Y')
    axes[i].plot(subset['acc_z'], label='Z')
    axes[i].set_title(f'{ex.upper()} — Accelerometer Signal')
    axes[i].legend(loc='upper right')

plt.tight_layout()
plt.savefig("reports/figures/all_exercises_raw.png", dpi=150)
plt.show()
```

```python
# 2. Bar chart comparing model accuracy
models = ['Decision Tree', 'KNN', 'SVM', 'Neural Net', 'Random Forest']
accuracy = [0.82, 0.78, 0.95, 0.96, 0.97]  # Replace with actual values

plt.figure(figsize=(10, 5))
bars = plt.bar(models, accuracy, color=['#e74c3c','#e67e22','#3498db','#2ecc71','#9b59b6'])
plt.ylim(0.7, 1.0)
plt.ylabel("Accuracy")
plt.title("Model Comparison — Exercise Classification Accuracy")
for bar, acc in zip(bars, accuracy):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
             f'{acc:.1%}', ha='center', fontsize=10)
plt.tight_layout()
plt.savefig("reports/figures/model_comparison.png", dpi=150)
plt.show()
```

---

# PHASE 8 — Presentation Guide

## Step 8.1 — Presentation Structure (10–15 Slides)

Here is the recommended slide-by-slide structure:

---

### Slide 1 — Title Slide
**Content:**
- Project Title: AI-Based Fitness Tracker System Using Machine Learning
- Your name(s) and student IDs
- Course name and date
- University/Institution logo

**Design tip:** Use a dark background with a fitness/gym image overlay at low opacity. Keep text minimal and large.

---

### Slide 2 — Problem Statement
**Content:**
- What problem does manual fitness tracking have?
- Bullet: No automatic exercise recognition
- Bullet: Inaccurate rep counting
- Bullet: No real-time form feedback
- Closing question: *"Can machine learning solve this?"*

**Visual:** Simple infographic — a person tracking manually vs. an AI tracking automatically

---

### Slide 3 — Objectives
**Content:**
- List your 5 objectives clearly
- Use icons next to each (sensor icon, brain icon, chart icon, etc.)

**Design tip:** Use a numbered card layout, one card per objective.

---

### Slide 4 — System Architecture / Workflow
**Content:**
Show the full pipeline as a flowchart:

```
Raw Sensor Data → Preprocessing → Feature Engineering → ML Model → Classification + Rep Count → Visualization
```

**Visual:** A horizontal flow diagram with arrows. Each box is a different color. This is one of your strongest slides — spend time making it look clean.

---

### Slide 5 — Dataset & Data Collection
**Content:**
- MetaMotion wristband device (show image of the device)
- 5 exercises: Squat, Bench, Deadlift, OHP, Row
- Multiple participants, heavy and light sets
- Show sample raw sensor graphs (save from your notebook)

**Visual:** Side-by-side accelerometer graphs for 2 different exercises to show they look different.

---

### Slide 6 — Data Preprocessing & Outlier Removal
**Content:**
- Mention resampling to 200ms intervals
- Explain the 3 outlier methods: IQR, Chauvenet's, LOF
- Show before/after graph

**Visual:** The before/after line plot you generated showing outlier removal effect.

---

### Slide 7 — Feature Engineering
**Content:**
- Why raw values aren't enough
- Feature categories: Time-domain, Frequency-domain, PCA, Low-pass filter
- From 6 raw columns → 50+ feature columns

**Visual:** A table showing old features vs new features, or a bar chart of feature importance from Random Forest.

---

### Slide 8 — Machine Learning Models
**Content:**
- List the 5 models you trained
- Briefly explain Random Forest (your best model) — "an ensemble of decision trees that vote on the output"
- Mention cross-validation and grid search

**Visual:** A simple diagram of how Random Forest works (multiple trees → majority vote)

---

### Slide 9 — Results — Model Accuracy
**Content:**
- Show the bar chart comparing all 5 model accuracies
- Highlight that Random Forest achieved ~97%
- Show the confusion matrix

**Visual:** The model comparison bar chart + confusion matrix heatmap side by side.

---

### Slide 10 — Results — Repetition Counting
**Content:**
- Explain peak detection briefly
- Show actual vs. predicted rep count bar chart (from the Results image in the repo)
- Mention accuracy of counting

**Visual:** The rep counting signal plot (peaks marked in red) + the blue/red actual vs. predicted bar chart.

---

### Slide 11 — Live Demo (Optional but Powerful)
**Content:**
- Run your notebook live showing:
  1. Loading a sensor reading
  2. Running it through the model
  3. Getting the predicted exercise label
  4. Counting the reps

**Tip:** Prepare this in advance. Pre-run all cells so outputs are already cached — only "replay" key cells during the demo. Have a backup screenshot in case of technical issues.

---

### Slide 12 — Challenges Faced
**Content:**
Be honest — this builds credibility with your audience. Common challenges:
- Handling noisy and inconsistent sensor data
- Choosing the right signal processing parameters (filter cutoff, peak threshold)
- Long training time for hyperparameter tuning
- Class imbalance between exercises

**Design tip:** Use a two-column layout: "Challenge" on the left, "How We Solved It" on the right.

---

### Slide 13 — Conclusion
**Content:**
- System successfully classifies 5 exercises at ~97% accuracy
- Rep counting implemented using peak detection
- Demonstrates how ML can automate fitness tracking
- Reduces need for manual logging

---

### Slide 14 — Future Work
**Content:**
- Add more exercises (bodyweight, cardio)
- Integrate with Apple HealthKit / Google Fit
- Real-time Bluetooth streaming from wearable
- Reinforcement learning for personalized feedback

---

### Slide 15 — Questions / Thank You
**Content:**
- Simple "Thank You" slide
- Your contact / GitHub link
- University logo

---

## Step 8.2 — Presentation Delivery Tips

**Before the day:**
- Practice at least 2 full run-throughs aloud
- Time yourself — aim for 12–15 minutes + 3 minutes for Q&A
- Save your slides as both .pptx AND .pdf (in case fonts break on another computer)
- Export all key graphs to PNG at 150+ DPI

**During the presentation:**

1. **Opening (30 seconds):** Start with the problem, not your name. E.g., *"Imagine you're at the gym — how do you know you're doing 12 reps of bench press and not 10? Today we built a system that knows for you."*

2. **Don't read the slides.** Slides are visual aids, not a script. Know your content.

3. **Point to visuals actively.** When showing the confusion matrix, explain what each cell means.

4. **On the methodology slide,** briefly pause and say: *"This pipeline is the heart of the system — every step feeds into the next."*

5. **On results,** don't just say "97% accuracy." Say: *"Out of every 100 exercise samples, the model correctly identifies 97 of them — comparable to what you'd expect from a commercial fitness tracker."*

**Answering Q&A:**
- If you don't know: *"That's a great question. We didn't explore that in this version, but it's a good direction for future work."*
- Common questions to prepare for:
  - *Why not use a camera instead of a wristband?* (Privacy, wearability, cost)
  - *Can this work with any smartwatch?* (In theory yes, if accelerometer + gyroscope are available)
  - *What is your dataset size?* (Know the number of samples)
  - *Why Random Forest over Neural Networks?* (Slightly better accuracy + easier to interpret + less overfitting with small dataset)

---

## Step 8.3 — Recommended Tools for Slides

| Tool | Pros | Best For |
|------|------|----------|
| Microsoft PowerPoint | Full control, animations | Professional look |
| Google Slides | Easy sharing, collaboration | Group projects |
| Canva | Beautiful templates, easy design | Visual-heavy presentations |
| Jupyter Slides (RISE) | Show live code alongside slides | Technical audiences |

---

# PHASE 9 — Submission Checklist

Before submitting your project, confirm you have:

- [ ] Cloned and run all 5 scripts successfully
- [ ] `data/interim/` contains all 3 `.pkl` files
- [ ] `reports/figures/` contains all saved visualizations
- [ ] Confusion matrix generated and saved
- [ ] Rep counting plot generated and saved
- [ ] Model accuracy comparison bar chart created
- [ ] Presentation slides completed (15 slides)
- [ ] Code is commented and readable
- [ ] README.md updated with your names and course info
- [ ] Repository credited in your report (cite the original source)

---

# Quick Reference — Command Order

Run these in sequence every time you start fresh:

```bash
# 1. Activate environment
conda activate trackfit-ai

# 2. Process raw data
python src/data/make_dataset.py

# 3. Remove outliers
python src/features/remove_outliers.py

# 4. Engineer features
python src/features/build_features.py

# 5. Train ML models
python src/models/train_model.py

# 6. Count repetitions
python src/features/count_repetitions.py

# 7. Generate visualizations
python src/visualization/visualize.py
```

---

*Guide prepared for: AI-Based Fitness Tracker System Using Machine Learning*
*GitHub Source: github.com/YashsTiwari/TrackFit-AI*