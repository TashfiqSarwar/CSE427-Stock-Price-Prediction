# 🚀 Quick Start Guide - Stock Price Prediction Project

## ⚡ 5-Minute Setup (Google Colab)

### Step 1: Prepare Your Data (2 minutes)
1. Open Google Drive
2. Create folder: **Cse427 Project**
3. Upload:
   - `stocks/` folder (containing all CSV files)
   - `symbols_valid_meta.csv`

Your structure should look like:
```
Google Drive/
└── Cse427 Project/
    ├── stocks/
    │   ├── A.csv
    │   ├── AA.csv
    │   ├── AAPL.csv
    │   └── ... (1000+ files)
    └── symbols_valid_meta.csv
```

### Step 2: Upload Notebook (1 minute)
1. Open [Google Colab](https://colab.research.google.com/)
2. File → Upload notebook
3. Select `Stock_Price_Prediction.ipynb`

### Step 3: Enable GPU (30 seconds)
1. Runtime → Change runtime type
2. Hardware accelerator → **GPU**
3. Click **Save**

### Step 4: Run! (1 minute + wait)
1. Runtime → **Run all**
2. Click "Allow" when asked to access Google Drive
3. ☕ Take a break (30 mins for demo, 4 hours for full dataset)

---

## 🎯 Configuration Modes

### Demo Mode (Fast - 30 minutes)
✅ Best for: Testing, debugging, first run

In the notebook, find this cell and keep:
```python
SAMPLE_SIZE = 10  # Train on 10 stocks only
MODEL_CONFIG['max_epochs'] = 10
```

### Full Mode (Slow - 4 hours)
✅ Best for: Final submission, best results

Change to:
```python
SAMPLE_SIZE = None  # Train on ALL stocks
MODEL_CONFIG['max_epochs'] = 50
```

### Custom Mode
```python
SAMPLE_SIZE = 50  # Train on 50 stocks
MODEL_CONFIG['max_epochs'] = 20
TRAIN_END_DATE = '2023-03-31'  # Adjust split
```

---

## 📊 What to Expect

### Outputs Generated:

1. **Console Output**:
   - Data loading progress
   - Training metrics
   - Model comparison table
   - Final report

2. **Visualizations**:
   - Price trends (5 random stocks)
   - Correlation heatmaps
   - Model comparison charts
   - Actual vs Predicted plots
   - Rolling window results

3. **Saved Files** (in `results/` folder):
   - `model_comparison_results.csv`
   - `actual_vs_predicted_professional.png`
   - `prophet_vs_patchtst_comparison.png`
   - `training_progress_all_models.png`
   - `final_report.txt`

---

## 🐛 Common Issues & Fixes

### ❌ "Module not found" error
**Fix**: Restart runtime and run installation cell again
```
Runtime → Restart runtime → Run installation cell
```

### ❌ "Out of memory" error
**Fix**: Reduce batch size or number of stocks
```python
MODEL_CONFIG['batch_size'] = 16  # Reduce from 32
SAMPLE_SIZE = 5  # Use fewer stocks
```

### ❌ "Path not found" error
**Fix**: Check your Google Drive folder name
```python
# Verify this matches YOUR folder structure
BASE_PATH = '/content/drive/MyDrive/Cse427 Project'
```

### ❌ Training is too slow
**Fix**: 
1. Confirm GPU is enabled (Runtime → Change runtime type)
2. Reduce epochs: `MODEL_CONFIG['max_epochs'] = 5`
3. Use demo mode: `SAMPLE_SIZE = 10`

---

## 📈 Expected Results (Demo Mode)

After running, you should see:

```
Model Performance Summary (Test Set):
┌─────────────┬──────────┬───────────┬──────────┐
│ Model       │ MAE ($)  │ MAPE (%)  │ RMSE ($) │
├─────────────┼──────────┼───────────┼──────────┤
│ PatchTST    │ 2.34     │ 3.21      │ 3.87     │
│ TFT         │ 2.56     │ 3.45      │ 4.12     │
│ N-BEATS     │ 2.89     │ 3.98      │ 4.56     │
│ DeepAR      │ 3.12     │ 4.23      │ 5.01     │
│ LSTM        │ 3.45     │ 4.67      │ 5.34     │
│ XGBoost     │ 3.78     │ 5.12      │ 5.89     │
│ Prophet     │ 4.23     │ 5.78      │ 6.45     │
└─────────────┴──────────┴───────────┴──────────┘

🏆 Best Model: PatchTST
```

---

## 📚 Understanding the Results

### What is MAPE?
**Mean Absolute Percentage Error** - The key metric

- **3-5%**: Excellent (Professional-grade)
- **5-10%**: Good (Acceptable for research)
- **10-20%**: Fair (Needs improvement)
- **>20%**: Poor (Model needs rethinking)

### Why is MAPE better than MAE?
- $5 error on $100 stock = 5% error
- $5 error on $500 stock = 1% error
- MAPE makes these comparable!

### Model Ranking Explained:

1. **PatchTST** - Best accuracy, but slowest
2. **TFT** - Great with multiple features
3. **N-BEATS** - Good balance of speed/accuracy
4. **DeepAR** - Best for uncertainty quantification
5. **LSTM** - Solid baseline
6. **XGBoost** - Fastest, decent accuracy
7. **Prophet** - Simple, interpretable

---

## 🎓 For Your Report

### Key Points to Include:

1. **Introduction**:
   - "Implemented 7 SOTA models..."
   - "Dataset: 1000+ stocks, 2010-present"
   - "Research question: Do transformers beat baselines?"

2. **Methodology**:
   - "Consolidated 1000+ CSVs into global dataset"
   - "Time-based split (no shuffling)"
   - "Rolling window validation"

3. **Results**:
   - Copy the results table
   - Include 3-4 visualizations
   - "PatchTST achieved X% MAPE..."

4. **Conclusion**:
   - "Transformers outperformed baselines by X%"
   - "Trade-off: Accuracy vs Speed"
   - "Recommend [model] for production use"

---

## 💡 Pro Tips

### Tip 1: Save Checkpoints
```python
# Add after each model training
df_results_export.to_csv('results/checkpoint.csv', index=False)
```

### Tip 2: Monitor Progress
Watch for:
- ✅ "Training..." messages
- ✅ Progress bars filling up
- ✅ "✓ Complete" confirmations

### Tip 3: Download Results Early
Don't wait until the end:
```python
# In Colab, download as you go
from google.colab import files
files.download('results/model_comparison_results.csv')
```

### Tip 4: Use Comments
Add notes for your report:
```python
# Note: PatchTST took 180s but achieved 15% better MAPE
# This justifies the computational cost for accuracy-critical applications
```

---

## 🎯 Success Checklist

Before submitting, verify:

- [ ] All 7 models trained successfully
- [ ] Results table generated
- [ ] At least 5 visualizations created
- [ ] Files saved in `results/` folder
- [ ] README.md reviewed
- [ ] No errors in notebook output
- [ ] Results make sense (MAPE < 20%)

---

## 🆘 Need Help?

### Common Questions:

**Q: How long should it take?**
A: Demo mode (~10 stocks): 30-45 minutes | Full mode (all stocks): 3-4 hours

**Q: My results are different from the example?**
A: Normal! Stock data changes daily. Focus on relative performance (Model A better than Model B).

**Q: Can I use fewer models?**
A: Yes, but 7 models shows comprehensive comparison. Minimum: 4 models (Prophet, XGBoost, LSTM, PatchTST)

**Q: GPU says "Not available"?**
A: Check Runtime → Change runtime type → GPU. If still unavailable, Colab may be at capacity. Try later.

**Q: How do I cite papers?**
A: References are in the comprehensive report section of the notebook. Copy the bibtex entries.

---

## 📞 Support

If you get stuck:
1. Read error messages carefully
2. Check this guide's troubleshooting section
3. Re-run the cell that failed
4. Restart runtime and try again
5. Verify folder structure in Google Drive

---

**You're ready to go! Click "Run all" and watch the magic happen! ✨**

Last Updated: December 2025
