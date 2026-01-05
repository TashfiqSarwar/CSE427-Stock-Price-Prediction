# GPU & Performance Optimization Guide

## 🚀 GPU Setup for PyTorch

### 1. Check CUDA Availability

Your GPU needs NVIDIA CUDA support. Check your GPU:

```powershell
nvidia-smi
```

### 2. Install PyTorch with CUDA Support

Visit: https://pytorch.org/get-started/locally/

For CUDA 11.8 (most common):

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

For CUDA 12.1:

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

CPU-only (current setup):

```powershell
pip install torch torchvision torchaudio
```

### 3. Verify GPU Access in Python

```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
print(f"Device count: {torch.cuda.device_count()}")
if torch.cuda.is_available():
    print(f"Device name: {torch.cuda.get_device_name(0)}")
```

## ⚙️ VSCode Settings for Performance

### settings.json

Add to `.vscode/settings.json`:

```json
{
  // Python
  "python.analysis.memory.keepLibraryAst": false,
  "python.analysis.memory.keepLibraryLocalVariables": false,

  // Jupyter
  "jupyter.widgetScriptSources": ["jsdelivr.com", "unpkg.com"],
  "jupyter.askForKernelRestart": false,

  // Files
  "files.exclude": {
    "**/__pycache__": true,
    "**/.ipynb_checkpoints": true,
    "**/.pytest_cache": true,
    "**/lightning_logs": true
  },

  // Git
  "git.ignoreLimitWarning": true,

  // Large files
  "files.watcherExclude": {
    "**/processed_data/**": true,
    "**/stocks/**": true,
    "**/.venv/**": true
  }
}
```

## 🔧 Code Optimizations

### 1. Auto GPU Detection (Already added to notebook)

```python
# Automatic GPU detection
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
```

### 2. PyTorch Lightning GPU Settings

```python
trainer = Trainer(
    accelerator='auto',  # Automatically use GPU if available
    devices=1,
    max_epochs=100,
    logger=TensorBoardLogger('lightning_logs/'),
    callbacks=[EarlyStopping(monitor='val_loss', patience=10)]
)
```

### 3. Batch Size Optimization

- **CPU**: 32-64
- **GPU**: 128-512 (can go higher with more VRAM)

### 4. DataLoader Settings

```python
DataLoader(
    dataset,
    batch_size=256,  # Larger for GPU
    num_workers=4,    # Use multiple CPU cores
    pin_memory=True,  # Faster CPU->GPU transfer
    persistent_workers=True  # Reuse workers
)
```

## 💾 Memory Optimization

### 1. Clear GPU Cache

```python
if torch.cuda.is_available():
    torch.cuda.empty_cache()
```

### 2. Mixed Precision Training (16-bit)

Faster training, less memory:

```python
trainer = Trainer(
    accelerator='auto',
    devices=1,
    precision='16-mixed'  # Use FP16
)
```

### 3. Gradient Accumulation

Train with larger effective batch sizes:

```python
trainer = Trainer(
    accumulate_grad_batches=4  # Effective batch = 4x actual
)
```

## 📊 Expected Speed Improvements

### Training Time Comparison (100 epochs):

- **CPU (8 cores)**: ~2-4 hours
- **GPU (RTX 3060)**: ~10-20 minutes ⚡ **10-20x faster**
- **GPU (RTX 3090)**: ~5-10 minutes ⚡ **30-40x faster**

### Model-Specific Gains:

- **LSTM/GRU**: 5-15x faster on GPU
- **PatchTST/Transformer**: 10-30x faster on GPU
- **Prophet/XGBoost**: Minimal (CPU-optimized)

## 🔍 Performance Monitoring

### GPU Utilization

```powershell
# Watch GPU usage in real-time
nvidia-smi -l 1
```

### PyTorch Profiler

```python
with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA]
) as prof:
    # Your training code
    pass

print(prof.key_averages().table())
```

## 🐛 Common Issues

### Issue: CUDA Out of Memory

**Solutions:**

- Reduce batch size
- Use gradient accumulation
- Enable mixed precision training
- Clear cache between runs

### Issue: GPU Not Detected

**Solutions:**

- Update NVIDIA drivers
- Reinstall PyTorch with correct CUDA version
- Check `nvidia-smi` shows your GPU

### Issue: Slow Data Loading

**Solutions:**

- Increase `num_workers` in DataLoader
- Use `pin_memory=True`
- Preprocess data once, save to disk
- Use faster storage (SSD over HDD)

## 📝 Recommended Workflow

1. **Develop on small dataset (CPU OK)**
2. **Test on medium dataset (GPU recommended)**
3. **Full training on complete dataset (GPU essential)**

## 🎯 Quick Start Checklist

- [ ] Install CUDA-enabled PyTorch
- [ ] Run GPU detection code
- [ ] Update batch sizes
- [ ] Set `accelerator='auto'` in trainers
- [ ] Add `pin_memory=True` to DataLoaders
- [ ] Monitor GPU usage with `nvidia-smi`
- [ ] Enable mixed precision if needed

## 📚 Additional Resources

- PyTorch GPU docs: https://pytorch.org/docs/stable/notes/cuda.html
- Lightning GPU guide: https://lightning.ai/docs/pytorch/stable/accelerators/gpu.html
- CUDA downloads: https://developer.nvidia.com/cuda-downloads
