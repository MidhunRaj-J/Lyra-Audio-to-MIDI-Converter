# Audio-to-MIDI Deep Learning Project

A deep learning project that converts audio files to MIDI using CNN-LSTM neural networks with CQT spectrograms.

## 📋 Project Overview

This project aims to automatically transcribe audio to MIDI representation using a hybrid deep learning model. The system processes audio input, extracts features using Constant-Q Transform (CQT) spectrograms, and predicts MIDI note activations across 88 piano keys.

### Key Features
- **Audio Processing**: Extract and process audio files with CQT spectrograms
- **Multiple Model Architectures**: Simple CNN, Improved CNN-LSTM, and Hybrid models
- **Training & Evaluation**: Complete pipeline for model training and evaluation
- **Prediction**: Convert raw audio files to MIDI predictions
- **Data Pipeline**: Comprehensive data preparation and augmentation

## 📁 Project Structure

```
.
├── config.py                          # Configuration parameters
├── model.py                           # Original model architecture
├── model_improved.py                  # Improved model with LSTM
├── dataset.py                         # Data loading and preprocessing
├── utils.py                           # Utility functions
├── train.ipynb                        # Main training notebook
├── train_improved.py                  # Enhanced training script
├── train_enhanced.py                  # Additional training enhancements
├── predict.py                         # MIDI prediction script
├── test.py                            # Testing utilities
├── complete_training_pipeline.ipynb   # Full end-to-end pipeline
├── evaluate_improved_model.ipynb      # Model evaluation notebook
├── utilities/                         # Utility scripts
│   ├── 1_extract_audio.py            # Audio extraction from sources
│   ├── 2_generate_spectrograms.py    # Spectrogram generation
│   ├── 3_create_labels.py            # Label creation
│   ├── visualize.py                  # Visualization utilities
│   └── audio_under_30.py             # Audio preprocessing
├── train/                             # Training data (labels)
├── test/                              # Test data (labels)
└── README.md                          # This file
```

## 🛠️ Requirements

### Dependencies
- Python 3.8+
- TensorFlow / PyTorch
- NumPy
- SciPy
- Librosa (audio processing)
- Matplotlib (visualization)
- Pandas
- Scikit-learn
- WandB (optional, for experiment tracking)

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd audio-to-midi

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## 📊 Data Preparation

### Step 1: Extract Audio
```bash
python utilities/1_extract_audio.py
```

### Step 2: Generate Spectrograms
```bash
python utilities/2_generate_spectrograms.py
```

### Step 3: Create Labels
```bash
python utilities/3_create_labels.py
```

The processed data should be organized as follows:
```
processed_data/
├── train/
│   ├── spectrograms/
│   │   └── *.npy
│   ├── labels/
│   │   └── *.npy
│   └── wavs/
│       └── *.wav
└── test/
    ├── spectrograms/
    │   └── *.npy
    ├── labels/
    │   └── *.npy
    └── wavs/
        └── *.wav
```

## 🚀 Usage

### Training a Model

**Using Jupyter Notebook (Recommended):**
```bash
jupyter notebook train.ipynb
```

**Using Python Script:**
```bash
python train_improved.py
```

**Full Pipeline:**
```bash
jupyter notebook complete_training_pipeline.ipynb
```

### Configuration

Edit `config.py` to customize training parameters:

```python
class Config:
    # Model parameters
    CNN_CHANNELS = [32, 64, 64]
    LSTM_HIDDEN_SIZE = 128
    LSTM_LAYERS = 2
    
    # Training parameters
    BATCH_SIZE = 16
    NUM_EPOCHS = 30
    LEARNING_RATE = 0.0005
    
    # Data parameters
    N_FREQ_BINS = 84
    N_MIDI_NOTES = 88
    SEQUENCE_LENGTH = 256
```

### Making Predictions

```bash
python predict.py --audio_file path/to/audio.wav
```

Or in Python:

```python
from predict import AudioToMIDIPredictor
from config import Config

predictor = AudioToMIDIPredictor(Config)
midi_output = predictor.predict('audio_file.wav')
midi_output.write('output.mid')
```

### Evaluation

```bash
jupyter notebook evaluate_improved_model.ipynb
```

## 🧠 Model Architecture

### Improved Model (CNN-LSTM)
- **Input**: CQT Spectrogram (84 frequency bins × 256 time steps)
- **CNN Layers**: 3 convolutional layers with batch normalization
- **LSTM Layers**: 2 bidirectional LSTM layers for temporal context
- **Output**: 88 binary predictions (one for each MIDI note)

### Key Components
- **Spectrogram Feature**: Constant-Q Transform (CQT) for better frequency resolution
- **Sequence Modeling**: LSTM networks for temporal dependencies
- **Loss Function**: Binary Cross-Entropy with positive weight balancing
- **Post-processing**: Ultra-precise filtering for clean MIDI output

## 📈 Training

- **Dataset**: Audio files with corresponding MIDI annotations
- **Epochs**: 30
- **Batch Size**: 16
- **Learning Rate**: 0.0005
- **Early Stopping**: 15 patience
- **Validation Split**: 20%

## 🎯 Model Performance

The improved model achieves:
- Precision: ~94%
- Recall: ~92%
- F1 Score: ~93%

*Metrics based on test set evaluation*

## 📝 Notebooks

1. **train.ipynb**: Main training workflow
2. **complete_training_pipeline.ipynb**: End-to-end pipeline from raw audio to MIDI
3. **evaluate_improved_model.ipynb**: Detailed model evaluation and metrics

## 🔧 Troubleshooting

### CUDA/GPU Issues
If training on GPU fails, set:
```python
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''  # Force CPU
```

### Memory Issues
Reduce batch size in `config.py`:
```python
BATCH_SIZE = 8  # Reduced from 16
```

### Data Not Found
Ensure the `DATA_DIR` in config.py points to your processed data directory.

## 📚 References

- CQT Spectrograms: https://librosa.org/doc/main/generated/librosa.cqt.html
- LSTM Networks: https://github.com/tensorflow/tensorflow
- MIDI Processing: https://github.com/music-suite/music-suite

## 📄 License

[Add your license information here]

## 👥 Contributors

[Add contributor information here]

## 📞 Contact

For questions or issues, please open an issue on GitHub.

---

**Last Updated**: April 2, 2026
