# Pre-trained Model Weights

## Download

The pre-trained model files are too large for GitHub (>100 MB). Download them from Google Drive:

**[Download Model Weights (Google Drive)](https://drive.google.com/drive/folders/1cQ3byQ7r5VCU-k-Btd2QnK0lhA8JWMJ5)**

## Model Files

After downloading, place these files in the `output_v5/` directory:

| File | Size | Description |
|------|------|-------------|
| `best_model.h5` | ~232 MB | Best checkpoint during training (lowest validation loss) |
| `final_model.h5` | ~232 MB | Final model after all epochs |
| `prediction_model.h5` | ~77 MB | Inference-optimized model (CTC loss layer removed) |

## Performance

- **Validation CER**: 4.55%
- **Validation WER**: 16.42%
- **Test CER**: 4.69%
- **Test WER**: 15.23%

## Usage

### For Inference

Use `prediction_model.h5` for faster inference:

```python
from tensorflow import keras
import numpy as np

# Load the prediction model
model = keras.models.load_model('output_v5/prediction_model.h5')

# Prepare your image (1920 × 128, normalized to [0,1])
image = ...  # Your preprocessed image

# Predict
predictions = model.predict(np.expand_dims(image, axis=0))

# Decode using CTC greedy decoder
# (See notebook for complete decoding logic)
```

### For Fine-tuning

Use `best_model.h5` which includes the CTC loss layer:

```python
from tensorflow import keras

# Load the full model with CTC loss
model = keras.models.load_model('output_v5/best_model.h5')

# Continue training
model.fit(train_dataset, validation_data=val_dataset, epochs=10)
```

## Training Logs

TensorBoard logs are available in `output_v5/logs/`:
- `train/`: Training metrics
- `validation/`: Validation metrics
- `training_val_loss.png`: Loss curve visualization

View logs with:
```bash
tensorboard --logdir output_v5/logs
```
