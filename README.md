# Vietnamese Handwriting OCR

An end-to-end deep learning system for recognizing Vietnamese handwritten addresses using CRNN (Convolutional Recurrent Neural Network) with CTC loss and self-attention.

## Overview

This project implements a robust OCR pipeline that converts images of handwritten Vietnamese addresses into digital text. The model achieves strong performance through careful data augmentation, a deep residual CNN backbone, bidirectional LSTMs, and self-attention mechanisms.

**Dataset**: 1,838 handwritten address samples with Vietnamese diacritics
**Input**: Variable-width grayscale images (~1853 × 120 pixels, padded to 1920 × 128)
**Output**: Unicode text with full Vietnamese character support (169 classes including blank)

---

## Model Architecture

### Why Not Character Segmentation?

A natural question arises: why not first segment each character and then recognize them individually? This approach has two critical drawbacks:

1. **Time-consuming**: Character segmentation requires detecting boundaries between characters, which is extremely challenging for cursive handwriting where characters often connect. Vietnamese diacritics (ă, â, ơ, ư, etc.) add another layer of complexity—are they separate segments or part of the base character?

2. **Expensive**: Segmentation-then-recognition requires two models: a segmentation network and a classification network. This doubles inference time and parameter count. Moreover, creating training data requires character-level bounding box annotations, which is labor-intensive.

**Our solution**: The CRNN+CTC approach performs **implicit segmentation** during training. The model learns to align character outputs with visual features automatically, without requiring character-level annotations. We only need image-text pairs.

---

### End-to-End CRNN Architecture

The model follows a three-stage pipeline: **CNN Feature Extraction → BiLSTM Sequence Modeling → CTC Decoding**

```
Input (1920 × 128 × 1)
        ↓
CNN Backbone (ResNet-style blocks with Residual Connections)
        ↓
Reshape to Sequence (240 × 512)
        ↓
2× Bidirectional LSTM (256 units each direction → 512 total)
        ↓
Multi-Head Self-Attention (8 heads)
        ↓
Dense Output Layer (169 classes)
        ↓
CTC Decoder → Text Output
```

**Total Parameters**: 20,264,297
**CNN Parameters**: 16,501,184 (81%)
**LSTM Parameters**: 3,149,824 (16%)
**Attention Parameters**: 525,568 (3%)
**Output Layer**: 86,697

---

### Stage 1: CNN Feature Extractor (ResNet-Inspired)

The CNN backbone transforms the 2D image into a 1D sequence of visual features using **residual blocks** with skip connections to prevent gradient vanishing in deep networks.

#### Input Preprocessing

Raw images have variable dimensions (typically ~1853 × 120 pixels). We:
1. **Pad to 1920 × 128**: Aspect ratio is preserved with padding to create uniform batch sizes
2. **Normalize**: Pixel values scaled to [0, 1]

#### Architecture Overview

| Block | Conv Layers | Filters | Output Shape | Pooling | Dropout |
|-------|-------------|---------|--------------|---------|---------|
| **Block 1** | 2× Conv(3×3) | 64 | 64 × 960 × 64 | (2,2) | 0.1 |
| **Block 2** | 2× Conv(3×3) | 128 | 32 × 480 × 128 | (2,2) | 0.1 |
| **Block 3** | 2× Conv(3×3) | 256 | 16 × 240 × 256 | (2,2) | 0.1 |
| **Block 4** | 2× Conv(3×3) | 512 | 8 × 240 × 512 | (2,1) | 0.1 |
| **Block 5** | 2× Conv(3×3) | 512 | 4 × 240 × 512 | (2,1) | 0.1 |
| **Block 6** | 2× Conv(3×3) | 512 | 2 × 240 × 512 | (2,1) | 0.1 |
| **Block 7** | 2× Conv(3×3) | 512 | 1 × 240 × 512 | (2,1) | - |

#### Detailed Layer-by-Layer Breakdown

**Block 1 (64 filters)**: Edge Detection
```
Input: (128, 1920, 1)
├─ Conv2D(3×3, 64, padding=same) → BatchNorm → ReLU
├─ Conv2D(3×3, 64, padding=same) → BatchNorm
└─ Add (Residual Connection) → ReLU
→ MaxPool2D(2×2) → Dropout(0.1)
Output: (64, 960, 64)
```
- **Purpose**: Detect basic edges, strokes, and corners
- **Residual Connection**: Allows gradients to flow directly back, preventing vanishing gradients

**Block 2 (128 filters)**: Stroke Patterns
```
Input: (64, 960, 128)
├─ Conv2D(3×3, 128) → BatchNorm → ReLU
├─ Conv2D(3×3, 128) → BatchNorm
└─ Add (Residual) → ReLU
→ MaxPool2D(2×2) → Dropout(0.1)
Output: (32, 480, 128)
```
- **Purpose**: Combine edges into stroke primitives (curves, loops, vertical/horizontal strokes)

**Block 3 (256 filters)**: Character Components
```
Input: (32, 480, 128)
├─ Conv2D(3×3, 256) → BatchNorm → ReLU
├─ Conv2D(3×3, 256) → BatchNorm
└─ Add (Residual) → ReLU
→ MaxPool2D(2×2) → Dropout(0.1)
Output: (16, 240, 256)
```
- **Purpose**: Recognize character parts (e.g., the "loop" in 'ô', the "hook" in 'ư')
- **Critical for Vietnamese**: Diacritics are captured here as distinct visual patterns

**Blocks 4-7 (512 filters each)**: Height Collapse with Preserved Width

Starting from Block 4, we use **asymmetric pooling (2×1)** to collapse the height dimension while preserving the width:

```
Block 4: (16, 240, 256) → (8, 240, 512)    [Pooling: 2×1]
Block 5: (8, 240, 512)  → (4, 240, 512)    [Pooling: 2×1]
Block 6: (4, 240, 512)  → (2, 240, 512)    [Pooling: 2×1]
Block 7: (2, 240, 512)  → (1, 240, 512)    [Pooling: 2×1]
```

**Why this pooling strategy?**

- **3× (2×2) pooling**: Reduces both height and width early on to increase receptive field
- **4× (2×1) pooling**: Aggressively collapses height to 1 while keeping width = 240
- **Result**: 240 timesteps for sequence modeling

**Why 240 timesteps?**

- Maximum label length in dataset: 69 characters
- 240 timesteps ÷ 69 characters ≈ 3.5 timesteps per character
- This gives CTC sufficient temporal resolution to align characters to visual features
- Fewer timesteps (e.g., 100) would cause alignment failures for long addresses

**Final Output**: After reshaping `(1, 240, 512)` → `(240, 512)`, we have:
- **240 timesteps** (horizontal positions)
- **512-dimensional feature vector** at each position

---

### Stage 2: Bidirectional LSTM Layers

Two stacked Bidirectional LSTM layers model temporal dependencies in the sequence.

```
Input: (240, 512)
├─ Bi-LSTM(256 units) → (240, 512)   [256 forward + 256 backward]
├─ Bi-LSTM(256 units) → (240, 512)
Output: (240, 512)
```

**Why Bidirectional?**

Vietnamese handwriting requires **context from both directions**:
- **Forward context**: "Hà" helps predict the next word might be "Nội" (Hanoi)
- **Backward context**: Seeing "Nội" later helps disambiguate whether "Hà" or "Hả" was written earlier

**Example**: Distinguishing "o" vs "ô" vs "ơ" requires seeing surrounding characters:
- "Hồ Chí Minh" (Ho Chi Minh City) → the "ồ" is clear from the city name context
- "Hòa Bình" (Hoa Binh province) → the "ò" is different due to diacritic

The bidirectional flow ensures the model "looks ahead" before committing to a prediction.

---

### Stage 3: Multi-Head Self-Attention

#### Motivation: The Information Bottleneck Problem

While BiLSTMs handle local stroke transitions, the Self-Attention layer resolves **global visual ambiguities**. For example, inconsistent handwriting styles (slant, pressure) are easier to normalize when the model can compare the start of the line to the end of the line instantly.

Example: "Số 42 Đặng Thị Nhu, Phường Nguyễn Thái Bình, Quận 1, TP Hồ Chí Minh"

The challenge: When the model is at position 50 (decoding "Phường"), the hidden state from position 10 ("Đặng") may have decayed through 40 LSTM steps. **The model needs global context**, not just local sequential information.

#### Self-Attention as a Solution

We introduce a **Multi-Head Self-Attention mechanism** (8 heads, 512 dimensions) immediately after the BiLSTM layers to capture **global, long-range dependencies** that recurrence alone may dilute.

**Architecture**:
```
Input: (240, 512) from BiLSTM
├─ MultiHeadAttention(num_heads=8, key_dim=64)
│   Query: BiLSTM output
│   Key: BiLSTM output
│   Value: BiLSTM output
├─ Add (Residual Connection)
└─ LayerNormalization
Output: (240, 512)
```

**How it works**:

For each position $t$, attention computes:
1. **Attention scores**: How much should position $t$ attend to all other positions?
2. **Weighted sum**: Combine information from all 240 positions based on scores
3. **Residual connection**: Add the attention output back to the original BiLSTM features

**Why 8 heads?**

Each attention head can specialize:
- **Head 1-2**: Focus on diacritics (looking up/down for dots, hooks)
- **Head 3-4**: Focus on word boundaries (spaces)
- **Head 5-6**: Focus on semantic units (Ward name → District name)
- **Head 7-8**: Focus on long-range dependencies (Street → City)

#### Vietnamese-Specific Justification

In the context of Vietnamese addresses, attention allows the model to:

1. **Resolve ambiguous strokes**: If a character stroke in position 20 is ambiguous (is it "Quân" or "Quận"?), the model can attend to position 80 where it sees "TP Hồ Chí Minh" and infer that "Quận" (District) is the correct semantic unit.

2. **Disambiguate diacritics**: Vietnamese has 5 diacritics for vowels (à, á, ả, ã, ạ). A missing or faint diacritic in position 30 can be inferred by attending to the full word context in positions 25-35.

3. **Bypass recursive decay**: Instead of information flowing sequentially through 240 LSTM steps, attention creates **direct skip connections** from early positions to late positions, preventing information loss.

**Example**:
```
Position 15: Ambiguous character (could be "B" or "Đ")
Position 45: Clear text "Bình Thạnh" (a district name)
Attention mechanism: Position 15 attends strongly to position 45 → Resolves to "B"
```

This dynamic re-weighting based on **entire sequence context** is what recurrence alone cannot achieve efficiently.

---

### Stage 4: CTC Loss & Decoding

#### The Alignment Problem

We have:
- **Model outputs**: 240 positions, each with probability over 169 classes
- **Ground truth**: Variable-length text (e.g., 69 characters)

**Problem**: How do we align "69 characters" to "240 positions"?

Traditional cross-entropy requires knowing which output position corresponds to which character—but we don't have this annotation!

#### CTC Solution

**Connectionist Temporal Classification (CTC)** solves this by:

1. **Introducing a "blank" token** (class 0): Represents "no character" at this position
2. **Allowing repetitions**: "HHHà" collapses to "Hà" after removing blanks
3. **Summing over all valid alignments**: CTC considers **all possible ways** to align the text to 240 positions

**Example for "Hà Nội":**

Valid alignments (out of infinitely many):
```
[H][H][--][à][à][à][ ][ ][--][N][ô][ô][i][i][---...---]
[H][--][à][--][--][ ][--][N][--][ô][--][i][---...---]
[--][H][à][--][ ][--][N][ô][i][---...---]
```

CTC loss = $-\log P(\text{all valid alignments})$

**Decoding (Inference)**:

We use **greedy decoding**:
1. At each position, pick the highest probability class
2. Collapse consecutive duplicates: `[H][H][à]` → `[H][à]`
3. Remove blanks: `[H][-][à]` → `Hà`

---

## Data Preprocessing

### Pipeline Overview

```
Raw Image (Variable Size) → Padding → Resize → Normalize → Augment → Model
```

### 1. Image Resizing

Raw images have dimensions around **1853 × 120 pixels**:
- **Width**: Variable (depends on address length)
- **Height**: ~120 pixels (sufficient for handwriting + diacritics)

**Preprocessing steps**:
1. **Pad to 1920 × 128**: Maintains aspect ratio, adds padding to right/bottom
2. **Why 1920?**: Nearest power-of-2-friendly dimension after pooling: 1920 → 960 → 480 → 240
3. **Why 128?**: After 3× (2×2) pooling and 4× (2×1) pooling, height becomes 1

**Pooling calculation**:
```
Height: 128 → 64 → 32 → 16 → 8 → 4 → 2 → 1 (7 pooling layers)
Width:  1920 → 960 → 480 → 240 → 240 → 240 → 240 → 240 (3× (2,2) + 4× (2,1))
```

### 2. Normalization

Pixel values are scaled from [0, 255] to [0, 1] for stable gradient flow.

### 3. Data Augmentation

With only 1,838 samples and ~20M parameters, aggressive augmentation prevents overfitting:

| Augmentation | Parameters | Why It Helps |
|--------------|-----------|--------------|
| **Elastic Transform** | α=30, σ=5 | Mimics natural stroke variation between writers |
| **Rotation** | ±3 degrees | Simulates paper tilt during writing |
| **Gaussian Noise** | σ=0.02 | Handles scanner artifacts and image compression |
| **Brightness/Contrast** | ±20% | Different pens, paper, and lighting conditions |

**Elastic distortion** is the most impactful: it warps the image using random displacement fields, creating realistic handwriting variations without changing the text.

**Visualization**: See `augmentation/augmentation_demo.png` for examples.

### 4. Character Encoding

Vietnamese addresses use **169 classes**:
- **168 characters**: Vietnamese letters, digits, punctuation, diacritics
- **1 blank token**: For CTC alignment

---

## Training

### Configuration

```python
Batch size: 32
Optimizer: RMSprop (lr=0.0001)
Epochs: 100 (early stopping after 15 epochs without improvement)
Loss: CTC loss
Regularization: Dropout (0.1 in CNN, 0.3 in LSTM), BatchNorm, Residual Connections
Data split: 90% train, 10% validation/test (184, split 50/50)
```

### Performance Metrics

- **CER (Character Error Rate)**: Levenshtein distance at character level
  $\text{CER} = \frac{\text{Insertions} + \text{Deletions} + \text{Substitutions}}{\text{Total Characters}}$

- **WER (Word Error Rate)**: Levenshtein distance at word level
  $\text{WER} = \frac{\text{Word Errors}}{\text{Total Words}}$

---

## Results

### Training Curves

![Training and Validation Loss](output_v5/logs/training_val_loss.png)

The model converges steadily with early stopping preventing overfitting.

### Final Metrics

| Split | Samples | CER | WER |
|-------|---------|-----|-----|
| **Validation** | 92 | **4.55%** | **16.42%** |
| **Test** | 92 | **4.69%** | **15.23%** |

**Interpretation**:
- **CER < 5%**: Production-ready performance for Vietnamese OCR
- **WER ~15%**: Most errors are minor (e.g., missing diacritics, confusing "Quận" vs "Quân")
- The gap between CER and WER indicates errors cluster at word boundaries, not uniformly across characters

### Smaller PyTorch version

A 5.2M-parameter PyTorch rebuild reaches 1.91% CER on its own 93-image validation split. [pytorch/README.md](pytorch/README.md) has the code, weights and experiment results. The rest of this page describes the original 20M-parameter TensorFlow model.

---

## Quick Start

### 1. Setup Environment

This project uses `uv` for dependency management (see [SETUP.md](SETUP.md)):

```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# Sync dependencies
uv sync

# Run notebook
uv run jupyter lab
```

### 2. Download Data

The full dataset (1,838 images, ~500MB) is available here:

**[Download from Google Drive](https://drive.google.com/file/d/1-hAGX91o45NA4nv1XUYw5pMw4jMmhsh5/view)**

Extract to `./data/` (see `data/README.md` for structure).

### 3. Run Training

Open `vietnamese_address_handwritting_ocr.ipynb` and execute cells sequentially. The notebook includes:
- Data loading and preprocessing
- Model architecture definition
- Training loop with callbacks
- Evaluation and inference examples

### 4. Use Pre-trained Weights

Pre-trained models are available in `output_v5/`:
- `best_model.h5`: Best validation performance (CER 4.55%)
- `prediction_model.h5`: Inference-optimized (no CTC loss layer)

---

## Project Structure

```
vietnamese-address-handwritting-ocr/
├── vietnamese_address_handwritting_ocr.ipynb  # Main notebook
├── data/                                      # Dataset
│   ├── README.md                             # Download instructions
│   ├── samples/                              # Sample images
│   └── labels.json                           # Sample labels (full dataset)
├── output_v5/                                # Trained models
│   ├── best_model.h5                         # Best checkpoint
│   ├── prediction_model.h5                   # Inference model
│   └── logs/                                 # TensorBoard logs
├── augmentation/                             # Augmentation visualizations
│   ├── augmentation_demo.png
│   └── augmentation_variations.png
├── SETUP.md                                  # Detailed setup guide
├── pyproject.toml                            # Dependencies (uv)
├── requirements.txt                          # Legacy pip format
└── README.md                                 # This file
```

---

## Key Takeaways

1. **CRNN+CTC eliminates segmentation**: Implicit alignment during training removes the need for character-level annotations
2. **Residual connections enable depth**: 7 conv blocks (with skip connections) extract hierarchical features without gradient vanishing
3. **Asymmetric pooling preserves sequence length**: (2×1) pooling collapses height while maintaining 240 timesteps for CTC alignment
4. **Attention handles long-range dependencies**: Self-attention bypasses LSTM's information bottleneck, critical for hierarchical Vietnamese addresses
5. **Data augmentation is essential**: Elastic distortion increases effective dataset size by 10-20×

---

## License

This project is for educational purposes.
