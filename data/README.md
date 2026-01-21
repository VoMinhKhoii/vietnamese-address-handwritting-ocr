# Dataset

## Download Full Dataset

The `samples/` folder contains only 5 sample images for demonstration purposes.

**The full dataset (1,838 images, ~500MB) is available here:**

[Download from Google Drive](https://drive.google.com/file/d/1-hAGX91o45NA4nv1XUYw5pMw4jMmhsh5/view)

## Dataset Structure

After downloading and extracting, your `data/` folder should look like:

```
data/
├── README.md
├── labels.json                 # Full labels mapping (1,838 entries)
├── 0000_samples.png
├── 0001_samples.png
├── 0002_samples.png
└── ...                         # (all 1,838 images)
```

## Dataset Details

- **Total Images**: 1,838
- **Format**: PNG (grayscale)
- **Content**: Handwritten Vietnamese addresses
- **Labels**: JSON file mapping filenames to text labels
- **Characters**: 140 unique Vietnamese characters (including diacritics)

## Usage

The main notebook `vietnamese_address_handwritting_ocr.ipynb` expects the data to be in this folder with the structure above.
