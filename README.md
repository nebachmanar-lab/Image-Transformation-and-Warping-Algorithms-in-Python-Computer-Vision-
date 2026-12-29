# Image Transformation and Edge Detection

Core computer vision algorithms written from scratch with NumPy.

## Geometric transformations

Uses **inverse warping**: for each output pixel, find its source position, then interpolate.

| Exercise | Methods |
|---|---|
| Translation | Nearest neighbor |
| Zoom x2 | Nearest neighbor vs bilinear |
| Rotation 45° around the centre | Nearest neighbor vs bilinear |
| Affine transform | Bilinear |

## Edge detection

- 2D sliding-window filtering with zero padding
- Sobel gradients, magnitude and orientation
- Noise robustness: simple gradient compared with Sobel

## Usage

```bash
pip install numpy matplotlib
python main.py
```

Small synthetic images are built into the script, so no files are needed. Each step opens a figure; close it to continue.

