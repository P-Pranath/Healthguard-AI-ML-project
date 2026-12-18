# Healthguard

Healthguard is an experimental college project exploring computer vision and voice processing through three FastAPI demos.

**For educational use only.** The repository contains no training code, weights or validation results for a jaundice-specific CNN. Do not use these demos for medical screening or diagnosis.

## What the demos do

- [Image classification](Images/image.py) uses a pretrained Vision Transformer (`google/vit-base-patch16-224`) to return general image labels and scores.
- [Colour analysis](Jaundice/main.py) uses OpenCV to select pixels in two fixed hue, saturation and value (HSV) ranges. It combines their mean hues into a score using fixed weights.
- [Combined image and voice app](Both_voice&image/main.py) uses the same Vision Transformer for images and Whisper `base` for speech transcription. It processes the two inputs independently.

## Interpreting the colour score

The masks named `skin` and `sclera` match colours anywhere in the image, including the background. They cannot establish which pixels depict skin or the whites of the eyes. Lighting, camera settings and skin tone can affect which pixels match. An empty mask contributes zero.

The API retains the field name `jaundice_probability` for compatibility. Its value is a heuristic colour score with no validated relationship to the likelihood of jaundice. A zero score can simply mean that no pixels matched either range.

## Local data

Use non-sensitive test files. The image and combined apps save uploads under `uploads/` and create SQLite databases in the working directory. The combined app also stores labels and transcripts. Replacing database records can leave earlier files on disk. Keep these files out of version control and remove them after testing.
