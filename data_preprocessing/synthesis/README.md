# Glyph Synthesis

This folder contains utilities for the JZ-Glyph synthetic image pipeline.

- `stroke_composer.py` renders glyphs from Guangling vector component metadata.
- `augmentations/` applies manuscript-domain perturbations such as background, crop, distortion, blur/noise, resize, and light/shadow effects.
- The intended output is a Synthetic-JZ split in LLaMA-Factory multimodal JSON format.
