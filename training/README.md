# LLaMA-Factory Training Notes

JZ-Glyph was trained with external LLaMA-Factory LoRA fine-tuning. The framework itself is not vendored in this repository.

- LLaMA-Factory repository: `https://github.com/hiyouga/LLaMA-Factory`

Use the generated multimodal JSON from `data/Synthetic-JZ/` and register it in LLaMA-Factory's dataset configuration. The JSON format follows:

```json
{
  "messages": [
    {"role": "user", "content": "<image> 減字識別"},
    {"role": "assistant", "content": "名十挑六"}
  ],
  "images": ["images/char_0001.png"]
}
```

Paper-aligned hyperparameters:

- Backbone: Qwen3-VL-8B by default.
- LoRA fine-tuning: 5 epochs.
- Learning rate: `2e-4`.
- Training data: Synthetic-JZ train split only.
- Evaluation: Synthetic-JZ test and Real-JZ test.
