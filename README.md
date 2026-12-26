# ink-color-rt

INT8 quantization-aware fine-tuned (QAT) arbitrary-size greyscale-to-color model in PyTorch. `ink-color-rt` compresses `ink-color` to **739 KB** in per-channel INT8 and includes toggleable `gan-color` and `edge-color-creative` LoRA adapters.

**We recommend either the base model or the GAN Color LoRA as your default.** Run without a flag for the base model or use `--gan-color` for GAN Color. Try Edge Color Creative (`--edge-color-creative`) for more creative renderings.

![One grayscale eye, Ink-Color RT base colorization and two LoRA variants, with Ink-2 enlargement](examples/rt_color_comparison.png)

Iris-2 generated the source at 448 × 672 with upscaling disabled. We reduced it to 112 × 168 and cropped one eye. Ink-Color RT receives only the [32 × 24 grayscale crop](examples/eye-gray.png). Every color result shown here uses one **Ink-2 4× pass after colorization** to reach 128 × 96. The input is magnified for comparison. [Download the individual PNGs](examples/).

The CLI runs the dequantized QAT weights in `weights/ink-color-best.pt`. The packed INT8 export is `weights/ink-color-rt-int8.pt`.

## Summary

| Model | Parameters | Precision | Weight Size | Validation PSNR |
|---|---:|---|---:|---:|
| ink-color | 724,994 | FP16 | 1.45 MB | 23.820 dB |
| **ink-color-rt** | **724,994** | **INT8 QAT** | **739 KB** | **23.890 dB** |

## Quickstart

For colorization alone, run the following from this repository.

```sh
python -m pip install -r requirements.txt
python colorize.py examples/eye-gray.png color.png
```

To reproduce the examples, clone [Ink-2](https://github.com/Adolfo-GM/ink-2) beside this repository. The optional `--ink-2` flag runs its upscaler after Ink-Color RT. You can also choose `2x` or supply another checkout with `--ink-2-dir /path/to/ink-2`.

```sh
git clone https://github.com/Adolfo-GM/ink-2.git ../ink-2
python colorize.py examples/eye-gray.png base.png --ink-2 4x --device cpu
python colorize.py examples/eye-gray.png gan.png --gan-color --ink-2 4x --device cpu
python colorize.py examples/eye-gray.png creative.png --edge-color-creative --ink-2 4x --device cpu
```

## Quantization-Aware Training

Use the FP16 checkpoint from a sibling [Ink-Color](https://github.com/Adolfo-GM/ink-color) checkout.

```sh
python train_qat.py --base ../ink-color/weights/ink-color-best.pt --data /path/to/images --steps 200 --batch 16
```

## License

Apache License 2.0. Copyright 2026 Adolfo GM. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
