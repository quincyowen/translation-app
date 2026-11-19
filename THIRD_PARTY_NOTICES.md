# Third-party notices

Service Translator includes or downloads the following third-party components. Their licences
apply to those components only.

## NVIDIA Parakeet TDT 0.6B v3 (speech recognition model)

- Original model: <https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3> by NVIDIA.
- Used two ways: the MLX conversion `mlx-community/parakeet-tdt-0.6b-v3` (`--asr mlx`, default) and the
  Core ML conversion `FluidInference/parakeet-tdt-0.6b-v3-coreml` (`--asr coreml`).
- Licence: Creative Commons Attribution 4.0 International (CC-BY-4.0),
  <https://creativecommons.org/licenses/by/4.0/>. Commercial use is allowed with attribution.
- Attribution: "Speech recognition uses NVIDIA Parakeet TDT 0.6B v3, licensed under CC-BY-4.0.
  Converted for Apple devices by FluidInference (Core ML) and the mlx-community (MLX)."
- The converted weights are used unmodified.

## FluidAudio (Core ML / Neural Engine inference library), version 0.18.3

- <https://github.com/FluidInference/FluidAudio>, Copyright FluidInference.
- Licence: Apache License 2.0, <https://www.apache.org/licenses/LICENSE-2.0>.
- Used by the helper in `native/stasr` (fetched by Swift Package Manager at build time, not modified).
  FluidAudio links NemoTextProcessing (<https://github.com/FluidInference/text-processing-rs>),
  also Apache License 2.0.
- When the helper binary is distributed, include a copy of the Apache 2.0 licence text and FluidAudio's
  NOTICE file (if any) with it.

## parakeet-mlx

- <https://github.com/senstella/parakeet-mlx>, Apache License 2.0 (Python dependency for `--asr mlx`).
