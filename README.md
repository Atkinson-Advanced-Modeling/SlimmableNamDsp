# SlimmableNamDsp

This repository contains the real-time playback code for the [Slimmable NAM paper](https://arxiv.org/abs/2511.07470). The paper used a research-only `SlimmableWaveNet` architecture identifier. Official Gateway releases do not support that identifier.

For playback of current slimmable models, use NeuralAmpModelerCore. The upstream format uses the `WaveNet` architecture and records slimming in its layer configuration. See the [example model](https://github.com/sdatkinson/NeuralAmpModelerCore/blob/main/example_models/slimmable_wavenet.nam) and the [C++ interface for adjusting model size](https://github.com/sdatkinson/NeuralAmpModelerCore/blob/main/NAM/slimmable.h).

## How to use
To use the new architectures in this library, register them by building `_wavenet.cpp` in the project.
This will enable [NeuralAmpModelerCore's `get_dsp()` method](https://github.com/sdatkinson/NeuralAmpModelerCore/blob/main/NAM/get_dsp.h) to recognize the .nam files.

In order to implement funcitonality to slim the model, you will likely want to import `SlimmableWavenet.h` so that you can dynamically cast your NAMs and use the `SetSlimmableSize` method.
