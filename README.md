# SlimmableNamDsp
Real-time C++ DSP for Slimmable NAMs

## How to use
To use the new architectures in this library, register them by building `_wavenet.cpp` in the project.
This will enable [NeuralAmpModelerCore's `get_dsp()` method](https://github.com/sdatkinson/NeuralAmpModelerCore/blob/main/NAM/get_dsp.h) to recognize the .nam files.

In order to implement funcitonality to slim the model, you will likely want to import `SlimmableWavenet.h` so that you can dynamically cast your NAMs and use the `SetSlimmableSize` method.
