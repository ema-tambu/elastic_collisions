
## About

A lightweight and fast C++ collision solver. Not yet parallelized.

Evolves a system of 2D disks in a plane (2D pool) **with friction**!

Once compiled, set up the table dimension, the number and initial position of disks and kick one disk to evolve the system.

**warning**
From a physical point of view, if three disks A-B-C collide at the same time instant (tolerance 1e-12 sec, very rare), the engine will resolve first A-B and then B-C, so it's deterministic but not physically sound.

## Compilation instructions
```bash
rm -rf build
mkdir build
cd build
cmake ..
make
```
This created the file `billiard_sim.cpython-312-x86_64-linux-gnu.so` in the `build` directory.

## Run a simulation
The `main.py` file is connected to the `C++` backend with `pybind11`.
From the file `main.py` set up and launch any simulationn you want.
There are some tests (examples) to get you started.

The python interface generates also a gif with the output of the simulations.
Each frame of the gif is be the next collision that happens in time.
Gif has a speed of 2FPS.

## TODOs:
- finish testing properly (different masses, many disks)
- setup 2 players game (python)