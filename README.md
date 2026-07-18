## Elastic Collision Engine

Event-driven 2D physics engine for simulating elastic collisions with friction. 

The engine uses an exact root-solving methodology (via Eigen) rather than discrete time-stepping. 
It finds the minimum time to the next collision event (disk-disk or disk-wall) and forwards the system in time to the next collision, ensuring machine-precision energy conservation and trajectory tracking.

- `C++` backend for the physics engine
- Python postprocessing for `.gif` visualization

<!-- ![Demo](examples/game_1_simulation.gif)
![Demo](examples/game_4_simulation.gif)
![Demo](examples/game_3_simulation.gif)
![Demo](examples/game_2_simulation.gif) -->

<img src="examples/game_1_simulation.gif" alt="Demo GIF" width="50%">
<img src="examples/game_4_simulation.gif" alt="Demo GIF" width="50%">
<img src="examples/game_3_simulation.gif" alt="Demo GIF" width="50%">
<img src="examples/game_2_simulation.gif" alt="Demo GIF" width="50%">

## Project Structure

*   `src/` & `include/`: contain header-only physics engine and config parser.
*   `external/`: link to Eigen library.
*   `scripts/`: Python post-processing tool for visualization.
*   `examples/`: Sample `.ini` configuration input files.

## Installation \& First Run
```bash
pip install -r scripts/requirements.txt
```

Build, compilation, execute and postprocessing commandsare in `run.sh`.

Pass a `.ini` configuration file as the only argument.

```bash
# Make the script executable
chmod +x run_pipeline.sh

# Compile, Run & Postprocess
./run_pipeline.sh examples/game_1.ini
```