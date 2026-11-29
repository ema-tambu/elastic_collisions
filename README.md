<h1>
  <img src="scripts/repo_icon.png" width="60" align="absmiddle" style="margin-right: 10px;">
  Elastic Collision Engine
</h1>

Event-driven 2D physics engine for simulating elastic collisions with friction. 

The engine uses an exact root-solving methodology (via Eigen) rather than discrete time-stepping. 
It finds the minimum time to the next collision event (disk-disk or disk-wall) and forwards the system in time to the next collision, ensuring machine-precision energy conservation and trajectory tracking.

- `C++` backend for the physics engine
- Python postprocessing for `.gif` visualization
- Browser game on the same engine (compiled to WebAssembly)

### ▶ Play it online: **[elastic-collisions-game.web.app](https://elastic-collisions-game.web.app)**

Two-player disk football: take turns flicking your disks into the ball. First to 3 goals wins.

<img src="examples/game_1_simulation.gif" alt="Demo GIF" width="50%">
<img src="examples/game_4_simulation.gif" alt="Demo GIF" width="50%">
<img src="examples/game_3_simulation.gif" alt="Demo GIF" width="50%">
<img src="examples/game_2_simulation.gif" alt="Demo GIF" width="50%">

## Play it in the browser

`web/` contains a two-player disk football game: 5 disks per team plus a ball, two goals, first to 3 goals wins.
Players take turns. Click one of your disks, aim with the mouse (the arrow length sets the power), then click again to shoot.
The mouse can leave the pitch while aiming, so a disk next to a wall can still shoot at full power.
On touch screens, tap a disk, then drag to aim and lift to shoot. On a phone held upright the pitch is drawn vertically.
Collisions make sounds, synthesised in the browser: different ones for disk on disk, disk on wall and disk on post. Press M to mute.
A goal straight from the kick-off doesn't count: it's a foul, and the other team kicks off.
The Settings panel adjusts player disk size and mass, ball mass, friction and kick speed. A change starts a new match.
You can also play against an AI, as Red or Blue. Before each kick it tries a few hundred candidate kicks on a copy of the exact engine and keeps the best one; when nothing scores, it picks the kick that leaves you no open shot. Two small neural networks, trained by self-play reinforcement learning on the same engine (`rl/` on the `rl` branch), suggest the candidates and judge the positions. Everything runs in the browser (`web/ai.js`, weights in `web/ai/`). Matches against the AI use the default settings.

The same C++ engine, compiled to WebAssembly, solves each shot exactly, event by event.
Between two events every disk moves in a straight line with constant deceleration `mu*g`, so the browser evaluates the exact closed-form position at every frame. Nothing is time-stepped.
Goals are scored at the exact instant the ball is wholly over the line.
The pitch uses the engine's wall segments (side walls, goal nets) and fixed posts at the goal mouths.

```bash
# needs the Emscripten SDK on PATH (source emsdk_env.sh)
./build_web.sh                    # -> web/engine.js (wasm embedded)
python3 -m http.server -d web     # then open http://localhost:8000
firebase deploy --only hosting    # publish (config in firebase.json)
```

`web/engine.js` is committed, so the game runs without Emscripten. Rebuild it after changing the C++ engine.

## Tests

```bash
g++ -O2 -std=c++20 -Iinclude -Iexternal tests/stress_test.cpp -o stress
./stress 5000 1          # random shots on the game layout
./stress 3000 1 packed   # adversarial layout: touching rack, Newton's cradle, disk on a wall
./stress 5000 1 football # the game pitch: wall segments, goal nets, posts
```

The stress test fires random kicks and samples the exact trajectories between events. It checks that disks never overlap or penetrate a wall or post, that energy never increases, and that every shot comes to rest.

## Project Structure

*   `src/` & `include/`: contain header-only physics engine and config parser.
*   `external/`: link to Eigen library.
*   `scripts/`: Python post-processing tool for visualization.
*   `examples/`: Sample `.ini` configuration input files.
*   `web/`: browser game (`index.html`, `game.js`); `src/wasm_bindings.cpp` exposes the engine to JavaScript.
*   `tests/`: randomized stress test of the engine.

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