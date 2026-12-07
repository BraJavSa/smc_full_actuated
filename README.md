# Super-Twisting SMC — PlaDyPos (`usv5`) following a BlueROV2

Omnidirectional PlaDyPos (4 thrusters in X configuration) tracking the surface projection of the pose $(x, y, \psi)$
of a BlueROV2 with a super-twisting sliding mode controller, one surface per degree of freedom in the body frame.

## Files

| File | Purpose |
| --- | --- |
| `model_params.json` | Identified 3-DOF Fossen model of PlaDyPos (`m11`, `m22`, `m33`, `Xu`, `Xuu`, `Yv`, `Yvv`, `Nr`, `Nrr`). |
| `thrusters_config.json` | Thrust model f = k+- mu\|mu\| and positions/orientations of the 4 thrusters. |
| `tools/sta_sim.py` | Simulation of the super-twisting controller (trajectories `T1..T3`, disturbances `D1..D3`) → `results/*.csv`. |
| `tools/sta_lmi.py` | Feasibility of the LMI of the stability analysis for given `k1`, `k2`, `L`. |
| `tools/plot_sim.py` | Paper figures → `paper_overleaf/images/{traj_paths,traj_errors,disturbance}.pdf`. |
| `tools/plot_identification.py` | Validation figure of the model → `paper_overleaf/images/validation.pdf` (from `pladypos/model_identification/validation_best60.csv`). |
| `tools/render_gif.py` | Animated GIF of each run (map, errors, thruster forces) → `results/gifs/*.gif`. |
| `tools/paper_style.py` | Common style of the figures. |
| `ros/smc_controller.py` | ROS 2 node that runs on the boat. |
| `paper_overleaf/` | Clone of the Overleaf project of the paper (own git remote). |

`model_params.json` and `thrusters_config.json` are copies of `pladypos/config/` (the model comes from
`pladypos/model_identification/`). If the model changes, copy them again.

## Simulations

```bash
cd /home/brayan/ros2_ws/src/smc_full_actuated
pip install -r requirements.txt
python3 tools/sta_sim.py        # runs the six scenarios
python3 tools/plot_sim.py       # paper figures
python3 tools/plot_identification.py   # model validation figure
python3 tools/render_gif.py     # GIFs (or: python3 tools/render_gif.py dist_D1)
```

## ROS 2 (USV)

`ros/smc_controller.py` uses the base nodes of the `pladypos` package (sensors, fusion, serial bridge) and reads the
model and the thrusters from `pladypos/config/`. With the `pladypos` core system running:

```bash
colcon build --packages-select pladypos smc_full_actuated && source install/setup.bash
ros2 launch smc_full_actuated smc_8.launch.py              # figure eight
ros2 launch smc_full_actuated smc_clover.launch.py         # clover
ros2 launch smc_full_actuated smc_spiral.launch.py         # spiral
```
