# Holepass v2 classic MuJoCo 3v3 deployment

This directory is a self-contained copy of the ROS 2 / MuJoCo deployment
workspace, placed beside the training code. It includes the Holepass v2 robot
description and meshes, the 3v3 STL map, the classic MuJoCo launcher, keyboard
teleoperation, and the exported `holepassleg-v2-4000-prog.onnx` policy
exported from `model_4000_prog.pt`.

From this directory, build the workspace once if it has not been built here:

```bash
./scripts/build.sh
```

Start the classic MuJoCo 3v3 map in one terminal:

```bash
./scripts/start_holepassleg_v2_sim4000_prog_classic_map.sh
```

Start keyboard teleoperation in a second terminal:

```bash
./scripts/start_holepassleg_v2_classic_map_keyboard.sh
```

Both launchers default to ROS domain `77`; set
`WHEELBIPE_CLASSIC_MAP_DOMAIN_ID` to the same alternate value in both
terminals if another simulation is using that domain. The simulator launcher
loads the bundled `holepassleg-v2-4000-prog.onnx` and the 3v3 map scene.
