# Kaipule Assets

This repository contains Kaipule robot models, motion data, and a small helper package `kaipule_assets` for local development and deployment tooling.

Robot Configurations
--------------------

### Kaipule Robot Models

| Configuration | Description | Available Formats |
|--------------|-------------|-------------------|
| Kaipule (30 joint motion format) | Full humanoid asset set with leg, waist, head, and arm joints represented in the motion CSV convention | URDF (`robots/kaipule/1230URDF.urdf`), XML (`robots/kaipule/1230URDF.xml`) |

Motion and Data Files
---------------------

- `motions/` contains retargeted motion data for Kaipule robots.

### Motion CSV Format

- Each row represents one frame of a trajectory.
- The first 7 columns are the generalized base pose: base position `x, y, z` and base orientation quaternion `x, y, z, w`.
- The remaining columns are joint positions (radians).

- Kaipule joint order (`kaipule_assets.motions.KAIPULE_JOINT_NAMES`):

```text
left_hip_roll,
left_hip_yaw,
left_hip_pitch,
left_knee_pitch,
left_ankle_pitch,
left_ankle_roll,
right_hip_roll,
right_hip_yaw,
right_hip_pitch,
right_knee_pitch,
right_ankle_pitch,
right_ankle_roll,
waist_roll,
waist_yaw,
head_yaw,
head_pitch,
left_shoulder_pitch,
left_shoulder_roll,
left_shoulder_yaw,
left_elbow_pitch,
left_elbow_yaw,
left_wrist_pitch,
left_wrist_yaw,
right_shoulder_pitch,
right_shoulder_roll,
right_shoulder_yaw,
right_elbow_pitch,
right_elbow_yaw,
right_wrist_pitch,
right_wrist_yaw
```

### Motion List

| File Name | Fps | Description |
|-----------|-----|-------------|
| kaipule_walk.csv | Unknown | Kaipule walking motion dataset |

Python installation and usage
-----------------------------

Install the package in editable (development) mode:

```bash
python3 -m pip install -e .
```
