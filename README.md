# Task 2 — Autonomous Exploration and Semantic Navigation

Task 2 explores a simulated house with TurtleBot3, builds a 2D occupancy map and a 3D object map, and accepts natural-language commands to navigate to mapped objects.

The project combines ROS 2, Gazebo, SLAM Toolbox, Nav2, and Explore Lite with a custom perception pipeline using YOLO-World, MobileSAM, and MobileCLIP. A Groq-backed command interface resolves requests such as `go to the chair near the table` into navigation goals.

## System overview

```text
Gazebo small_house + TurtleBot3
    ├── LiDAR ──> SLAM Toolbox ──> occupancy map
    │                                 │
    │                           Nav2 + Explore Lite
    │                                 │
    │                         autonomous exploration
    │
    └── RGB + depth + odometry + camera intrinsics
                │
          YOLO-World detection
                │
          MobileSAM segmentation
                │
          depth projection + coordinate transforms + DBSCAN
                │
          MobileCLIP embeddings + object association
                │
          semantic object map ──> json/final_map.json
                                         │
                 user command ──> llm.py ──> /goal_pose ──> Nav2
```

The occupancy map supports motion planning. The semantic map stores object identities, geometry, and candidate approach positions for language-based navigation.

See [approach.md](approach.md) for design rationale, threshold tradeoffs, the comparison with the reference paper, and code-review findings.

## Repository layout

All paths below are relative to `task_2/`.

| Path | Purpose |
| --- | --- |
| `turtlebot3_ws/src/` | ROS packages for TurtleBot3 simulation, navigation, and frontier exploration, including custom launch files and camera-equipped robot models. |
| `gazebo/worlds/small_house.world` | House environment configured for Gazebo Harmonic (`gz sim 8`). |
| `gazebo/models/` | Household assets used by the world. |
| `yolo_detection.py` | ROS perception node for detection, segmentation, depth projection, and semantic mapping. |
| `semantic_mapping/config.py` | Sensor topics, camera translation, model paths, detection classes, and box-merging thresholds. |
| `semantic_mapping/local_object.py` | Object geometry, observation history, and averaged embedding. |
| `semantic_mapping/tracker.py` | Associates observations with existing objects using class, centroid distance, and embedding similarity. |
| `semantic_mapping/map_manager.py` | Manages objects, merges duplicates, logs associations, and exports the map. |
| `llm.py` | Interactive language command parser and ROS navigation-goal publisher. |
| `weights/` | Local model checkpoints; `.pt` files are ignored by Git. |
| `json/` | Runtime output directory; create it before starting perception. JSON files are ignored by Git. |
| `problem_faces.md` | Development notes about synchronization and duplicate detections; some recorded thresholds differ from the current code. |

## Requirements and setup

The project targets Ubuntu 22.04, ROS 2 Humble, and Python 3.10. The custom simulator launch uses **Gazebo Harmonic and `ros_gz_sim` / `ros_gz_bridge`**.

Required ROS components include Nav2, SLAM Toolbox, RViz2, `cv_bridge`, `message_filters`, TF2, and `sensor_msgs_py`, together with the dependencies of the packages in `turtlebot3_ws/src/`. Build tools include `colcon` and `rosdep`.

The standalone Python scripts require PyTorch, Ultralytics, MobileSAM (`mobile_sam`), MobileCLIP (`mobileclip`), NumPy, OpenCV, Pillow, SciPy, scikit-learn, Open3D, and the Groq SDK (`groq`). Use an environment that can import the ROS 2 Python packages. Perception selects CUDA when available and otherwise runs on CPU; its OpenCV visualization requires a graphical session.

There is no dedicated dependency manifest for the custom scripts. The reference paper setup describes the implementation's dependencies, but does not cover every custom-script dependency. In particular, install MobileSAM and the Groq SDK separately. Obtain and install MobileCLIP before running perception.

### 1. Set the repository path

From the repository root:

```bash
export TASK2_ROOT="$PWD/task_2"
```

Repeat this step, or set `TASK2_ROOT` to the absolute Task 2 directory, in each new terminal.

Before building, update the absolute paths in:

- `task_2/turtlebot3_ws/src/turtlebot3_simulations/turtlebot3_gazebo/launch/small_house.launch.py`: the world path and both model resource paths.
- `task_2/semantic_mapping/config.py`: `clip_checkpoint`.

These currently point to `/home/deepak/InterIIT_practice/task_2/`. The YOLO and SAM checkpoint paths are relative to the working directory, so run the perception script from `task_2/`.

### 2. Prepare model checkpoints

Place these files in `task_2/weights/` and ensure the configuration points to them:

| File | Used by |
| --- | --- |
| `yolov8x-worldv2.pt` | YOLO-World object detector |
| `mobile_sam.pt` | MobileSAM, model type `vit_t` |
| `mobileclip_s2.pt` | MobileCLIP, model name `mobileclip_s2` |

These weights must be supplied separately on a fresh clone. Other checkpoints present locally are not used by the current custom pipeline.

### 3. Build the ROS workspace

With ROS 2 and a compatible Gazebo Harmonic bridge installed:

```bash
source /opt/ros/humble/setup.bash
cd "$TASK2_ROOT/turtlebot3_ws"
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
```

Before every runtime command, source ROS and this workspace, then select the TurtleBot3 Burger model:

```bash
source /opt/ros/humble/setup.bash
source "$TASK2_ROOT/turtlebot3_ws/install/setup.bash"
export TURTLEBOT3_MODEL=burger
```

For the existing installation on this machine, use `source "$TASK2_ROOT/install/setup.bash"` in fresh terminals instead of the nested workspace setup above. The nested install currently contains a broken `turtlebot3_autonomous_exploration` package link, which prevents Gazebo from launching; the Task 2 root install was used to verify the odometry fix.

## Run exploration and mapping

Use separate terminals for the following processes, with the environment above loaded in each.

### 1. Launch the house simulation

```bash
ros2 launch turtlebot3_gazebo small_house.launch.py
```

The launch starts `gz sim`, the robot state publisher, robot spawning, the ROS–Gazebo sensor/control bridges, and the Burger odometry filter (`ekf_filter_node`). The default spawn position is `x=-2.0`, `y=-0.5`.

### 2. Start SLAM and navigation

Start SLAM and Nav2 with the TurtleBot3 navigation launch:

```bash
ros2 launch turtlebot3_navigation2 navigation2.launch.py use_sim_time:=True slam:=True
```

The navigation launch also starts RViz2.

Wait for `/map` and the `map` → `odom` → robot TF chain before starting exploration.

For Burger, raw wheel measurements arrive on `/wheel/odom` and IMU measurements on `/imu`. The filter publishes `/odom` and the single `odom` → `base_footprint` transform. The small-house world must load `gz-sim-imu-system`; keep the world, Burger model, spawn launch, and navigation parameters together when saving these changes. The Burger SLAM parameters process scans during rotation in place. Restart Gazebo and SLAM after changing them, using a fresh map session. Some movement of `odom` relative to `map` is expected when SLAM corrects accumulated odometry error.

### 3. Start semantic perception

```bash
cd "$TASK2_ROOT"
mkdir -p json
python3 yolo_detection.py
```

The `yolo_node` synchronizes `/camera/image`, `/camera/depth_image`, and `/odom` with a 0.05-second tolerance. It also reads `/camera/camera_info` for intrinsics and `/global_costmap/costmap` for approach positions.

For each synchronized frame, it:

1. Detects configured object classes with YOLO-World, retaining detections with confidence at least **0.55**.
2. Merges overlapping boxes when their color histograms are sufficiently similar, then segments each box with MobileSAM.
3. Projects masked depth pixels into 3D, applies the configured camera extrinsics and synchronized odometry, and transforms into the configured global frame (`map` by default).
4. Adds the configured spawn offset and, when the TF lookup succeeds, keeps the largest DBSCAN point cluster.
5. Combines MobileCLIP image and class-text embeddings with weights **0.7 / 0.3**, then associates observations with mapped objects.

Association requires the same class, a centroid distance within **0.5 m**, and embedding cosine similarity of at least **0.7**. A timer merges duplicate objects every **5 seconds** using bounding-box gap and embedding similarity. Geometry accumulates across observations, while embeddings are averaged and normalized.

### 4. Start frontier exploration

```bash
ros2 launch turtlebot3_autonomous_exploration autonomous_exploration.launch.py use_sim_time:=true
```

Explore Lite uses the occupancy map to select frontier goals and sends them to Nav2. Its configuration is in `task_2/turtlebot3_ws/src/m-explore-ros2/explore/config/params.yaml`.

### 5. Save the maps

After exploration, stop Explore Lite before sending language navigation goals. Stop **only the perception script** with `Ctrl+C` to trigger a final duplicate merge and write `task_2/json/final_map.json`. Keep Gazebo and Nav2 running for the language interface.

The semantic map is saved on shutdown, not by the periodic merge timer. Exported objects must have at least **3 observations**. Each entry contains `object_id`, `class_name`, `points_count`, `observations`, `centroid`, `min_bound`, and `max_bound`, plus `safe_nav_goal` when costmap data is available. The JSON contains geometry summaries rather than the full point clouds or embeddings. Association logs are written to `json/tracking_logs.json` during processing.

Save the 2D occupancy map separately:

```bash
mkdir -p "$TASK2_ROOT/maps"
ros2 run nav2_map_server map_saver_cli \
  -f "$TASK2_ROOT/maps/small_house_map" \
  --ros-args -p use_sim_time:=true
```

This produces a map image and YAML metadata. For a later simulation session, load this saved occupancy map with localization and Nav2 instead of starting a new SLAM map, so semantic coordinates remain aligned.

## Run language-based navigation

Provide a Groq API key through the environment:

```bash
export GROQ_API_KEY="your_api_key"
cd "$TASK2_ROOT"
python3 llm.py
```

Alternatively, set `GROQ_API_KEY=your_api_key` in `task_2/.env`. The script reads that file at startup.

With `json/final_map.json` present, Gazebo and Nav2 running, and exploration stopped, enter commands such as:

```text
Command > go to the chair
Command > go to the chair near the table
Command > exit
```

Use classes that actually appear in the saved map. The interface displays the available classes at startup and reloads the map for each command.

`llm.py` uses the configured Groq model, `openai/gpt-oss-20b`, to parse an action, target class, and optional proximity reference. Local code filters mapped objects, treats `near` as a distance of at most **2 m**, and selects the candidate nearest to the robot when its map position is available. It publishes a `PoseStamped` on `/goal_pose`, preferring `safe_nav_goal` and falling back to the object centroid. The goal orientation faces the object.

The direct interface executes `navigate_to` commands only. Although the parser recognizes `traverse`, the interface does not send a goal for that action. Publishing a goal does not report navigation completion.

## Current limitations and troubleshooting

- **Paths and dependencies:** Absolute launch/checkpoint paths need adjustment outside the original machine. Model weights and runtime JSON outputs are excluded from Git. `json/` must exist before perception starts.
- **Coordinate alignment:** Perception manually adds `spawn_x=-2.0` and `spawn_y=-0.5`. Validate this offset against the actual SLAM frame before using exported goals. If the spawn changes, update the perception parameters too. On a failed `map` TF lookup, perception falls back to odometry plus the offset, which can produce misaligned observations.
- **Approach positions:** `safe_nav_goal` selects the free costmap cell nearest to an object's XY centroid. It does not verify reachability or an approach clearance. A centroid fallback can lie inside an obstacle.
- **Empty semantic map:** Confirm the camera topics and intrinsics are available, detections pass the confidence threshold, and objects receive at least three observations. Stop perception cleanly to export the map.
- **Language interface sends no goal:** Check the API key, model availability, saved object classes, `map` → `base_footprint` TF, and a Nav2 subscriber on `/goal_pose`.
- **Development notes:** `problem_faces.md` describes earlier experiments; the values and behavior documented here follow the current Python source.

## Included reference code

The custom mapper draws on ideas explored in the reference paper, including detection refinement, semantic embeddings, and object-observation updates. Its periodic duplicate-object merging is a local adaptation; the reference paper's main configuration avoids inter-object merging. The paper's dataset, ROS, and applications have their own configuration and setup. They are not launched by `yolo_detection.py` or `llm.py`.
