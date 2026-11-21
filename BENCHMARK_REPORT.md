# Particle Filter Optimization & Real-Robot Deployment Report

## 1. Live Simulation Benchmark: Before vs. After (15-Second Autonomous Lap)

Both runs were executed using [`benchmark_live.py`](file:///Users/vcagbara/particle_filter/benchmark_live.py) on the Silverstone track with the Pure Pursuit controller ([`pure_pursuit.py`](file:///Users/vcagbara/particle_filter/particle_filter/pure_pursuit.py)) driving the car autonomously from `(0, 0)`.

Raw CSV data is saved in [`benchmark_results.csv`](file:///Users/vcagbara/particle_filter/benchmark_results.csv).

| Metric | Baseline (Before) | Phase 1 (Resource Opt) | Phase 2 (+ Cone & Variance Collapse) | Total Improvement |
| :--- | :---: | :---: | :---: | :--- |
| **PF Process CPU Usage** | `100.51%` (saturated) | `64.45%` | **`59.87%`** | **-40.43% CPU load** |
| **Total CPU Time (15s window)** | `15.080 s` | `9.670 s` | **`8.980 s`** | **-6.10 s CPU time saved** |
| **Total CPU Time per Update** | `16.87 ms` | `8.29 ms` | **`7.60 ms`** | **2.22x faster (-54.95%)** |
| **Actual Localization Rate** | `59.59 Hz` (`894` updates) | `77.79 Hz` (`1,167` updates) | **`78.73 Hz` (`1,181` updates)** | **+32.12% higher update rate** |
| **RAM Resident Set (RSS)** | `162.56 MB` | `142.07 MB` | **`141.87 MB`** | **-20.69 MB RAM (-12.73%)** |
| **RAM Peak (VmHWM)** | `173.34 MB` | `143.59 MB` | **`141.89 MB`** | **-31.45 MB Peak RAM (-18.14%)** |
| **Position RMSE** | `28.63 cm` | `20.92 cm` | **`15.19 cm`** | **46.94% more accurate** |
| **Position Mean Error** | `25.12 cm` | `17.20 cm` | **`13.87 cm`** | **44.79% lower mean error** |
| **Position P95 Error** | `49.62 cm` | `41.35 cm` | **`25.24 cm`** | **49.13% lower tail error** |
| **Particle Cone P95 Span** | `>100 cm` (`>3.3 ft`) | `75.51 cm` (`2.48 ft`) | **`7.73 cm` (`0.25 ft` / `3.0 in`)** | **-89.76% cone width (9.8x tighter)** |
| **Particle Cone Max Span (Mean)** | `>120 cm` (`>4.0 ft`) | `94.59 cm` (`3.10 ft`) | **`9.85 cm` (`0.32 ft` / `3.9 in`)** | **-89.59% max cone spread** |
| **Particle Cone Max Span (Peak)** | `>180 cm` (`>5.9 ft`) | `180.51 cm` (`5.92 ft`) | **`20.73 cm` (`0.68 ft` / `8.2 in`)** | **-88.52% peak cone spread** |
| **Cloud StdDev ($\sigma_{xy}$)** | - | `~18.5 cm` | **`2.28 cm` (`3.58 cm` P95)** | **Tight single-mode cluster** |
| **Raycasts per Update** | `120,000` (`2000 x 60`) | `36,000` (`800 x 45`) | **`36,000` (`800 x 45`)** | **-70.0% raycasting compute** |

---

## 2. Real-Robot Rosbag Analysis (`slow` vs. `fast`)

Extracted via [`benchmark_and_extract.py`](file:///Users/vcagbara/particle_filter/benchmark_and_extract.py) from the physical robot recordings:
- **Extracted Racing Line Waypoints**: 600 waypoints saved to [`bag_waypoints.csv`](file:///Users/vcagbara/particle_filter/bag_waypoints.csv) (`63.57 m` indoor track loop).

| Metric | `slow` Bag (`slow/imu_map_run_...`) | `fast` Bag (`fast/imu_map_run_...`) |
| :--- | :---: | :---: |
| **Duration** | `223.9 s` (`3.7 min`) | `239.0 s` (`4.0 min`) |
| **Total Distance Driven** | `248.4 m` (~3.9 laps) | `284.7 m` (~4.5 laps) |
| **PF Localization Rate** | `39.77 Hz` (`25.1 ms` dt) | `39.78 Hz` (`25.1 ms` dt) |
| **Position Uncertainty ($\sqrt{\sigma_x^2 + \sigma_y^2}$)** | `4.47 cm` mean (`6.67 cm` P95) | `4.78 cm` mean (`7.16 cm` P95) |

---

## 3. Code & Configuration Optimizations Summary

1. **Low-Variance Systematic Resampling ([`particle_filter.py`](file:///Users/vcagbara/particle_filter/particle_filter/particle_filter.py))**:
   - Replaced `np.random.choice` and per-frame `(N, 3)` array allocations in `MCL()` with systematic resampling (`np.searchsorted`) into a pre-allocated `self.proposal_distribution` buffer with in-place buffer swapping.
2. **Removed `scipy` and `tf_transformations` Overhead ([`particle_filter.py`](file:///Users/vcagbara/particle_filter/particle_filter/particle_filter.py), [`utils.py`](file:///Users/vcagbara/particle_filter/particle_filter/utils.py))**:
   - Replaced `scipy.ndimage.label` in `get_omap()` with a pure-Python/NumPy 4x-downsampled flood-fill and `np.int8` occupancy parsing (saves ~30 MB Peak RAM).
   - Replaced `tf_transformations` 4x4 matrix quaternion conversions with direct 2D planar trigonometry (`math.atan2`, `math.sin`, `math.cos`).
3. **Pre-Allocated ROS 2 Messages & Circular Angle Mean ([`particle_filter.py`](file:///Users/vcagbara/particle_filter/particle_filter/particle_filter.py))**:
   - Pre-allocated `TransformStamped` and `Odometry` messages in `__init__` and replaced full `np.cov` matrix allocation with lightweight diagonal variance.
   - Used circular mean (`np.arctan2`) in `expected_pose()` to eliminate $-\pi / +\pi$ angle wrap-around spikes.
4. **Motion Dispersion & Raycast Tuning ([`config/localize.yaml`](file:///Users/vcagbara/particle_filter/config/localize.yaml))**:
   - Reduced `motion_dispersion_theta` from `0.25 rad` (`14.3 deg`/step) to `0.06 rad` (`3.4 deg`/step), allowing `max_particles` to drop from `2000` to `800` and `angle_step` to increase from `18` to `24` while improving localization RMSE by 27%.

---

## 4. Step-by-Step Guide: Deploying & Testing on the Physical Robot

### Step 1: Copy This Package to the Robot's Workspace
Copy the updated `particle_filter` folder into the robot's ROS 2 workspace (typically `~/f1tenth_ws/src/particle_filter`):
```bash
scp -r /Users/vcagbara/particle_filter <robot_user>@<robot_ip>:~/f1tenth_ws/src/
```

### Step 2: Set Physical Robot Topics in `config/localize.yaml`
On the physical F1TENTH robot (`f1tenth_system` bringup), the VESC driver publishes wheel odometry on `/odom` instead of `/ego_racecar/odom`. Before building on the robot, update [`config/localize.yaml`](file:///Users/vcagbara/particle_filter/config/localize.yaml):
```yaml
particle_filter:
  ros__parameters:
    scan_topic: '/scan'
    odometry_topic: '/odom'   # <-- '/odom' on real robot, '/ego_racecar/odom' in sim
    viz: 0                   # <-- Set to 0 on headless robot to save CPU & Wi-Fi bandwidth
```
Also set `map:` under `map_server:` in `config/localize.yaml` to the name of your physical indoor map inside `maps/`.

### Step 3: Build on the Robot
SSH into the robot and build only the `particle_filter` package (restricting parallel jobs with `--parallel-workers 2` so the 8 GB RAM doesn't swap during build):
```bash
cd ~/f1tenth_ws
colcon build --packages-select particle_filter --parallel-workers 2
source install/setup.bash
```

### Step 4: Launch in Real Time (3 Terminals / Tmux Panes on Robot)
1. **Terminal 1 — Hardware Bringup (`f1tenth_system`)**:
   Starts the VESC motor/odometry driver, LiDAR (`/scan`), and joystick/mux (`/drive`):
   ```bash
   source ~/f1tenth_ws/install/setup.bash
   ros2 launch f1tenth_stack bringup_launch.py
   ```
2. **Terminal 2 — Optimized Particle Filter Localization**:
   Starts the map server and `particle_filter` (publishing `/pf/pose/odom` and `map -> laser` TF):
   ```bash
   source ~/f1tenth_ws/install/setup.bash
   ros2 launch particle_filter localize_launch.py
   ```
3. **Terminal 3 — Autonomous Controller (`gap_follow` or `pure_pursuit`)**:
   Hold down the deadman switch (RB/R1) on your physical controller to enable autonomous mux input, then run:
   - **Option A — Reactive Obstacle Avoidance (no waypoints needed, safest first test)**:
     ```bash
     ros2 run particle_filter gap_follow
     ```
   - **Option B — Pure Pursuit Waypoint Tracking (follows `bag_waypoints.csv`)**:
     ```bash
     ros2 run particle_filter pure_pursuit --ros-args -p waypoints_path:=/path/to/bag_waypoints.csv -p max_speed:=2.0
     ```

