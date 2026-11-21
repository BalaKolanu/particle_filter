# Particle Filter Optimization Documentation

This document describes the runtime CPU/RAM optimizations and stability fixes applied to the ROS 2 Monte Carlo Localization package, targeting an 8 GB embedded robot.

Files changed:
- [particle_filter.py](../particle_filter/particle_filter.py)
- [utils.py](../particle_filter/utils.py)
- [localize.yaml](../config/localize.yaml)

Benchmark data: [BENCHMARK_REPORT.md](../BENCHMARK_REPORT.md), [benchmark_results.csv](../benchmark_results.csv). Benchmark script: [benchmark_live.py](../benchmark_live.py).

---

## 1. Methodology

1. **Measure first.** `benchmark_live.py` resets the simulated car, runs Pure Pursuit for 15 s, and records PF process CPU % (`/proc/<pid>/stat`), RSS/peak RAM (`/proc/<pid>/status`), CPU ms per update, and localization error vs. ground truth (`/ego_racecar/odom`).
2. **Identify bottlenecks.** Baseline: 100.5% CPU (core saturated), 16.87 ms/update, 173 MB peak RAM.
3. **Change one class of cost at a time** (compute, allocation, dependencies, I/O), then re-run the identical benchmark.
4. **Accept a change only if accuracy does not regress.**

## 2. Changes

### 2.1 Reduced raycast workload (`config/localize.yaml`)
| Parameter | Before | After |
|---|---|---|
| `max_particles` | 2000 | 800 |
| `angle_step` | 18 (60 rays) | 24 (45 rays) |
| `max_viz_particles` | (default) | 30 |
| `motion_dispersion_x` | 0.05 | 0.03 |
| `motion_dispersion_y` | 0.025 | 0.015 |
| `motion_dispersion_theta` | 0.25 | 0.06 |

Raycasts per update fall from 120,000 to 36,000 (-70%). Tighter dispersion keeps the cloud concentrated, which is why fewer particles remain sufficient.

> Tuning note: these values suit the simulator. Re-validate on the real robot (wheel slip, real sensor noise); raise `motion_dispersion_*` or `max_particles` if tracking is lost.

### 2.2 Zero-allocation resampling (`MCL()`)
`np.random.choice` plus fancy indexing was replaced by low-variance systematic resampling (`np.cumsum` + `np.searchsorted`) written into a pre-allocated `self.proposal_distribution`, then buffer-swapped with `self.particles`. No per-frame particle matrix allocations.

### 2.3 Dependency and memory pruning
- `scipy.ndimage` removed. `get_omap()` uses a pure NumPy/Python BFS flood-fill on a 4x-downsampled grid.
- Map parsed as `np.int8`.
- The sensor-model table is released after upload to RangeLibc (`gc.collect()`).
- `tf_transformations` removed from the hot path.

### 2.4 Inlined planar math (`utils.py`, `publish_tf`)
`quaternion_to_angle` / `angle_to_quaternion` now use `math.atan2`, `sin`, `cos` for yaw-only rotations instead of 4x4 matrix helpers.

### 2.5 Pre-allocated messages and cheaper statistics
- `self.tf_msg` and `self.odom_msg` created once and mutated each frame.
- `expected_pose()` uses a circular mean for heading (no ±π wrap errors).
- Covariance: weighted diagonal variance (x, y), recomputed every 5th iteration, instead of `np.cov` each frame.
- `publish_scan` converts to a list once; visualization runs every 5th iteration using stride slicing.

### 2.6 Odometry decimation (`odomCB`)
Only every 3rd odometry message is processed (the first always initializes the pose). Motion deltas are computed between processed messages, so the motion model sees the full displacement.

## 3. Stability & Cone-Variance Collapse Fixes (Anti-Cascading / Multi-Modal Suppression)

To solve the real-world issue where the particle cloud fans out ~3–6 feet in a forward cone or splits into multiple secondary locations along symmetric corridors, four algorithmic constraints were added to [particle_filter.py](../particle_filter/particle_filter.py) and [localize.yaml](../config/localize.yaml):

1. **Distance- & Rotation-Proportional Odometry Dispersion (`motion_model()`)**:
   - Previously, fixed Gaussian noise (`MOTION_DISPERSION_X`, `Y`, `THETA`) was injected on every odometry callback regardless of how far the car moved (even when crawling or parked), causing the cloud to diffuse continuously into a 4-foot forward cone.
   - Dispersion now scales proportionally with the actual step displacement $d = \sqrt{\Delta x^2 + \Delta y^2}$ and step rotation $r = |\Delta\theta|$:
     $$\sigma_x = \text{clip}(0.12\,d + 0.01\,r,\; 0.002,\; \text{MOTION\_DISPERSION\_X})$$
     $$\sigma_y = \text{clip}(0.06\,d + 0.01\,r,\; 0.001,\; \text{MOTION\_DISPERSION\_Y})$$
     $$\sigma_\theta = \text{clip}(0.10\,d + 0.18\,r,\; 0.002,\; \text{MOTION\_DISPERSION\_THETA})$$
   - When the car is stationary ($d < 10^{-4}\text{ m}$ and $r < 10^{-4}\text{ rad}$), no artificial dispersion is added.
2. **Sharpened Sensor Likelihood Peak (`config/localize.yaml`)**:
   - Reduced `sigma_hit` from `8.0` grid cells (~2 ft per $\sigma$) to **`3.5`** grid cells, `squash_factor` from `2.2` to **`1.4`**, and `z_rand` from `0.12` to **`0.04`** (`z_hit: 0.88`).
   - This prevents distant cone tails and secondary false locations from surviving on a flat sensor likelihood floor.
3. **Vectorized Permissible-Region Mask & Spatial Cone-Gate Rejuvenation (`MCL()`)**:
   - On every MCL step, an $\mathcal{O}(N)$ vectorized grid lookup penalizes any particle that steps into a wall or outside `self.permissible_region` (`weight = 1e-12`).
   - During locked tracking, the dominant high-likelihood core `(core_x, core_y, core_theta)` is computed from all above-average-weight particles (`weight >= 1/N`). Any outlier particle or secondary cluster drifting $> 22\text{ cm}$ (`0.72 ft`) from the dominant core is immediately collapsed back into a tight local Gaussian (`3 cm` std) around the core mode.
4. **Dominant-Core Pose Extraction (`expected_pose()`)**:
   - Computes the output pose `/pf/pose/odom` over the high-likelihood core (`weight >= 1/N`) rather than averaging across low-weight tail outliers.
5. **Track-Interior Flood-Fill & Teleport Guards**:
   - `get_omap()` restricts valid particle space to the track interior connected to `(0, 0)`.
   - `initialize_particles_pose()` resets `last_pose` and `odometry_data` with a tighter initial spread (`0.06 m` position / `0.04 rad` heading), and `odomCB` ignores sudden jumps $> 1.0\text{ m}$.

## 4. Results (simulation, 15 s autonomous lap)
| Metric | Original Baseline | Phase 1 (Resource Opt) | Phase 2 (+ Cone/Variance Collapse) | Total Improvement |
|---|---|---|---|---|
| **Process CPU** | 100.51% | 64.45% | **59.87%** | **-40.4% CPU load** |
| **CPU per update** | 16.87 ms | 8.29 ms | **7.60 ms** | **2.22x faster** |
| **Update rate** | 59.6 Hz | 77.8 Hz | **78.7 Hz** | **+32.1% higher rate** |
| **RSS / Peak RAM** | 162.6 / 173.3 MB | 142.1 / 143.6 MB | **141.9 / 141.9 MB** | **-31.5 MB Peak RAM** |
| **Position RMSE** | 28.63 cm | 20.92 cm | **15.19 cm** | **46.9% more accurate** |
| **Position P95 Error** | 49.62 cm | 41.35 cm | **25.24 cm** | **49.1% lower tail error** |
| **Particle Cone P95 Span** | >100 cm (>3.3 ft) | 75.51 cm (2.48 ft) | **7.73 cm (0.25 ft)** | **-89.8% cone width (9.8x tighter)** |
| **Particle Cone Max Span (Mean / Peak)** | >120 cm (>4.0 ft) | 94.6 / 180.5 cm (3.1 / 5.9 ft) | **9.85 / 20.73 cm (0.32 / 0.68 ft)** | **-89.6% max cone spread** |
| **Cloud StdDev ($\sigma_{xy}$)** | - | ~18.5 cm | **2.28 cm (3.58 cm P95)** | **Tight single-mode cluster** |

Caveats: single run per configuration; simulator only. `/ego_racecar/odom` is the `base_link` frame while the PF reports the `laser` frame (27.5 cm ahead), so absolute error figures include that offset. Run repeated trials and on-robot tests before drawing firm conclusions. The covariance-every-5th-iteration and `publish_tf` pre-allocation changes were made after the benchmarked run and have not been re-benchmarked.

## 5. Reproducing
```bash
docker exec pf_sim bash -ic "cd /ws && colcon build --packages-select particle_filter"
docker exec pf_sim bash -ic "python3 /bags/benchmark_live.py"
```

## 6. Deploying to the robot
Set `odometry_topic: '/odom'`, `viz: 0`, and your map name in `localize.yaml`; build with `colcon build --packages-select particle_filter --parallel-workers 2`; launch with `ros2 launch particle_filter localize_launch.py`. Capture CPU/RAM alongside a rosbag with `pidstat -C particle_filter -u -r 1`, since bags don't record process stats.

