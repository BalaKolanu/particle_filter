#!/usr/bin/env python3
"""
Live Before/After Benchmark for the Particle Filter node.
Resets the car to (0,0), runs Pure Pursuit for 15 seconds, and records:
- Process CPU % of particle_filter (from /proc/<pid>/stat)
- Process Memory RSS & Peak (from /proc/<pid>/status)
- CPU ms per localization update
- Localization Error (RMSE, Mean, P95 in cm, and Yaw error in deg) vs ground truth (/ego_racecar/odom)
"""

import os
import sys
import time
import math
import subprocess
import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseWithCovarianceStamped, PoseArray
from ackermann_msgs.msg import AckermannDriveStamped


def get_pf_pid():
    out = subprocess.check_output(
        ["pgrep", "-f", "/ws/install/particle_filter/lib/particle_filter/particle_filter"]
    ).decode().strip().splitlines()
    return int(out[-1])


def read_proc_cpu_ticks(pid):
    with open(f"/proc/{pid}/stat", "r") as f:
        fields = f.read().split()
    utime = int(fields[13])
    stime = int(fields[14])
    clk_tck = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
    return (utime + stime) / float(clk_tck)


def read_proc_mem_mb(pid):
    rss_kb = 0
    peak_kb = 0
    with open(f"/proc/{pid}/status", "r") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                rss_kb = int(line.split()[1])
            elif line.startswith("VmHWM:"):
                peak_kb = int(line.split()[1])
    return rss_kb / 1024.0, peak_kb / 1024.0


def quat_to_yaw(q):
    t3 = +2.0 * (q.w * q.z + q.x * q.y)
    t4 = +1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(t3, t4)


class LiveBenchmark(Node):
    def __init__(self):
        super().__init__("live_benchmark")
        self.gt_pose = None
        self.latest_pf_pose = None
        self.pos_errors = []
        self.yaw_errors = []
        self.cloud_stds = []
        self.cone_max_spreads = []
        self.cone_p95_spreads = []
        self.pf_updates = 0
        self.recording = False

        self.reset_pub = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
        self.drive_pub = self.create_publisher(AckermannDriveStamped, "/drive", 10)
        self.gt_sub = self.create_subscription(Odometry, "/ego_racecar/odom", self.gt_cb, 10)
        self.pf_sub = self.create_subscription(Odometry, "/pf/pose/odom", self.pf_cb, 10)
        self.viz_sub = self.create_subscription(PoseArray, "/pf/viz/particles", self.viz_cb, 10)

    def gt_cb(self, msg):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        yaw = quat_to_yaw(msg.pose.pose.orientation)
        self.gt_pose = (x, y, yaw)

    def pf_cb(self, msg):
        if not self.recording or self.gt_pose is None:
            return
        self.pf_updates += 1
        px = msg.pose.pose.position.x
        py = msg.pose.pose.position.y
        pyaw = quat_to_yaw(msg.pose.pose.orientation)
        self.latest_pf_pose = (px, py, pyaw)

        var_x = max(0.0, msg.pose.covariance[0])
        var_y = max(0.0, msg.pose.covariance[4])
        self.cloud_stds.append(math.sqrt(var_x + var_y))

        gx, gy, gyaw = self.gt_pose
        err_pos = math.hypot(px - gx, py - gy)
        err_yaw = abs(math.atan2(math.sin(pyaw - gyaw), math.cos(pyaw - gyaw)))
        self.pos_errors.append(err_pos)
        self.yaw_errors.append(math.degrees(err_yaw))

    def viz_cb(self, msg):
        if not self.recording or len(msg.poses) < 2:
            return
        xs = np.array([p.position.x for p in msg.poses])
        ys = np.array([p.position.y for p in msg.poses])
        cx = np.mean(xs)
        cy = np.mean(ys)
        dists = np.hypot(xs - cx, ys - cy)
        # Full cone diameter / spread (~2 * max radius from centroid)
        self.cone_max_spreads.append(float(np.max(dists) * 2.0))
        self.cone_p95_spreads.append(float(np.percentile(dists, 95) * 2.0))

    def reset_car(self):
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = "map"
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.pose.position.x = 0.0
        msg.pose.pose.position.y = 0.0
        msg.pose.pose.orientation.z = 0.443
        msg.pose.pose.orientation.w = 0.896
        for _ in range(5):
            self.reset_pub.publish(msg)
            rclpy.spin_once(self, timeout_sec=0.05)


def run_benchmark(duration=15.0):
    rclpy.init()
    node = LiveBenchmark()

    # Wait 1.5s for DDS publisher/subscriber matching
    t0 = time.time()
    while time.time() - t0 < 1.5:
        rclpy.spin_once(node, timeout_sec=0.05)

    stop_msg = AckermannDriveStamped()
    stop_msg.drive.speed = 0.0
    for _ in range(5):
        node.drive_pub.publish(stop_msg)
        rclpy.spin_once(node, timeout_sec=0.05)

    node.reset_car()
    t0 = time.time()
    while time.time() - t0 < 1.0:
        rclpy.spin_once(node, timeout_sec=0.05)

    pf_pid = get_pf_pid()

    # Start Pure Pursuit in background with its own process group
    pp_proc = subprocess.Popen(
        ["/ws/install/particle_filter/lib/particle_filter/pure_pursuit"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # Warm up 1s for Pure Pursuit to start driving
    t_warm = time.time()
    while time.time() - t_warm < 1.0:
        rclpy.spin_once(node, timeout_sec=0.02)

    # Start measurement window
    node.recording = True
    t_start = time.time()
    cpu_start = read_proc_cpu_ticks(pf_pid)
    rss_samples = []

    while time.time() - t_start < duration:
        rclpy.spin_once(node, timeout_sec=0.02)
        rss_mb, peak_mb = read_proc_mem_mb(pf_pid)
        rss_samples.append(rss_mb)

    t_elapsed = time.time() - t_start
    cpu_elapsed = read_proc_cpu_ticks(pf_pid) - cpu_start
    _, peak_mb = read_proc_mem_mb(pf_pid)
    node.recording = False

    # Stop Pure Pursuit and brake car
    pp_proc.terminate()
    try:
        pp_proc.wait(timeout=2.0)
    except Exception:
        pp_proc.kill()

    stop_msg = AckermannDriveStamped()
    stop_msg.drive.speed = 0.0
    for _ in range(5):
        node.drive_pub.publish(stop_msg)
        time.sleep(0.05)

    pos_err_cm = np.array(node.pos_errors) * 100.0
    yaw_err_deg = np.array(node.yaw_errors)
    cpu_pct = (cpu_elapsed / t_elapsed) * 100.0
    hz = node.pf_updates / t_elapsed
    cpu_ms_per_iter = (cpu_elapsed * 1000.0) / max(1, node.pf_updates)

    print("=== BENCHMARK RESULTS ===")
    print(f"Duration (s):              {t_elapsed:.2f}")
    print(f"Total PF Updates:          {node.pf_updates}")
    print(f"Update Rate (Hz):          {hz:.2f}")
    print(f"PF Process CPU (%):        {cpu_pct:.2f}%")
    print(f"PF CPU Time Total (s):     {cpu_elapsed:.3f} s")
    print(f"CPU Time per Update (ms):  {cpu_ms_per_iter:.2f} ms")
    print(f"PF Memory RSS (MB):        {np.mean(rss_samples):.2f} MB (Peak: {peak_mb:.2f} MB)")
    print(f"Position RMSE (cm):        {np.sqrt(np.mean(pos_err_cm**2)):.2f} cm")
    print(f"Position Mean Error (cm):  {np.mean(pos_err_cm):.2f} cm")
    print(f"Position P95 Error (cm):   {np.percentile(pos_err_cm, 95):.2f} cm")
    print(f"Yaw Mean Error (deg):      {np.mean(yaw_err_deg):.2f} deg")
    if len(node.cloud_stds) > 0:
        stds_cm = np.array(node.cloud_stds) * 100.0
        print(f"Cloud StdDev Sigma (cm):   {np.mean(stds_cm):.2f} cm (P95: {np.percentile(stds_cm, 95):.2f} cm)")
    if len(node.cone_max_spreads) > 0:
        max_sp_cm = np.array(node.cone_max_spreads) * 100.0
        p95_sp_cm = np.array(node.cone_p95_spreads) * 100.0
        print(f"Particle Cone P95 Span:    {np.mean(p95_sp_cm):.2f} cm ({np.mean(p95_sp_cm)/30.48:.2f} ft)")
        print(f"Particle Cone Max Span:    {np.mean(max_sp_cm):.2f} cm (Peak: {np.max(max_sp_cm):.2f} cm / {np.max(max_sp_cm)/30.48:.2f} ft)")

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    run_benchmark(15.0)
