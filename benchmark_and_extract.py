#!/usr/bin/env python3
"""
Extracts waypoints from /global_path into waypoints.csv and 
analyzes the Particle Filter localization telemetry from both 'fast' and 'slow' runs.
"""

import os
import csv
import math
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def quaternion_to_euler(x, y, z, w):
    """Convert quaternion to euler yaw (radians)."""
    t3 = +2.0 * (w * z + x * y)
    t4 = +1.0 - 2.0 * (y * y + z * z)
    return math.atan2(t3, t4)


def extract_waypoints(bag_path, output_csv):
    reader = rosbag2_py.SequentialReader()
    storage_options = rosbag2_py.StorageOptions(uri=bag_path, storage_id='sqlite3')
    converter_options = rosbag2_py.ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr')
    reader.open(storage_options, converter_options)

    topic_types = reader.get_all_topics_and_types()
    type_map = {t.name: get_message(t.type) for t in topic_types if t.type != 'vesc_msgs/msg/VescImuStamped'}

    waypoints = []
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == '/global_path':
            msg = deserialize_message(data, type_map[topic])
            for p in msg.poses:
                pos = p.pose.position
                ori = p.pose.orientation
                yaw = quaternion_to_euler(ori.x, ori.y, ori.z, ori.w)
                waypoints.append([pos.x, pos.y, yaw, ori.x, ori.y, ori.z, ori.w])
            break

    if waypoints:
        with open(output_csv, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['x', 'y', 'yaw', 'qx', 'qy', 'qz', 'qw'])
            writer.writerows(waypoints)
        print(f"Extracted {len(waypoints)} waypoints to {output_csv}")
    return waypoints


def analyze_run(bag_path):
    reader = rosbag2_py.SequentialReader()
    storage_options = rosbag2_py.StorageOptions(uri=bag_path, storage_id='sqlite3')
    converter_options = rosbag2_py.ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr')
    reader.open(storage_options, converter_options)

    topic_types = reader.get_all_topics_and_types()
    type_map = {t.name: get_message(t.type) for t in topic_types if t.type != 'vesc_msgs/msg/VescImuStamped'}

    poses_x = []
    poses_y = []
    speeds = []
    var_x = []
    var_y = []
    var_theta = []
    timestamps = []

    while reader.has_next():
        topic, data, t = reader.read_next()
        if topic == '/pf/pose/odom':
            msg = deserialize_message(data, type_map[topic])
            poses_x.append(msg.pose.pose.position.x)
            poses_y.append(msg.pose.pose.position.y)
            speeds.append(msg.twist.twist.linear.x)
            cov = list(msg.pose.covariance)
            var_x.append(cov[0])       # var(x)
            var_y.append(cov[4])       # var(y)
            var_theta.append(cov[8])   # var(theta) or cov[35] depending on flattening
            timestamps.append(t * 1e-9)

    poses_x = np.array(poses_x)
    poses_y = np.array(poses_y)
    speeds = np.array(speeds)
    var_x = np.array(var_x)
    var_y = np.array(var_y)
    timestamps = np.array(timestamps)

    duration = timestamps[-1] - timestamps[0] if len(timestamps) > 1 else 0.0
    dx = np.diff(poses_x)
    dy = np.diff(poses_y)
    dist = np.sum(np.sqrt(dx*dx + dy*dy))

    std_x = np.sqrt(np.maximum(0, var_x))
    std_y = np.sqrt(np.maximum(0, var_y))
    pos_std = np.sqrt(std_x**2 + std_y**2)

    return {
        'count': len(poses_x),
        'duration_s': duration,
        'distance_m': dist,
        'avg_speed_mps': np.mean(speeds),
        'max_speed_mps': np.max(speeds),
        'mean_pos_uncertainty_cm': np.mean(pos_std) * 100.0,
        'max_pos_uncertainty_cm': np.max(pos_std) * 100.0,
        'p95_pos_uncertainty_cm': np.percentile(pos_std, 95) * 100.0,
        'min_x': np.min(poses_x),
        'max_x': np.max(poses_x),
        'min_y': np.min(poses_y),
        'max_y': np.max(poses_y),
    }


if __name__ == '__main__':
    extract_waypoints('/bags/fast', '/bags/waypoints.csv')
    print("\n--- ANALYZING SLOW RUN ---")
    slow_stats = analyze_run('/bags/slow')
    for k, v in slow_stats.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")

    print("\n--- ANALYZING FAST RUN ---")
    fast_stats = analyze_run('/bags/fast')
    for k, v in fast_stats.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")

