#!/usr/bin/env python3
"""
Reactive Follow-the-Gap autonomous driving node for F1TENTH / RACECAR.
Subscribes to /scan, detects open driving corridors, and publishes to /drive.
"""

import math
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from ackermann_msgs.msg import AckermannDriveStamped


class ReactiveFollowGap(Node):
    def __init__(self):
        super().__init__('reactive_follow_gap')

        # Topics
        self.scan_sub = self.create_subscription(
            LaserScan,
            '/scan',
            self.lidar_callback,
            10
        )
        self.drive_pub = self.create_publisher(
            AckermannDriveStamped,
            '/drive',
            10
        )

        # Configuration parameters
        self.fov_deg = 70.0               # Half-FOV in degrees (+/- 70 deg forward)
        self.bubble_radius = 0.45         # Bubble radius around closest obstacle (meters)
        self.max_lidar_range = 8.0        # Max range to consider (meters)
        self.safety_threshold = 1.0       # Threshold to consider as "free" space (meters)
        self.max_speed = 3.0              # Max speed on straightaways (m/s)
        self.medium_speed = 2.0           # Medium turn speed (m/s)
        self.corner_speed = 1.2           # Sharp turn speed (m/s)
        self.max_steering_angle = 0.38    # Steering limit (~22 degrees)

        self.get_logger().info('Reactive Follow-the-Gap autonomous driver started!')

    def preprocess_lidar(self, ranges, angle_min, angle_inc):
        """
        1. Crop to forward FOV (+/- fov_deg).
        2. Replace NaNs, Infs, and cap ranges to max_lidar_range.
        3. Smooth with a simple 5-point moving average filter.
        """
        fov_rad = math.radians(self.fov_deg)
        start_idx = max(0, int((-fov_rad - angle_min) / angle_inc))
        end_idx = min(len(ranges) - 1, int((fov_rad - angle_min) / angle_inc))

        cropped = np.array(ranges[start_idx:end_idx + 1], dtype=np.float32)
        # Handle nan/inf
        cropped = np.nan_to_num(cropped, nan=0.0, posinf=self.max_lidar_range, neginf=0.0)
        cropped[cropped > self.max_lidar_range] = self.max_lidar_range

        # Moving average filter (window = 5)
        kernel_size = 5
        kernel = np.ones(kernel_size) / kernel_size
        smoothed = np.convolve(cropped, kernel, mode='same')

        return smoothed, start_idx, end_idx

    def get_closest_point(self, proc_ranges):
        """Returns the index and distance of the nearest obstacle."""
        valid_indices = np.where(proc_ranges > 0.1)[0]
        if len(valid_indices) == 0:
            return None, None
        min_idx = valid_indices[np.argmin(proc_ranges[valid_indices])]
        return min_idx, proc_ranges[min_idx]

    def set_safety_bubble(self, proc_ranges, min_idx, min_dist, angle_inc):
        """Zeroes out readings in a circle of radius bubble_radius around the closest obstacle."""
        if min_dist <= 0.05:
            radius_idx = 10
        else:
            # angle subtended by the bubble radius at distance min_dist
            half_angle = math.atan2(self.bubble_radius, min_dist)
            radius_idx = int(math.ceil(half_angle / angle_inc))

        start = max(0, min_idx - radius_idx)
        end = min(len(proc_ranges) - 1, min_idx + radius_idx)
        proc_ranges[start:end + 1] = 0.0

    def find_max_gap(self, free_space_ranges):
        """Returns the (start_idx, end_idx) of the largest contiguous non-zero gap."""
        is_free = free_space_ranges > self.safety_threshold
        if not np.any(is_free):
            # If all else fails, take anything > 0.4m
            is_free = free_space_ranges > 0.4
            if not np.any(is_free):
                return 0, len(free_space_ranges) - 1

        # Find contiguous stretches of True
        diff = np.diff(is_free.astype(int))
        starts = np.where(diff == 1)[0] + 1
        ends = np.where(diff == -1)[0]

        if is_free[0]:
            starts = np.insert(starts, 0, 0)
        if is_free[-1]:
            ends = np.append(ends, len(is_free) - 1)

        # Find widest gap
        lengths = ends - starts + 1
        if len(lengths) == 0:
            return 0, len(free_space_ranges) - 1

        best_gap_idx = np.argmax(lengths)
        return starts[best_gap_idx], ends[best_gap_idx]

    def find_best_point(self, start_idx, end_idx, cropped_ranges):
        """
        Picks the best steering target: a blend of the deepest beam
        and the center of the gap for maximum safety and smoothness.
        """
        gap_ranges = cropped_ranges[start_idx:end_idx + 1]
        deepest_idx_in_gap = np.argmax(gap_ranges)
        deepest_idx = start_idx + deepest_idx_in_gap
        center_idx = (start_idx + end_idx) // 2

        # 60% center of gap, 40% deepest point
        chosen_idx = int(round(0.6 * center_idx + 0.4 * deepest_idx))
        chosen_idx = max(start_idx, min(end_idx, chosen_idx))
        return chosen_idx

    def lidar_callback(self, scan_msg):
        # 1. Preprocess LiDAR scan
        proc_ranges, start_idx, end_idx = self.preprocess_lidar(
            scan_msg.ranges,
            scan_msg.angle_min,
            scan_msg.angle_increment
        )

        # 2. Find closest obstacle and draw safety bubble
        min_idx, min_dist = self.get_closest_point(proc_ranges)
        if min_idx is not None and min_dist < 2.0:
            self.set_safety_bubble(proc_ranges, min_idx, min_dist, scan_msg.angle_increment)

        # 3. Find widest non-obstacle gap
        gap_start, gap_end = self.find_max_gap(proc_ranges)

        # 4. Choose best point in the gap
        best_point_idx = self.find_best_point(gap_start, gap_end, proc_ranges)

        # 5. Convert chosen index to steering angle
        chosen_global_idx = start_idx + best_point_idx
        steering_angle = scan_msg.angle_min + chosen_global_idx * scan_msg.angle_increment
        steering_angle = np.clip(steering_angle, -self.max_steering_angle, self.max_steering_angle)

        # 6. Dynamic speed scaling based on steering angle
        abs_steering = abs(steering_angle)
        if abs_steering < 0.10:
            speed = self.max_speed
        elif abs_steering < 0.22:
            speed = self.medium_speed
        else:
            speed = self.corner_speed

        # 7. Publish drive command
        drive_msg = AckermannDriveStamped()
        drive_msg.header.stamp = self.get_clock().now().to_msg()
        drive_msg.header.frame_id = 'base_link'
        drive_msg.drive.steering_angle = float(steering_angle)
        drive_msg.drive.speed = float(speed)
        self.drive_pub.publish(drive_msg)


def main(args=None):
    rclpy.init(args=args)
    driver = ReactiveFollowGap()
    try:
        rclpy.spin(driver)
    except (KeyboardInterrupt, Exception):
        pass
    finally:
        if rclpy.ok():
            try:
                stop_msg = AckermannDriveStamped()
                stop_msg.drive.speed = 0.0
                driver.drive_pub.publish(stop_msg)
            except Exception:
                pass
            try:
                driver.destroy_node()
                rclpy.shutdown()
            except Exception:
                pass


if __name__ == '__main__':
    main()
