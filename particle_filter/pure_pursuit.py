#!/usr/bin/env python3
"""
Pure Pursuit Waypoint Tracking Controller for F1TENTH / RACECAR.
Subscribes to /pf/pose/odom (localized pose) and follows waypoints.csv, publishing to /drive.
"""

import os
import csv
import math
import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped, Point
from visualization_msgs.msg import Marker
from ackermann_msgs.msg import AckermannDriveStamped


class PurePursuit(Node):
    def __init__(self):
        super().__init__('pure_pursuit')

        # Parameters
        self.declare_parameter('waypoints_path', 'waypoints.csv')
        self.declare_parameter('lookahead_distance', 1.35)
        self.declare_parameter('max_speed', 3.2)
        self.declare_parameter('min_speed', 1.8)
        self.declare_parameter('wheelbase', 0.33)

        self.lookahead = self.get_parameter('lookahead_distance').value
        self.max_speed = self.get_parameter('max_speed').value
        self.min_speed = self.get_parameter('min_speed').value
        self.wheelbase = self.get_parameter('wheelbase').value
        self.max_steering_angle = 0.36
        self.current_speed = 2.0

        # Load waypoints
        csv_file = self.get_parameter('waypoints_path').value
        self.waypoints = self.load_waypoints(csv_file)
        self.get_logger().info(f'Loaded {len(self.waypoints)} waypoints from {csv_file}')

        # Publishers & Subscribers
        self.odom_sub = self.create_subscription(
            Odometry,
            '/pf/pose/odom',
            self.odom_callback,
            10
        )
        self.drive_pub = self.create_publisher(
            AckermannDriveStamped,
            '/drive',
            10
        )
        self.target_pub = self.create_publisher(
            Marker,
            '/pure_pursuit/viz/target',
            10
        )
        self.path_pub = self.create_publisher(
            Path,
            '/pure_pursuit/viz/path',
            1
        )

        # Publish global path once for visualization
        self.publish_path()
        self.path_timer = self.create_timer(2.0, self.publish_path)
        self.get_logger().info('Pure Pursuit controller initialized and ready!')

    def load_waypoints(self, csv_file):
        points = []
        if not os.path.exists(csv_file):
            alt_path = os.path.join('/ws/src/particle_filter', csv_file)
            if os.path.exists(alt_path):
                csv_file = alt_path
            elif os.path.exists('/bags/waypoints.csv'):
                csv_file = '/bags/waypoints.csv'

        with open(csv_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                points.append((float(row['x']), float(row['y'])))
        return np.array(points)

    def publish_path(self):
        msg = Path()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        for pt in self.waypoints:
            p = PoseStamped()
            p.header.frame_id = 'map'
            p.pose.position.x = pt[0]
            p.pose.position.y = pt[1]
            msg.poses.append(p)
        self.path_pub.publish(msg)

    def quaternion_to_yaw(self, q):
        t3 = +2.0 * (q.w * q.z + q.x * q.y)
        t4 = +1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(t3, t4)

    def odom_callback(self, msg):
        if len(self.waypoints) == 0:
            return

        car_x = msg.pose.pose.position.x
        car_y = msg.pose.pose.position.y
        yaw = self.quaternion_to_yaw(msg.pose.pose.orientation)

        # 1. Find the closest waypoint to current position
        dists = np.hypot(self.waypoints[:, 0] - car_x, self.waypoints[:, 1] - car_y)
        closest_idx = np.argmin(dists)

        # 2. Velocity-adaptive lookahead distance (prevents steering wobble & corner braking)
        dynamic_lookahead = max(1.0, min(2.0, 0.75 + 0.32 * self.current_speed))
        target_idx = (closest_idx + 5) % len(self.waypoints)
        num_pts = len(self.waypoints)
        for i in range(1, num_pts // 2):
            idx = (closest_idx + i) % num_pts
            wx, wy = self.waypoints[idx]
            d = math.hypot(wx - car_x, wy - car_y)
            if d >= dynamic_lookahead:
                target_idx = idx
                break

        target_x, target_y = self.waypoints[target_idx]

        # 3. Transform target point into the car's local coordinate frame
        dx = target_x - car_x
        dy = target_y - car_y
        local_x = math.cos(-yaw) * dx - math.sin(-yaw) * dy
        local_y = math.sin(-yaw) * dx + math.cos(-yaw) * dy

        # 4. Pure Pursuit curvature & steering calculation
        L_sq = max(0.25, local_x * local_x + local_y * local_y)
        curvature = 2.0 * local_y / L_sq
        steering_angle = math.atan(curvature * self.wheelbase)
        steering_angle = float(np.clip(steering_angle, -self.max_steering_angle, self.max_steering_angle))

        # 5. Smooth continuous speed scaling based on steering demand (no abrupt corner slowdowns)
        abs_steer = abs(steering_angle)
        speed = self.min_speed + (self.max_speed - self.min_speed) * math.exp(-3.5 * abs_steer)
        self.current_speed = speed

        # 6. Publish drive command
        drive_msg = AckermannDriveStamped()
        drive_msg.header.stamp = self.get_clock().now().to_msg()
        drive_msg.header.frame_id = 'base_link'
        drive_msg.drive.steering_angle = float(steering_angle)
        drive_msg.drive.speed = float(speed)
        self.drive_pub.publish(drive_msg)

        # 7. Publish visualization marker for the target lookahead point
        marker = Marker()
        marker.header.frame_id = 'map'
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = 'lookahead'
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = float(target_x)
        marker.pose.position.y = float(target_y)
        marker.pose.position.z = 0.1
        marker.scale.x = 0.3
        marker.scale.y = 0.3
        marker.scale.z = 0.3
        marker.color.a = 1.0
        marker.color.r = 1.0
        marker.color.g = 0.8
        marker.color.b = 0.0
        self.target_pub.publish(marker)


def main(args=None):
    rclpy.init(args=args)
    controller = PurePursuit()
    try:
        rclpy.spin(controller)
    except (KeyboardInterrupt, Exception):
        pass
    finally:
        if rclpy.ok():
            try:
                stop_msg = AckermannDriveStamped()
                stop_msg.drive.speed = 0.0
                controller.drive_pub.publish(stop_msg)
            except Exception:
                pass
            try:
                controller.destroy_node()
                rclpy.shutdown()
            except Exception:
                pass


if __name__ == '__main__':
    main()

