#!/usr/bin/env python3
"""
Side-by-side Visual Comparison Node: Original Baseline Particle Filter.
Runs the original unoptimized MCL parameters (fixed dispersion, sigma_hit=8.0,
squash_factor=2.2, 2000 particles, no cone gating) on the same /scan and
/ego_racecar/odom topics and publishes ONLY visualization topics:
  - /pf_baseline/viz/particles  (Magenta arrows in RViz: old 3-6 ft cascading cone)
  - /pf_baseline/viz/inferred_pose (Yellow arrow in RViz: old noisy pose)
Does NOT publish /tf or /pf/pose/odom so it never conflicts with the optimized PF.
"""

import math
import time
from threading import Lock
import numpy as np
import range_libc
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from nav_msgs.srv import GetMap
from geometry_msgs.msg import Pose, PoseArray, PoseStamped, Quaternion, PoseWithCovarianceStamped


def angle_to_quat(angle):
    half = 0.5 * float(angle)
    q = Quaternion()
    q.z = math.sin(half)
    q.w = math.cos(half)
    return q


def quat_to_angle(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class BaselineParticleFilterDemo(Node):
    def __init__(self):
        super().__init__('particle_filter_baseline_viz')

        # Original baseline parameters from initial localize.yaml
        self.ANGLE_STEP = 18
        self.MAX_PARTICLES = 2000
        self.MAX_VIZ_PARTICLES = 80
        self.INV_SQUASH_FACTOR = 1.0 / 2.2
        self.MAX_RANGE_METERS = 10.0
        self.THETA_DISCRETIZATION = 112
        self.Z_SHORT = 0.01
        self.Z_MAX = 0.07
        self.Z_RAND = 0.12
        self.Z_HIT = 0.75
        self.SIGMA_HIT = 8.0
        self.MOTION_DISPERSION_X = 0.05
        self.MOTION_DISPERSION_Y = 0.025
        self.MOTION_DISPERSION_THETA = 0.25

        self.odometry_data = np.zeros(3)
        self.last_pose = None
        self.laser_angles = None
        self.downsampled_angles = None
        self.downsampled_ranges = None
        self.first_sensor_update = True
        self.lidar_initialized = False
        self.odom_initialized = False
        self.map_initialized = False
        self.state_lock = Lock()
        self.iters = 0
        self.odom_count = 0

        self.local_deltas = np.zeros((self.MAX_PARTICLES, 3))
        self.particle_indices = np.arange(self.MAX_PARTICLES)
        self.particles = np.zeros((self.MAX_PARTICLES, 3))
        self.weights = np.ones(self.MAX_PARTICLES) / float(self.MAX_PARTICLES)

        self.map_client = self.create_client(GetMap, '/map_server/map')
        self.get_omap()
        self.precompute_sensor_model()

        self.pose_pub = self.create_publisher(PoseStamped, '/pf_baseline/viz/inferred_pose', 1)
        self.particle_pub = self.create_publisher(PoseArray, '/pf_baseline/viz/particles', 1)

        self.create_subscription(LaserScan, '/scan', self.lidarCB, 1)
        self.create_subscription(Odometry, '/ego_racecar/odom', self.odomCB, 1)
        self.create_subscription(PoseWithCovarianceStamped, '/initialpose', self.clicked_pose, 1)
        self.get_logger().info('Baseline visual comparison PF ready (publishing /pf_baseline/viz/*)')

    def get_omap(self):
        while not self.map_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Waiting for /map_server/map...')
        future = self.map_client.call_async(GetMap.Request())
        rclpy.spin_until_future_complete(self, future)
        map_msg = future.result().map
        self.map_info = map_msg.info
        oMap = range_libc.PyOMap(map_msg)
        self.MAX_RANGE_PX = int(self.MAX_RANGE_METERS / self.map_info.resolution)
        self.range_method = range_libc.PyCDDTCast(oMap, self.MAX_RANGE_PX, self.THETA_DISCRETIZATION)
        self.map_initialized = True

    def precompute_sensor_model(self):
        table_width = int(self.MAX_RANGE_PX) + 1
        table = np.zeros((table_width, table_width))
        for d in range(table_width):
            norm = 0.0
            for r in range(table_width):
                prob = 0.0
                z = float(r - d)
                prob += self.Z_HIT * np.exp(-(z * z) / (2.0 * self.SIGMA_HIT * self.SIGMA_HIT)) / (self.SIGMA_HIT * np.sqrt(2.0 * np.pi))
                if r < d:
                    prob += 2.0 * self.Z_SHORT * (d - r) / float(d)
                if int(r) == int(self.MAX_RANGE_PX):
                    prob += self.Z_MAX
                if r < int(self.MAX_RANGE_PX):
                    prob += self.Z_RAND / float(self.MAX_RANGE_PX)
                norm += prob
                table[r, d] = prob
            table[:, d] /= norm
        self.sensor_model_table = table
        self.range_method.set_sensor_model(self.sensor_model_table)

    def clicked_pose(self, msg):
        self.initialize_particles_pose(msg.pose.pose)

    def initialize_particles_pose(self, pose):
        self.state_lock.acquire()
        yaw = quat_to_angle(pose.orientation)
        self.last_pose = np.array([pose.position.x, pose.position.y, yaw])
        self.odometry_data = np.zeros(3)
        self.weights[:] = 1.0 / float(self.MAX_PARTICLES)
        self.particles[:, 0] = pose.position.x + np.random.normal(0.0, 0.5, self.MAX_PARTICLES)
        self.particles[:, 1] = pose.position.y + np.random.normal(0.0, 0.5, self.MAX_PARTICLES)
        self.particles[:, 2] = yaw + np.random.normal(0.0, 0.4, self.MAX_PARTICLES)
        self.state_lock.release()

    def lidarCB(self, msg):
        if not isinstance(self.laser_angles, np.ndarray):
            self.laser_angles = np.linspace(msg.angle_min, msg.angle_max, len(msg.ranges))
            self.downsampled_angles = np.copy(self.laser_angles[0::self.ANGLE_STEP]).astype(np.float32)
        self.downsampled_ranges = np.asarray(msg.ranges[::self.ANGLE_STEP], dtype=np.float32)
        self.lidar_initialized = True

    def odomCB(self, msg):
        self.odom_count += 1
        # Keep baseline demo at ~25 Hz so it doesn't starve the simulator container
        if (self.odom_count % 5 != 0) and isinstance(self.last_pose, np.ndarray):
            return
        pos = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y])
        yaw = quat_to_angle(msg.pose.pose.orientation)
        pose = np.array([pos[0], pos[1], yaw])

        if isinstance(self.last_pose, np.ndarray):
            if np.linalg.norm(pos - self.last_pose[:2]) > 1.0:
                self.initialize_particles_pose(msg.pose.pose)
                return
            c = math.cos(-self.last_pose[2])
            s = math.sin(-self.last_pose[2])
            dx = pos[0] - self.last_pose[0]
            dy = pos[1] - self.last_pose[1]
            dtheta = math.atan2(math.sin(yaw - self.last_pose[2]), math.cos(yaw - self.last_pose[2]))
            self.odometry_data = np.array([c * dx - s * dy, s * dx + c * dy, dtheta])
            self.last_pose = pose
            self.odom_initialized = True
        else:
            self.initialize_particles_pose(msg.pose.pose)
            return

        if self.lidar_initialized and self.odom_initialized and self.map_initialized:
            self.step_baseline()

    def step_baseline(self):
        if self.state_lock.locked():
            return
        self.state_lock.acquire()
        self.iters += 1
        a = self.odometry_data
        o = self.downsampled_ranges

        # Original baseline resampling (np.random.choice)
        proposal_indices = np.random.choice(self.particle_indices, self.MAX_PARTICLES, p=self.weights)
        proposal_dist = self.particles[proposal_indices, :]

        # Original baseline fixed-dispersion motion model
        cosines = np.cos(proposal_dist[:, 2])
        sines = np.sin(proposal_dist[:, 2])
        self.local_deltas[:, 0] = cosines * a[0] - sines * a[1]
        self.local_deltas[:, 1] = sines * a[0] + cosines * a[1]
        self.local_deltas[:, 2] = a[2]
        proposal_dist[:, :] += self.local_deltas
        proposal_dist[:, 0] += np.random.normal(0.0, self.MOTION_DISPERSION_X, self.MAX_PARTICLES)
        proposal_dist[:, 1] += np.random.normal(0.0, self.MOTION_DISPERSION_Y, self.MAX_PARTICLES)
        proposal_dist[:, 2] += np.random.normal(0.0, self.MOTION_DISPERSION_THETA, self.MAX_PARTICLES)

        # Original baseline sensor model
        num_rays = self.downsampled_angles.shape[0]
        if self.first_sensor_update:
            self.queries = np.zeros((self.MAX_PARTICLES, 3), dtype=np.float32)
            self.ranges = np.zeros(num_rays * self.MAX_PARTICLES, dtype=np.float32)
            self.first_sensor_update = False
        self.queries[:, :] = proposal_dist[:, :]
        self.range_method.calc_range_repeat_angles(self.queries, self.downsampled_angles, self.ranges)
        self.range_method.eval_sensor_model(o, self.ranges, self.weights, num_rays, self.MAX_PARTICLES)
        np.power(self.weights, self.INV_SQUASH_FACTOR, self.weights)

        w_sum = np.sum(self.weights)
        if w_sum > 0:
            self.weights /= w_sum
        else:
            self.weights[:] = 1.0 / float(self.MAX_PARTICLES)
        self.particles = proposal_dist

        inferred = np.dot(self.particles.T, self.weights)
        self.state_lock.release()

        # Publish visualization every 2nd tick (~12 Hz)
        if self.iters % 2 == 0:
            now = self.get_clock().now().to_msg()
            ps = PoseStamped()
            ps.header.stamp = now
            ps.header.frame_id = 'map'
            ps.pose.position.x = float(inferred[0])
            ps.pose.position.y = float(inferred[1])
            ps.pose.orientation = angle_to_quat(inferred[2])
            self.pose_pub.publish(ps)

            pa = PoseArray()
            pa.header.stamp = now
            pa.header.frame_id = 'map'
            idx = np.random.choice(self.particle_indices, self.MAX_VIZ_PARTICLES, p=self.weights)
            poses = []
            for p in self.particles[idx]:
                pose = Pose()
                pose.position.x = float(p[0])
                pose.position.y = float(p[1])
                pose.orientation = angle_to_quat(p[2])
                poses.append(pose)
            pa.poses = poses
            self.particle_pub.publish(pa)


def main():
    rclpy.init()
    node = BaselineParticleFilterDemo()
    rclpy.spin(node)


if __name__ == '__main__':
    main()
