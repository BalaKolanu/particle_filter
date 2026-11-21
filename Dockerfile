FROM osrf/ros:humble-desktop

SHELL ["/bin/bash", "-c"]
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git python3-pip python3-dev \
    ros-humble-nav2-map-server ros-humble-nav2-lifecycle-manager \
    ros-humble-nav2-msgs ros-humble-tf-transformations \
    ros-humble-rviz2 ros-humble-rosbag2 \
    && rm -rf /var/lib/apt/lists/*

# transforms3d is required by tf_transformations; keep numpy<2 (range_libc / old APIs)
RUN pip3 install --no-cache-dir "numpy<2" cython transforms3d

# RangeLibc python wrapper (CPU build only)
RUN git clone https://github.com/f1tenth/range_libc /opt/range_libc \
    && cd /opt/range_libc/pywrapper \
    && python3 setup.py install

# Build the package
WORKDIR /ws
COPY . /ws/src/particle_filter
RUN . /opt/ros/humble/setup.bash \
    && colcon build --packages-select particle_filter --symlink-install

RUN echo "source /opt/ros/humble/setup.bash" >> /root/.bashrc \
    && echo "source /ws/install/setup.bash" >> /root/.bashrc

CMD ["bash"]

