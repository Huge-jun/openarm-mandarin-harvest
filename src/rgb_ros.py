"""ROS topic interface shared by the RGB recorder and policy."""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

from src.rgb_common import COMMAND_TOPIC, JOINTS, STATE_TOPIC, joint_vector


class RobotIO(Node):
    def __init__(self, recording):
        super().__init__("openarm_rgb_record" if recording else "openarm_rgb_policy")
        self.state = None
        self.action = None
        self.create_subscription(JointState, STATE_TOPIC, self.read_state, 10)
        if recording:
            self.create_subscription(JointState, COMMAND_TOPIC, self.read_action, 10)
        else:
            self.publisher = self.create_publisher(JointState, COMMAND_TOPIC, 10)

    def read_state(self, message):
        self.state = joint_vector(message)

    def read_action(self, message):
        self.action = joint_vector(message)

    def receive(self):
        rclpy.spin_once(self, timeout_sec=0)

    def publish(self, action):
        message = JointState()
        message.header.stamp = self.get_clock().now().to_msg()
        message.name = JOINTS
        message.position = list(map(float, action))
        self.publisher.publish(message)
