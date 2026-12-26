# Load the OpenArm Python environment and the existing ROS 2 workspace.
source "$HOME/venv/openArm/bin/activate" || return
source /opt/ros/jazzy/setup.bash || return
source "$HOME/dev_ws/edu_openarm/install/local_setup.bash" || return
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
