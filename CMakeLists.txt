cmake_minimum_required(VERSION 3.8)
project(smc_full_actuated)

find_package(ament_cmake REQUIRED)

# ROS 2 node (runs on the USV, uses the base nodes of the pladypos package)
install(PROGRAMS ros/smc_controller.py DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})
install(FILES model_params.json thrusters_config.json DESTINATION share/${PROJECT_NAME})

ament_package()
