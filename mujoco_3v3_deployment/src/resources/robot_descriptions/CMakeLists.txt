cmake_minimum_required(VERSION 3.8)
project(robot_descriptions)

find_package(ament_cmake REQUIRED)

set(WHEELBIPE_MESH_FILES
  wheelbipeV14_2/meshes/ASSET_LICENSE.md
  wheelbipeV14_2/meshes/base_link.STL
  wheelbipeV14_2/meshes/gimbal_pitch_link.STL
  wheelbipeV14_2/meshes/gimbal_yaw_link.STL
  wheelbipeV14_2/meshes/left_front1_link.STL
  wheelbipeV14_2/meshes/left_front2_link.STL
  wheelbipeV14_2/meshes/left_front3_link.STL
  wheelbipeV14_2/meshes/left_front4_link.STL
  wheelbipeV14_2/meshes/left_rear1_link.STL
  wheelbipeV14_2/meshes/left_rear2_link.STL
  wheelbipeV14_2/meshes/left_spring1_link.STL
  wheelbipeV14_2/meshes/left_spring2_link.STL
  wheelbipeV14_2/meshes/left_wheel_link.STL
  wheelbipeV14_2/meshes/right_front1_link.STL
  wheelbipeV14_2/meshes/right_front2_link.STL
  wheelbipeV14_2/meshes/right_front3_link.STL
  wheelbipeV14_2/meshes/right_front4_link.STL
  wheelbipeV14_2/meshes/right_rear1_link.STL
  wheelbipeV14_2/meshes/right_rear2_link.STL
  wheelbipeV14_2/meshes/right_spring1_link.STL
  wheelbipeV14_2/meshes/right_spring2_link.STL
  wheelbipeV14_2/meshes/right_wheel_link.STL
)
install(
  FILES ${WHEELBIPE_MESH_FILES}
  DESTINATION share/${PROJECT_NAME}/wheelbipeV14_2/meshes
)

install(
  FILES
    wheelbipeV14_2/mjcf/scene.xml
    wheelbipeV14_2/mjcf/wheelbipeV14_2.xml
  DESTINATION share/${PROJECT_NAME}/wheelbipeV14_2/mjcf
)

install(
  FILES
    wheelbipe_V14/xacro/description.xacro
    wheelbipe_V14/xacro/robot_real.xacro
    wheelbipe_V14/xacro/robot_sim.xacro
    wheelbipe_V14/xacro/ros2control.xacro
  DESTINATION share/${PROJECT_NAME}/wheelbipe_V14/xacro
)

file(GLOB DOGLEG_MESH_FILES dogleg/mjcf/meshes/*.stl dogleg/mjcf/meshes/rough_6x6.png)
install(
  FILES ${DOGLEG_MESH_FILES}
  DESTINATION share/${PROJECT_NAME}/dogleg/mjcf/meshes
)

install(
  FILES
    dogleg/mjcf/dogleg_floating.xml
    dogleg/mjcf/dogleg_floating_source.xml
    dogleg/mjcf/scene_dogleg_rough.xml
  DESTINATION share/${PROJECT_NAME}/dogleg/mjcf
)

install(
  FILES dogleg/dogleg_neutral.yaml
  DESTINATION share/${PROJECT_NAME}/dogleg
)

install(
  FILES
    dogleg/xacro/description.xacro
    dogleg/xacro/robot_real.xacro
    dogleg/xacro/robot_sim.xacro
    dogleg/xacro/ros2control.xacro
  DESTINATION share/${PROJECT_NAME}/dogleg/xacro
)

# Independent MuJoCo deployment asset for the real gas-slider Holepass v2.
# It has its own model, meshes and ROS description; the existing Dogleg paths
# above remain the legacy Dogleg asset.
file(GLOB HOLEPASSLEG_V2_MESH_FILES holepassleg_v2/mjcf/meshes/*.stl)
install(
  FILES ${HOLEPASSLEG_V2_MESH_FILES}
  DESTINATION share/${PROJECT_NAME}/holepassleg_v2/mjcf/meshes
)
# 安装后场地与地图 MJCF 相邻，不再依赖仓库目录层级。
set(arena_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../../../RMUL2027_Arena")
set(map_source "${CMAKE_CURRENT_SOURCE_DIR}/holepassleg_v2/mjcf/holepassleg_v2_map.xml")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${map_source}")
file(READ "${map_source}" map_xml)
string(REPLACE "../../../../../../RMUL2027_Arena/" "RMUL2027_Arena/" map_xml "${map_xml}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/holepassleg_v2_map.xml" "${map_xml}")
install(
  DIRECTORY "${arena_dir}/"
  DESTINATION share/${PROJECT_NAME}/holepassleg_v2/mjcf/RMUL2027_Arena
  FILES_MATCHING PATTERN "*.xml" PATTERN "*.msh" PATTERN "*.png"
)
install(
  FILES
    holepassleg_v2/mjcf/holepassleg_v2.xml
    "${CMAKE_CURRENT_BINARY_DIR}/holepassleg_v2_map.xml"
    holepassleg_v2/mjcf/asset_manifest.json
    holepassleg_v2/mjcf/holepassleg_v2_reset_ik.csv
  DESTINATION share/${PROJECT_NAME}/holepassleg_v2/mjcf
)
install(
  FILES
    holepassleg_v2/xacro/description.xacro
    holepassleg_v2/xacro/robot_sim.xacro
    holepassleg_v2/xacro/ros2control.xacro
  DESTINATION share/${PROJECT_NAME}/holepassleg_v2/xacro
)

install(DIRECTORY xiaochuan DESTINATION share/${PROJECT_NAME})

ament_package()
