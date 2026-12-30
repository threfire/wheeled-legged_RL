cmake_minimum_required(VERSION 3.21)

if(NOT CMAKE_TOOLCHAIN_FILE)
    message(FATAL_ERROR "Use cmake --preset sysid or set CMAKE_TOOLCHAIN_FILE=build/cmake/arm-none-eabi.cmake.")
endif()

project(Balanced-infantry LANGUAGES C ASM)
if(NOT CMAKE_CROSSCOMPILING OR NOT CMAKE_C_COMPILER_ID STREQUAL "GNU")
    message(FATAL_ERROR "This firmware requires the Arm GNU Toolchain (arm-none-eabi-gcc).")
endif()

find_package(Python3 3.8 REQUIRED COMPONENTS Interpreter)

# 旧缓存可能带有互斥的实验开关，禁止静默沿用。
get_cmake_property(cache_keys CACHE_VARIABLES)
foreach(key IN LISTS cache_keys)
    if(key MATCHES "^HOLEPASS_(HIP_|POLICY_|WHEEL_PRBS_ID)")
        message(FATAL_ERROR "Obsolete option ${key}. Use a clean sysid, policy-test or deploy preset.")
    endif()
endforeach()
if(NOT FIRMWARE_GROUP MATCHES "^(sysid|policy-test|deploy)$")
    message(FATAL_ERROR "Choose --preset sysid, policy-test or deploy.")
endif()

# Read sources, include paths, and macros from the existing Keil target.
set(mdk_project "${CMAKE_CURRENT_SOURCE_DIR}/MDK-ARM/Balanced-infantry.uvprojx")
set(mdk_reader "${CMAKE_CURRENT_SOURCE_DIR}/build/cmake/read_mdk_project.py")
set(mdk_manifest "${CMAKE_CURRENT_BINARY_DIR}/mdk_manifest.cmake")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${mdk_project}" "${mdk_reader}")
execute_process(
    COMMAND "${Python3_EXECUTABLE}" -X utf8 "${mdk_reader}"
        "${mdk_project}" "Balanced-infantry" "${mdk_manifest}"
    COMMAND_ERROR_IS_FATAL ANY
)
include("${mdk_manifest}")
set(V3_HISTORY_POLICY_DIR "" CACHE PATH "可选 V3-History 导出目录，默认使用单帧策略")
if(V3_HISTORY_POLICY_DIR)
    if(FIRMWARE_GROUP STREQUAL "sysid" OR CMAKE_BINARY_DIR STREQUAL "${CMAKE_SOURCE_DIR}/build/${FIRMWARE_GROUP}")
        message(FATAL_ERROR "Use an independent policy-test/deploy build directory for V3-History.")
    endif()
    file(STRINGS "${V3_HISTORY_POLICY_DIR}/policy.h" history_frames REGEX "^#define V3_HISTORY_FRAMES 4$")
    if(NOT history_frames OR NOT EXISTS "${V3_HISTORY_POLICY_DIR}/policy.c")
        message(FATAL_ERROR "Expected a V3-History policy.c and policy.h export.")
    endif()
    list(REMOVE_ITEM MDK_SOURCES "algorithm/policy.c")
    list(APPEND MDK_SOURCES "${V3_HISTORY_POLICY_DIR}/policy.c")
    list(PREPEND MDK_INCLUDE_DIRS "${V3_HISTORY_POLICY_DIR}")
endif()
foreach(def IN LISTS MDK_DEFINES)
    if(def MATCHES "^HOLEPASS_(HIP_|POLICY_|WHEEL_PRBS_ID)")
        message(FATAL_ERROR "Mode definition in Keil project conflicts with CMake targets: ${def}")
    endif()
endforeach()

# Keil uses a prebuilt ARMCC CMSIS-DSP library. GCC compiles only the functions used by this firmware.
set(cmsis_dsp_sources
    Drivers/CMSIS/DSP/Source/FastMathFunctions/arm_cos_f32.c
    Drivers/CMSIS/DSP/Source/FastMathFunctions/arm_sin_f32.c
    Drivers/CMSIS/DSP/Source/CommonTables/arm_common_tables.c
    Drivers/CMSIS/DSP/Source/MatrixFunctions/arm_mat_add_f32.c
    Drivers/CMSIS/DSP/Source/MatrixFunctions/arm_mat_init_f32.c
    Drivers/CMSIS/DSP/Source/MatrixFunctions/arm_mat_inverse_f32.c
    Drivers/CMSIS/DSP/Source/MatrixFunctions/arm_mat_mult_f32.c
    Drivers/CMSIS/DSP/Source/MatrixFunctions/arm_mat_sub_f32.c
    Drivers/CMSIS/DSP/Source/MatrixFunctions/arm_mat_trans_f32.c
)
list(FILTER MDK_INCLUDE_DIRS EXCLUDE REGEX "Middlewares/ST/ARM/DSP/Inc")
set(linker_script "${CMAKE_CURRENT_SOURCE_DIR}/build/cmake/stm32h723xx_flash.ld")
set(architecture -mcpu=cortex-m7 -mthumb -mfpu=fpv5-d16 -mfloat-abi=hard)

# 同一组内各镜像拥有独立编译宏、链接映射和输出名，禁止共用日志所有权。
function(firmware image default_build)
    set(name "${image}_elf")
    add_executable(${name} EXCLUDE_FROM_ALL
        ${MDK_SOURCES}
        ${cmsis_dsp_sources}
        build/cmake/startup_stm32h723xx.S
        build/cmake/freertos/port.c
        build/cmake/sysmem.c
    )
    set_target_properties(${name} PROPERTIES
        C_STANDARD 99
        C_STANDARD_REQUIRED YES
        C_EXTENSIONS YES
        OUTPUT_NAME "${image}" SUFFIX ".elf"
        LINK_DEPENDS "${linker_script}"
    )
    target_include_directories(${name} BEFORE PRIVATE Drivers/CMSIS/DSP/Include)
    target_include_directories(${name} PRIVATE ${MDK_INCLUDE_DIRS} build/cmake/freertos)
    target_compile_definitions(${name} PRIVATE ${MDK_DEFINES} RTT_USE_ASM=0)
    target_compile_definitions(${name} PRIVATE ${ARGN})
    target_compile_options(${name} PRIVATE
        ${architecture}
        -g3
        $<$<COMPILE_LANGUAGE:C>:--specs=nano.specs;-ffunction-sections;-fdata-sections;-fno-short-enums>
        $<$<AND:$<COMPILE_LANGUAGE:C>,$<CONFIG:Debug>>:-Og>
    )
    target_link_options(${name} PRIVATE
        ${architecture}
        -g3
        -nostartfiles
        --specs=nano.specs
        --specs=nosys.specs
        "-T${linker_script}"
        "LINKER:--no-enum-size-warning"
        "LINKER:--gc-sections,-Map,${image}.map,--print-memory-usage"
    )
    target_link_libraries(${name} PRIVATE m)

    set(hex_file "${CMAKE_CURRENT_BINARY_DIR}/${image}.hex")
    set(bin_file "${CMAKE_CURRENT_BINARY_DIR}/${image}.bin")
    add_custom_command(
        OUTPUT "${hex_file}" "${bin_file}"
        COMMAND "${CMAKE_OBJCOPY}" -O ihex "$<TARGET_FILE:${name}>" "${hex_file}"
        COMMAND "${CMAKE_OBJCOPY}" -O binary "$<TARGET_FILE:${name}>" "${bin_file}"
        COMMAND "${CMAKE_SIZE}" "$<TARGET_FILE:${name}>"
        DEPENDS ${name}
        VERBATIM
    )
    add_custom_target(${image} ${default_build} DEPENDS "${hex_file}" "${bin_file}")
endfunction()

if(FIRMWARE_GROUP STREQUAL "sysid")
    firmware(sysid-hip ALL HOLEPASS_HIP_SYSID=1 HOLEPASS_HIP_ACTIVE=1)
    firmware(sysid-wheel ALL HOLEPASS_WHEEL_PRBS_ID=1)
    # 4000 点纯被动采集，不能生成使能指令。按需构建。
    firmware(sysid-passive "" HOLEPASS_HIP_SYSID=1)
elseif(FIRMWARE_GROUP STREQUAL "policy-test")
    firmware(policy-bench ALL HOLEPASS_POLICY_BENCH=1)
    firmware(policy-usb ALL HOLEPASS_POLICY_USB=1)
elseif(FIRMWARE_GROUP STREQUAL "deploy")
    firmware(deploy ALL)
    # 仅显式构建此目标才开放正式策略的四髋和双轮输出。
    firmware(deploy-live "" DEBUG=0 HOLEPASS_RL_LIVE=1)
    firmware(policy-shadow "" HOLEPASS_POLICY_SHADOW=1)
    # 独占四髋 CAN 及遥测，只复用 HIP3 底层，不启动辨识或策略任务。
    firmware(prepare-test "" HOLEPASS_PREPARE_TEST=1 HOLEPASS_HIP_SYSID=1 HOLEPASS_HIP_ACTIVE=1)
    target_sources(prepare-test_elf PRIVATE Task/prepare_test.c)
    # 同一收腿任务，额外计算一次 RL 首帧，结果仅写遥测。
    firmware(prepare-shadow "" HOLEPASS_PREPARE_TEST=1 HOLEPASS_HIP_SYSID=1 HOLEPASS_HIP_ACTIVE=1 HOLEPASS_ENTRY_SHADOW=1)
    target_sources(prepare-shadow_elf PRIVATE Task/prepare_test.c)
    # 只有 PREPARE 能向四髋发命令。正式接管循环只记录计算结果。
    firmware(takeover-shadow "" HOLEPASS_PREPARE_TEST=1 HOLEPASS_HIP_SYSID=1 HOLEPASS_HIP_ACTIVE=1 HOLEPASS_TAKEOVER_SHADOW=1)
    target_sources(takeover-shadow_elf PRIVATE Task/prepare_test.c)
endif()
