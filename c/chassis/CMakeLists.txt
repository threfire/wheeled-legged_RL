cmake_minimum_required(VERSION 3.21)

if(NOT CMAKE_TOOLCHAIN_FILE)
    message(FATAL_ERROR "Use cmake --preset gcc or set CMAKE_TOOLCHAIN_FILE=build/cmake/arm-none-eabi.cmake.")
endif()

project(Balanced-infantry LANGUAGES C ASM)
if(NOT CMAKE_CROSSCOMPILING OR NOT CMAKE_C_COMPILER_ID STREQUAL "GNU")
    message(FATAL_ERROR "This firmware requires the Arm GNU Toolchain (arm-none-eabi-gcc).")
endif()

find_package(Python3 3.8 REQUIRED COMPONENTS Interpreter)

option(HOLEPASS_POLICY_BENCH "Build the isolated on-target policy timing firmware" OFF)
option(HOLEPASS_POLICY_USB "Build the isolated USB policy inference firmware" OFF)
option(HOLEPASS_WHEEL_PRBS_ID "Enable the opt-in wheel PRBS identification mode" OFF)
if(HOLEPASS_POLICY_BENCH AND HOLEPASS_POLICY_USB)
    message(FATAL_ERROR "Select one isolated policy firmware mode.")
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

add_executable(${PROJECT_NAME}
    ${MDK_SOURCES}
    ${cmsis_dsp_sources}
    build/cmake/startup_stm32h723xx.S
    build/cmake/freertos/port.c
    build/cmake/sysmem.c
)
set_target_properties(${PROJECT_NAME} PROPERTIES
    C_STANDARD 99
    C_STANDARD_REQUIRED YES
    C_EXTENSIONS YES
    SUFFIX ".elf"
    LINK_DEPENDS "${linker_script}"
)
target_include_directories(${PROJECT_NAME} BEFORE PRIVATE Drivers/CMSIS/DSP/Include)
target_include_directories(${PROJECT_NAME} PRIVATE ${MDK_INCLUDE_DIRS} build/cmake/freertos)
target_compile_definitions(${PROJECT_NAME} PRIVATE ${MDK_DEFINES} RTT_USE_ASM=0)
if(HOLEPASS_POLICY_BENCH)
    target_compile_definitions(${PROJECT_NAME} PRIVATE HOLEPASS_POLICY_BENCH=1)
elseif(HOLEPASS_POLICY_USB)
    target_compile_definitions(${PROJECT_NAME} PRIVATE HOLEPASS_POLICY_USB=1)
endif()
if(HOLEPASS_WHEEL_PRBS_ID)
    target_compile_definitions(${PROJECT_NAME} PRIVATE HOLEPASS_WHEEL_PRBS_ID=1)
endif()
target_compile_options(${PROJECT_NAME} PRIVATE
    ${architecture}
    -g3
    $<$<COMPILE_LANGUAGE:C>:--specs=nano.specs;-ffunction-sections;-fdata-sections;-fno-short-enums>
    $<$<AND:$<COMPILE_LANGUAGE:C>,$<CONFIG:Debug>>:-Og>
)
target_link_options(${PROJECT_NAME} PRIVATE
    ${architecture}
    -g3
    -nostartfiles
    --specs=nano.specs
    --specs=nosys.specs
    "-T${linker_script}"
    "LINKER:--no-enum-size-warning"
    "LINKER:--gc-sections,-Map,${PROJECT_NAME}.map,--print-memory-usage"
)
target_link_libraries(${PROJECT_NAME} PRIVATE m)

set(hex_file "${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}.hex")
set(bin_file "${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}.bin")
add_custom_command(
    OUTPUT "${hex_file}" "${bin_file}"
    COMMAND "${CMAKE_OBJCOPY}" -O ihex "$<TARGET_FILE:${PROJECT_NAME}>" "${hex_file}"
    COMMAND "${CMAKE_OBJCOPY}" -O binary "$<TARGET_FILE:${PROJECT_NAME}>" "${bin_file}"
    COMMAND "${CMAKE_SIZE}" "$<TARGET_FILE:${PROJECT_NAME}>"
    DEPENDS ${PROJECT_NAME}
    VERBATIM
)
add_custom_target(firmware_images ALL DEPENDS "${hex_file}" "${bin_file}")










