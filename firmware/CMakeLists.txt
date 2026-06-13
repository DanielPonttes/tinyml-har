cmake_minimum_required(VERSION 3.16)
project(tinyml_har LANGUAGES C CXX ASM)

# ---------------------------------------------------------------------------
# Toolchain (uncomment and adjust for your ARM toolchain)
# ---------------------------------------------------------------------------
# set(CMAKE_SYSTEM_NAME Generic)
# set(CMAKE_SYSTEM_PROCESSOR arm)
# set(CMAKE_C_COMPILER arm-none-eabi-gcc)
# set(CMAKE_CXX_COMPILER arm-none-eabi-g++)
# set(CMAKE_ASM_COMPILER arm-none-eabi-gcc)

# ---------------------------------------------------------------------------
# Target hardware
# ---------------------------------------------------------------------------
# STM32F407VG (Cortex-M4, 64-168 MHz, FPU, 1 MB Flash, 192+4 KB SRAM)
# set(MCU_FLAGS -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard)
# add_compile_options(${MCU_FLAGS} -O2 -fdata-sections -ffunction-sections)
# add_link_options(${MCU_FLAGS} -Wl,--gc-sections -specs=nosys.specs -specs=nano.specs)

# ---------------------------------------------------------------------------
# TensorFlow Lite Micro
# Point to your TFLM checkout
# ---------------------------------------------------------------------------
# set(TFLM_PATH "${CMAKE_SOURCE_DIR}/../third_party/tflite-micro" CACHE PATH "TFLM root")
# add_subdirectory(${TFLM_PATH} ${CMAKE_BINARY_DIR}/tflm)

# ---------------------------------------------------------------------------
# CMSIS-NN and CMSIS-DSP
# ---------------------------------------------------------------------------
# set(CMSIS_PATH "${CMAKE_SOURCE_DIR}/../third_party/cmsis" CACHE PATH "CMSIS root")
# add_subdirectory(${CMSIS_PATH}/CMSIS/NN ${CMAKE_BINARY_DIR}/cmsis-nn)
# add_subdirectory(${CMSIS_PATH}/CMSIS/DSP ${CMAKE_BINARY_DIR}/cmsis-dsp)

# ---------------------------------------------------------------------------
# Compile definitions
# ---------------------------------------------------------------------------
add_compile_definitions(
    TF_LITE_STRIP_ERROR_STRINGS    # Reduce binary size
    CMSIS_NN                       # Enable CMSIS-NN kernels (2-5x speedup)
    TF_LITE_STATIC_MEMORY
)

# ---------------------------------------------------------------------------
# Application sources
# ---------------------------------------------------------------------------
set(APP_SOURCES
    src/main.cc
    src/feature_pipeline.c
)

# ---------------------------------------------------------------------------
# Executable
# ---------------------------------------------------------------------------
add_executable(tinyml_har.elf ${APP_SOURCES})

target_include_directories(tinyml_har.elf PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    # ${TFLM_PATH}
    # ${CMSIS_PATH}/CMSIS/Core/Include
    # ${CMSIS_PATH}/CMSIS/DSP/Include
    # ${CMSIS_PATH}/CMSIS/NN/Include
)

# target_link_libraries(tinyml_har.elf PRIVATE
#     tensorflow-lite-micro
#     CMSIS-NN
#     CMSIS-DSP
# )

# ---------------------------------------------------------------------------
# Post-build: generate hex and bin for flashing
# ---------------------------------------------------------------------------
# add_custom_command(TARGET tinyml_har.elf POST_BUILD
#     COMMAND ${CMAKE_OBJCOPY} -O ihex $<TARGET_FILE:tinyml_har.elf> ${CMAKE_BINARY_DIR}/tinyml_har.hex
#     COMMAND ${CMAKE_OBJCOPY} -O binary $<TARGET_FILE:tinyml_har.elf> ${CMAKE_BINARY_DIR}/tinyml_har.bin
#     COMMAND ${CMAKE_SIZE} $<TARGET_FILE:tinyml_har.elf>
# )

message(STATUS "TinyML HAR firmware configured")
message(STATUS "  Uncomment toolchain/TFLM/CMSIS paths for target build")
message(STATUS "  Tensor arena: ${kTensorArenaSize} bytes")
