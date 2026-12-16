# Build settings for the vendored TFLM + ESP-NN (the same ones Espressif's CMakeLists.txt sets). Done in a script so
# paths with spaces work and the settings reach the project sources that include the TFLM headers too.
import os

Import("env")  # noqa: F821 (provided by PlatformIO/SCons)

lib = os.path.join(env.subst("$PROJECT_DIR"), "lib")  # noqa: F821
paths = [os.path.join(lib, "esp_tflite_micro"), os.path.join(lib, "esp_tflite_micro", "third_party", "flatbuffers", "include"),
         os.path.join(lib, "esp_tflite_micro", "third_party", "kissfft"), os.path.join(lib, "esp_nn", "include"),
         os.path.join(lib, "esp_nn", "src", "common")]
defines = ["TF_LITE_STATIC_MEMORY", "TF_LITE_DISABLE_X86_NEON", ("FLATBUFFERS_LOCALE_INDEPENDENT", 0),
           ("FLATBUFFERS_PREFER_PRINTF", 1), ("CONFIG_NN_OPTIMIZED", 1), ("CONFIG_NN_OPTIMIZATIONS", 1),
           ("CONFIG_NN_ESP32_MAC16", 1), ("CONFIG_NN_DUAL_CORE_WORKER_STACK_SIZE", 4096)]
for e in (env, DefaultEnvironment()):  # noqa: F821 (this library, and the project + other libraries)
    e.Append(CPPPATH=paths, CPPDEFINES=defines)
    e.Replace(CXXFLAGS=[f for f in e.get("CXXFLAGS", []) if not str(f).startswith("-std=")] + ["-std=gnu++17"])
env.Append(CPPDEFINES=["ESP_NN"], CCFLAGS=["-O3", "-Wno-unused-parameter", "-Wno-missing-field-initializers",
                                           "-Wno-maybe-uninitialized", "-Wno-type-limits", "-fno-unwind-tables"],
           CXXFLAGS=["-fno-rtti", "-fno-threadsafe-statics"])
