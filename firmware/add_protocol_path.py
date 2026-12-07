# PlatformIO pre-build script: adds ../protocol (packets.h) to the include path.
# Done here instead of build_flags because the project path contains spaces ("semester 5").
import os

Import("env")  # noqa: F821 (provided by PlatformIO/SCons)

env.Append(CPPPATH=[os.path.normpath(os.path.join(env.subst("$PROJECT_DIR"), "..", "protocol"))])  # noqa: F821
# Libraries in lib/ (lora_link) also need include/board_config.h.
env.Append(CPPPATH=[env.subst("$PROJECT_INCLUDE_DIR")])  # noqa: F821
