#!/bin/sh
set -eu
cd "$(dirname "$0")"
xcrun clang++ -isysroot "${SDKROOT:-$(xcrun --sdk macosx --show-sdk-path)}" -std=c++17 -fobjc-arc -O3 -framework Metal -framework Foundation Engine.mm -dynamiclib -o studio.dylib
xcrun clang++ -isysroot "${SDKROOT:-$(xcrun --sdk macosx --show-sdk-path)}" -std=c++17 -fobjc-arc -O3 -framework Cocoa -framework QuartzCore Window.mm -dynamiclib -o window.dylib
