#!/usr/bin/env bash
# The system packages the JUCE examples need to configure and build on Linux; nothing
# elsewhere. build_examples, build_benchmark and their warm_caches rows run it, so that a
# warmed configuration is compiled against the same headers as the job that restores it.
set -euo pipefail

[ "$(uname -s)" = "Linux" ] || exit 0

sudo apt-get install -y libxrandr-dev libxinerama-dev libxcursor-dev libfreetype6-dev \
    libasound2-dev libfontconfig1-dev libjack-jackd2-dev
# JUCE includes <ft2build.h> and <freetype/...> without the freetype2 prefix.
sudo ln -sf /usr/include/freetype2/ft2build.h /usr/include/ft2build.h
sudo ln -sfn /usr/include/freetype2/freetype /usr/include/freetype
