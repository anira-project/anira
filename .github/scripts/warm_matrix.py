#!/usr/bin/env python3
"""Print the warm_matrix of warm_caches.yml: one row per configuration that anira's pull
requests and merge queue compile through ci-actions' cmake-build.

A ccache entry is keyed by runner OS and architecture, preset and the exact args, and only
main's runs save one: a row warms the jobs that build the same three, a configuration
without a row compiles cold. The rows are read from the matrix files the build workflows
read, so a leg added there is warmed without a second edit. The jobs that are not matrix
legs (clang-tidy, the iOS job, the macOS install job, the wasm build) are listed below and
must follow their workflows by hand.

Not here: coverage (its push run on main saves its own entries) and on_tag (tags only).

usage: warm_matrix.py pr|queue
  pr     the configurations a pull request builds (warm_caches.yml: after every push to main)
  queue  those only the merge queue builds (warm_caches.yml: nightly)
"""

import json
import sys
from pathlib import Path

GITHUB = Path(__file__).resolve().parent.parent
LINUX = "ubuntu-24.04"
MACOS = "macos-26"
# The Linux packages of the JUCE examples (build_examples.yml, build_benchmark.yml).
JUCE_DEPS = "bash .github/scripts/install_juce_deps.sh"
# web/package.json's TypeScript as the global tsc that emcc's --emit-tsd runs (build_web.yml).
PIN_TSC = "bash .github/scripts/pin_global_tsc.sh"


def load(name: str) -> list[dict]:
    return json.loads((GITHUB / name).read_text(encoding="utf-8"))


def tier(leg: dict) -> str:
    return "pr" if leg.get("pr") else "queue"


def row(name: str, os: str, preset: str, **extra: str | bool) -> dict:
    """A warm-caches row; empty fields are left out."""
    return {"name": name, "os": os, "preset": preset} | {k: v for k, v in extra.items() if v}


def rows() -> list[tuple[str, dict]]:
    out: list[tuple[str, dict]] = []

    # build_test.yml (ci-actions' build-test): the legs' own fields.
    for leg in load("build_test_matrix.json"):
        out.append(
            (tier(leg), row(leg["name"], leg["os"], leg["preset"], args=leg.get("args", ""), vcvars=leg.get("vcvars", "")))
        )

    # build_sanitizer.yml (ci-actions' build-sanitizer): its runs_on default, the preset alone.
    for leg in load("sanitizer_matrix.json"):
        out.append(("queue", row(leg["name"], LINUX, leg["preset"])))

    # build_examples.yml and build_benchmark.yml: queue only; Linux needs the JUCE packages.
    for leg in load("examples_matrix.json"):
        setup = JUCE_DEPS if leg["name"].startswith("Linux") else ""
        out.append(
            (
                tier(leg),
                row(f"{leg['name']}-examples", leg["os"], leg["preset"], args=leg["args"], vcvars=leg.get("vcvars", ""), setup=setup),
            )
        )
    for leg in load("benchmark_matrix.json"):
        setup = JUCE_DEPS if leg["name"].startswith("Linux") else ""
        out.append(
            (
                tier(leg),
                row(
                    f"{leg['name']}-benchmark",
                    leg["os"],
                    leg["preset"],
                    args=leg["args"],
                    targets=leg["targets"],
                    vcvars=leg.get("vcvars", ""),
                    setup=setup,
                ),
            )
        )

    # build_install.yml: the matrix legs (MSVC through vcvars on Windows, no args), then the
    # macOS job, which builds the target anira of both presets.
    for leg in load("install_matrix.json"):
        vcvars = "x64" if leg["os"].startswith("windows") else ""
        out.append((tier(leg), row(f"{leg['name']}-install", leg["os"], leg["preset"], vcvars=vcvars)))
    for linkage in ("shared", "static"):
        out.append(("queue", row(f"macOS-arm64-install-{linkage}", MACOS, f"ci-install-{linkage}", targets="anira")))

    # build_test_mobile.yml, Android: two presets per leg, the args as the job composes them,
    # the pinned NDK. The leg names carry no platform prefix, so the tool setup is Linux's,
    # as in the job.
    ndk = (GITHUB / "android_ndk_version").read_text(encoding="utf-8").strip()
    for leg in load("mobile_matrix.json"):
        args = f"-DBUILD_SHARED_LIBS={leg['shared']} {leg['backends']}"
        for preset, abi in (("android-arm64-build", "arm64"), ("android-emulator-tests", "x86_64")):
            out.append((tier(leg), row(f"android-{leg['name']}-{abi}", LINUX, preset, args=args, ndk=ndk)))

    # build_test_mobile.yml, iOS (a pull-request job): its four builds, presets and the
    # backend sets of its env.
    onnx_litert = "-DANIRA_WITH_ONNXRUNTIME=ON -DANIRA_WITH_LITERT=ON -DANIRA_WITH_TFLITE=OFF -DANIRA_WITH_EXECUTORCH=OFF"
    tflite = "-DANIRA_WITH_ONNXRUNTIME=OFF -DANIRA_WITH_LITERT=OFF -DANIRA_WITH_TFLITE=ON -DANIRA_WITH_EXECUTORCH=OFF"
    no_backend = "-DANIRA_WITH_ONNXRUNTIME=OFF -DANIRA_WITH_LITERT=OFF -DANIRA_WITH_TFLITE=OFF -DANIRA_WITH_EXECUTORCH=OFF"
    out.append(("pr", row("iOS-device-onnx-litert", MACOS, "ios-device-build", args=onnx_litert)))
    out.append(("pr", row("iOS-simulator-onnx-litert", MACOS, "ios-simulator-tests", args=onnx_litert)))
    out.append(("pr", row("iOS-simulator-tflite", MACOS, "ios-simulator-tests-tflite", args=tflite)))
    out.append(("pr", row("iOS-simulator-no-backend", MACOS, "ios-simulator-build", args=no_backend)))

    # clang_tidy.yml: the preset alone (a pull request builds it when it changes a .cpp).
    out.append(("pr", row("Linux-x86_64-clang-tidy", LINUX, "clang-tidy")))

    # build_web.yml: cmake-build-wasm with its default Emscripten, after its tsc pin.
    out.append(("pr", row("wasm-abi", LINUX, "wasm-abi", wasm=True, setup=PIN_TSC)))
    return out


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in ("pr", "queue"):
        sys.exit(__doc__)
    print(json.dumps([r for t, r in rows() if t == sys.argv[1]], separators=(",", ":")))


if __name__ == "__main__":
    main()
