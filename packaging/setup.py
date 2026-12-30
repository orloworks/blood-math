"""Match the wheel tag to the CPython adapter and native library."""

import platform
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from setuptools import Extension, setup
from setuptools.command.bdist_wheel import bdist_wheel


class NativeWheel(bdist_wheel):
    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        python, abi, target = super().get_tag()
        if sys.platform == "darwin":
            # A universal Python can build a single-architecture Blood binary.
            binary = Path("blood_math/bmath.dylib")
            info = subprocess.check_output(["otool", "-l", binary], text=True)
            major, minor = re.search(r"minos (\d+)\.(\d+)", info).groups()
            target = f"macosx_{major}_{minor}_{platform.machine()}"
        return python, abi, target


setup(
    cmdclass={"bdist_wheel": NativeWheel},
    ext_modules=[
        Extension(
            "blood_math._bridge._accelerated",
            ["blood_math/_bridge/_accelerated.c"],
            include_dirs=[np.get_include()],
            libraries=["dl"] if sys.platform == "linux" else [],
        )
    ],
)
