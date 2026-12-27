import os
from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext

extra_compile = ["-O3", "-std=c++17"]
extra_link = []

sanitizer = os.getenv("LLM_ALLOCATOR_SANITIZE", "").strip()
if sanitizer:
    extra_compile.extend(sanitizer.split())
    extra_link.extend(sanitizer.split())
    print(f"[llm_allocator_cpp] Sanitizer flags enabled: {sanitizer}")

setup(
    name="llm_allocator_cpp",
    version="0.1.0",
    description="C++ DRAM KV-Cache Page Allocator",
    ext_modules=[
        Pybind11Extension(
            "llm_allocator_cpp",
            ["csrc/src/bindings.cpp"],
            include_dirs=["csrc/include"],
            extra_compile_args=extra_compile,
            extra_link_args=extra_link,
        )
    ],
    cmdclass={"build_ext": build_ext},
)
