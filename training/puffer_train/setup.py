from setuptools import setup, find_packages

setup(
    name="puffer-train",
    version="0.1.0",
    packages=["scripts"],
    package_dir={"scripts": "scripts"},
    python_requires=">=3.11",
)