"""Setup script for domain randomization training workflow."""

from setuptools import setup, find_packages

setup(
    name="dr-training",
    version="0.1.0",
    description="Domain Randomization Training for Sim-to-Real RL Policy Transfer",
    author="IsaacGymEnvs Community",
    python_requires=">=3.8",
    packages=find_packages(),
    install_requires=[
        "torch>=1.13.0",
        "numpy>=1.21.0",
        "rl-games==1.6.1",
        "hydra-core>=1.1",
        "omegaconf>=2.1",
        "tensorboardX>=2.5",
        "pyyaml>=5.4",
    ],
)
