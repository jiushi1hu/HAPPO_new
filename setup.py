from setuptools import find_packages, setup

setup(
    name="reservoir-rl",
    version="1.0.0",
    description="HAPPO for five cascade reservoirs, using native DI-engine",
    packages=find_packages(),
    package_data={'reservoir_rl': ['configs/*/*.yaml']},
    license="MIT",
    python_requires=">=3.8",
    install_requires=[
        "DI-engine==0.5.3",
        "torch>=1.9.0",
        "pyyaml>=5.3.1",
        "numpy>=1.20,<2",
        "gym>=0.21,<0.27",
        "matplotlib>=3.3",
    ],
    classifiers=[
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
)
