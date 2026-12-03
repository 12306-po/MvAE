from setuptools import setup, find_packages

setup(
    name="MvAE",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "python=3.10.16", "pandas=2.3.1", "numpy=1.26.4", "scikit-learn=1.6.0","scipy=1.14.1"],
    author="threewater-dot",
    description="Single-cell data analysis with multi-view autoencoder"
)
