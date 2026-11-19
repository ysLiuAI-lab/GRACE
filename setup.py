# setup.py
from setuptools import setup, find_packages

setup(
    name="grace-st",
    version="0.1.0",
    author="Meiyi Zhang",
    description="GRACE: Continual Spatial Domain Identification in Serial Sections via Spatial Expression Gradient Graph Learning",
    long_description=open("README.md").read() if open("README.md") else "",
    long_description_content_type="text/markdown",
    url="https://github.com/YourUsername/GRACE", # 未来你的 GitHub 地址
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
    ],
    python_requires=">=3.9",
    install_requires=[
        "torch>=1.9.0",
        "numpy>=1.20.0",
        "scipy>=1.7.0",
        "pandas>=1.3.0",
        "scanpy>=1.8.0",
        "scikit-learn>=1.0.0",
        "tqdm>=4.62.0",
        "pot>=0.8.0" # Optimal Transport
    ],
    # 注意：rpy2 和 mclust 作为可选依赖，在 README 中提示用户自行安装，
)