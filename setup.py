from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

with open("requirements.txt", "r") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="mathematica-to-python",
    version="1.0.0",
    author="Joshua",
    author_email="",
    description="A professional toolkit for converting Mathematica code to idiomatic Python",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/joshua88214/convert-mathematica-python",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Mathematics",
        "Intended Audience :: Science/Research",
    ],
    python_requires=">=3.9",
    install_requires=requirements,
)
