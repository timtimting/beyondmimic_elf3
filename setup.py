"""Installation script for the 'whole_body_tracking' package from the repo root."""

from pathlib import Path

import toml
from setuptools import find_packages, setup

REPO_ROOT = Path(__file__).resolve().parent
EXTENSION_PATH = Path("source") / "whole_body_tracking"
EXTENSION_TOML_DATA = toml.load(REPO_ROOT / EXTENSION_PATH / "config" / "extension.toml")

INSTALL_REQUIRES = [
    "psutil",
    "onnx==1.16.1",
    "onnxscript>=0.1.0,<0.6",
    "protobuf>=3.20.2,<5.0.0",
    "wandb>=0.12.11",
]

setup(
    name="whole_body_tracking",
    package_dir={"": EXTENSION_PATH.as_posix()},
    packages=find_packages(
        where=EXTENSION_PATH.as_posix(),
        include=["whole_body_tracking", "whole_body_tracking.*"],
    ),
    author=EXTENSION_TOML_DATA["package"]["author"],
    maintainer=EXTENSION_TOML_DATA["package"]["maintainer"],
    url=EXTENSION_TOML_DATA["package"]["repository"],
    version=EXTENSION_TOML_DATA["package"]["version"],
    description=EXTENSION_TOML_DATA["package"]["description"],
    keywords=EXTENSION_TOML_DATA["package"]["keywords"],
    install_requires=INSTALL_REQUIRES,
    license="MIT",
    include_package_data=True,
    python_requires=">=3.10",
    classifiers=[
        "Natural Language :: English",
        "Programming Language :: Python :: 3.10",
        "Isaac Sim :: 2023.1.1",
        "Isaac Sim :: 4.0.0",
    ],
    zip_safe=False,
)
