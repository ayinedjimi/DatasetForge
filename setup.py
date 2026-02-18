"""Setup configuration for DatasetForge."""

from setuptools import setup, find_packages
from pathlib import Path

long_description = Path("README.md").read_text(encoding="utf-8")

setup(
    name="datasetforge",
    version="1.0.0",
    author="Ayi NEDJIMI",
    author_email="contact@ayinedjimi-consultants.fr",
    description="Automated Dataset Creation & Publishing Pipeline for HuggingFace Hub",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/ayinedjimi/DatasetForge",
    project_urls={
        "Homepage": "https://ayinedjimi-consultants.fr",
        "Bug Tracker": "https://github.com/ayinedjimi/DatasetForge/issues",
        "Documentation": "https://github.com/ayinedjimi/DatasetForge#readme",
        "HuggingFace": "https://huggingface.co/AYI-NEDJIMI",
    },
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.9",
    install_requires=[
        "pydantic>=2.0.0",
        "requests>=2.28.0",
        "beautifulsoup4>=4.12.0",
        "pandas>=2.0.0",
        "huggingface_hub>=0.19.0",
        "pyyaml>=6.0.0",
    ],
    extras_require={
        "pdf": ["PyPDF2>=3.0.0", "pdfplumber>=0.10.0"],
        "datasets": ["datasets>=2.15.0"],
        "all": [
            "PyPDF2>=3.0.0",
            "pdfplumber>=0.10.0",
            "datasets>=2.15.0",
        ],
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "datasetforge=datasetforge.cli:main",
        ],
    },
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Text Processing",
    ],
    keywords="dataset huggingface scraping nlp pipeline etl instruction-tuning",
)
