"""
DatasetForge - Automated Dataset Creation & Publishing Pipeline
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A complete pipeline for scraping, transforming, validating, and publishing
datasets to HuggingFace Hub.

Author: Ayi NEDJIMI
Website: https://ayinedjimi-consultants.fr
HuggingFace: https://huggingface.co/AYI-NEDJIMI

Usage:
    >>> from datasetforge import DatasetPipeline
    >>> pipeline = DatasetPipeline(name="my-dataset")
    >>> pipeline.scrape(url="https://example.com")
    >>> pipeline.transform(format="instruction")
    >>> pipeline.publish(repo_id="AYI-NEDJIMI/my-dataset")
"""

__version__ = "1.0.0"
__author__ = "Ayi NEDJIMI"
__email__ = "contact@ayinedjimi-consultants.fr"
__url__ = "https://github.com/ayinedjimi/DatasetForge"
__license__ = "MIT"

from datasetforge.models import (
    DatasetConfig,
    DatasetEntry,
    DatasetStats,
    ScraperConfig,
    TransformConfig,
    PublishConfig,
    PipelineResult,
)
from datasetforge.pipeline import DatasetPipeline
from datasetforge.scrapers import WebScraper, PDFScraper, APIScraper, GitHubScraper
from datasetforge.transformers import (
    QAPairGenerator,
    InstructionFormatter,
    Deduplicator,
    Anonymizer,
    TextCleaner,
)
from datasetforge.publisher import HuggingFacePublisher

__all__ = [
    "DatasetPipeline",
    "WebScraper",
    "PDFScraper",
    "APIScraper",
    "GitHubScraper",
    "QAPairGenerator",
    "InstructionFormatter",
    "Deduplicator",
    "Anonymizer",
    "TextCleaner",
    "HuggingFacePublisher",
    "DatasetConfig",
    "DatasetEntry",
    "DatasetStats",
    "ScraperConfig",
    "TransformConfig",
    "PublishConfig",
    "PipelineResult",
]
