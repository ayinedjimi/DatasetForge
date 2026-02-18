<div align="center">

# DatasetForge

### Automated Dataset Creation & Publishing Pipeline

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)](https://python.org)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Hub-yellow?logo=huggingface)](https://huggingface.co/AYI-NEDJIMI)
[![Datasets](https://img.shields.io/badge/Datasets-Compatible-orange?logo=huggingface)](https://huggingface.co/docs/datasets)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![GitHub](https://img.shields.io/badge/GitHub-ayinedjimi-181717?logo=github)](https://github.com/ayinedjimi)

**Scrape, clean, transform, validate, and publish datasets to HuggingFace Hub in one pipeline.**

[English](#english) | [Francais](#francais)

---

</div>

## English

### Overview

**DatasetForge** is a complete end-to-end pipeline for creating high-quality datasets for LLM fine-tuning. It handles everything from data collection (web scraping, PDF extraction, API fetching, GitHub scraping) through cleaning, deduplication, anonymization, and format transformation to HuggingFace Hub publishing.

### Architecture

```
+----------------------------------------------------------------------+
|                        DatasetForge CLI                               |
|  datasetforge scrape | transform | validate | publish | stats         |
+----------------------------------------------------------------------+
                            |
                            v
+----------------------------------------------------------------------+
|                      DatasetPipeline                                  |
|  Orchestrates all stages with config-driven execution                 |
+----------------------------------------------------------------------+
     |            |              |             |              |
     v            v              v             v              v
+---------+ +-----------+ +------------+ +-----------+ +-----------+
| Scrapers| | Cleaners  | | Transformers| | Validator | | Publisher |
|         | |           | |            | |           | |           |
| - Web   | | - HTML    | | - QA Gen   | | - Schema  | | - Card    |
| - PDF   | | - Unicode | | - Alpaca   | | - Types   | | - Parquet |
| - API   | | - Dedup   | | - ShareGPT | | - Length   | | - Version |
| - GitHub| | - PII     | | - ChatML   | | - Format  | | - Tags    |
+---------+ +-----------+ +------------+ +-----------+ +-----------+
     |                                                        |
     v                                                        v
+-------------------+                          +--------------------+
| Data Sources      |                          | HuggingFace Hub    |
| Web, PDF, API,    |                          | datasets/user/name |
| GitHub repos      |                          +--------------------+
+-------------------+
```

### Key Features

- **Multi-Source Scraping**: Web (BeautifulSoup + robots.txt), PDF, REST API, GitHub
- **Smart Cleaning**: HTML stripping, unicode normalization, whitespace cleanup
- **Deduplication**: Exact hash + MinHash LSH near-duplicate detection
- **PII Anonymization**: Email, phone, SSN, credit card, IP detection & masking
- **Format Support**: Alpaca, ShareGPT, ChatML, Q&A pairs, raw text
- **Auto Q&A Generation**: Heading-based, paragraph-based, sentence-based
- **Train/Val/Test Split**: Configurable ratios with random seed
- **HuggingFace Publishing**: Auto dataset card, parquet upload, versioning
- **Comprehensive Stats**: Word counts, character counts, source tracking

### Installation

```bash
git clone https://github.com/ayinedjimi/DatasetForge.git
cd DatasetForge

# Basic install
pip install -e .

# With PDF support
pip install -e ".[pdf]"

# Full install
pip install -e ".[all]"
```

### Quick Start

```bash
# Scrape web pages
datasetforge scrape https://example.com https://docs.example.com --follow-links

# Transform to Alpaca format
datasetforge transform scraped.jsonl --format alpaca --anonymize

# Validate dataset
datasetforge validate datasets/train.jsonl --format instruction

# Publish to HuggingFace Hub
datasetforge publish datasets/train.json --repo-id AYI-NEDJIMI/my-dataset

# Show statistics
datasetforge stats datasets/train.jsonl
```

### Python API

```python
from datasetforge import DatasetPipeline
from datasetforge.models import (
    DatasetConfig, ScraperConfig, TransformConfig,
    PublishConfig, DataFormat, SourceType
)

# Configure pipeline
config = DatasetConfig(
    name="my-custom-dataset",
    scraper=ScraperConfig(
        source_type=SourceType.WEB,
        urls=["https://docs.example.com"],
        max_pages=50,
        follow_links=True,
    ),
    transform=TransformConfig(
        output_format=DataFormat.ALPACA,
        deduplicate=True,
        anonymize=True,
    ),
    publish=PublishConfig(
        repo_id="AYI-NEDJIMI/my-dataset",
        token="hf_...",
        description_en="A curated dataset for instruction tuning",
        description_fr="Un dataset pour le fine-tuning d'instructions",
    ),
)

# Execute full pipeline
pipeline = DatasetPipeline(config)
result = pipeline.execute()

print(f"Created {result.stats.total_entries} entries")
print(f"Published: {result.hub_url}")
```

### Manual Data Entry

```python
from datasetforge import DatasetPipeline
from datasetforge.models import DatasetConfig

pipeline = DatasetPipeline(DatasetConfig(name="manual-dataset"))

# Add Q&A pairs
pipeline.add_qa_pairs([
    ("What is Python?", "Python is a programming language."),
    ("What is AI?", "AI stands for Artificial Intelligence."),
])

# Add instruction data
pipeline.add_instructions([
    {"instruction": "Translate to French", "input": "Hello", "output": "Bonjour"},
])

# Process and export
pipeline.clean().deduplicate().format_instructions().split().compute_stats()
pipeline.export_local("./my-dataset")
```

### Supported Formats

| Format | Description | Fields |
|--------|-------------|--------|
| `alpaca` | Alpaca/Stanford format | instruction, input, output |
| `sharegpt` | ShareGPT conversation | conversations [{from, value}] |
| `chatml` | ChatML messages | messages [{role, content}] |
| `qa_pairs` | Question-Answer | question, answer |
| `raw` | Raw text | text |

### CLI Commands

| Command | Description |
|---------|-------------|
| `datasetforge scrape <urls>` | Scrape data from web/PDF/API/GitHub |
| `datasetforge transform <file>` | Transform and clean dataset |
| `datasetforge validate <file>` | Validate dataset entries |
| `datasetforge publish <file>` | Publish to HuggingFace Hub |
| `datasetforge stats <file>` | Display dataset statistics |

### Example Datasets by AYI-NEDJIMI

Explore datasets created with DatasetForge on HuggingFace:
[https://huggingface.co/AYI-NEDJIMI](https://huggingface.co/AYI-NEDJIMI)

---

## Francais

### Presentation

**DatasetForge** est un pipeline complet de creation de datasets de haute qualite pour le fine-tuning de LLM. Il gere tout, de la collecte de donnees (web scraping, extraction PDF, APIs, GitHub) au nettoyage, deduplication, anonymisation et publication sur HuggingFace Hub.

### Fonctionnalites

- **Scraping Multi-Sources** : Web (BeautifulSoup + robots.txt), PDF, API REST, GitHub
- **Nettoyage Intelligent** : Suppression HTML, normalisation unicode, nettoyage espaces
- **Deduplication** : Hash exact + MinHash LSH pour les quasi-doublons
- **Anonymisation PII** : Detection et masquage d'emails, telephones, numeros de securite sociale
- **Formats Supportes** : Alpaca, ShareGPT, ChatML, paires Q&R, texte brut
- **Generation Q&R Auto** : Basee sur les titres, paragraphes, phrases
- **Split Train/Val/Test** : Ratios configurables avec graine aleatoire
- **Publication HuggingFace** : Carte dataset auto, upload parquet, versioning

### Demarrage Rapide

```bash
git clone https://github.com/ayinedjimi/DatasetForge.git
cd DatasetForge
pip install -e ".[all]"

# Scraper des pages web
datasetforge scrape https://example.com --follow-links

# Transformer au format Alpaca
datasetforge transform scraped.jsonl --format alpaca

# Publier sur HuggingFace
datasetforge publish train.json --repo-id AYI-NEDJIMI/mon-dataset
```

### Utilisation Python

```python
from datasetforge import DatasetPipeline
from datasetforge.models import DatasetConfig, TransformConfig, DataFormat

config = DatasetConfig(
    name="mon-dataset",
    transform=TransformConfig(output_format=DataFormat.ALPACA),
)

pipeline = DatasetPipeline(config)
pipeline.add_qa_pairs([
    ("Qu'est-ce que Python?", "Python est un langage de programmation."),
])
result = pipeline.execute()
print(f"Cree {result.stats.total_entries} entrees")
```

---

<div align="center">

### Author / Auteur

**Ayi NEDJIMI**

[![Website](https://img.shields.io/badge/Website-ayinedjimi--consultants.fr-blue?style=for-the-badge)](https://ayinedjimi-consultants.fr)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-AYI--NEDJIMI-yellow?style=for-the-badge&logo=huggingface)](https://huggingface.co/AYI-NEDJIMI)
[![GitHub](https://img.shields.io/badge/GitHub-ayinedjimi-181717?style=for-the-badge&logo=github)](https://github.com/ayinedjimi)

*Professional AI/ML Engineering & Consulting*

</div>
