"""
HuggingFace Hub publisher for DatasetForge.
Creates dataset cards, uploads parquet files, manages versioning.

Author: Ayi NEDJIMI
Website: https://ayinedjimi-consultants.fr
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from datasetforge.models import DatasetEntry, DatasetStats, PublishConfig

logger = logging.getLogger(__name__)


class PublishError(Exception):
    """Raised when publishing fails."""
    pass


class HuggingFacePublisher:
    """
    Publisher for HuggingFace Hub datasets.
    
    Features:
        - Automatic dataset card generation (YAML metadata + description)
        - Parquet file upload with compression
        - Versioning support
        - Automatic tagging
        - Bilingual descriptions (FR/EN)
        - Preview data generation
    
    Usage:
        >>> publisher = HuggingFacePublisher(config)
        >>> publisher.publish(entries, stats)
    """

    CARD_TEMPLATE = """---
{yaml_metadata}
---

# {title}

{description}

## Dataset Details

| Property | Value |
|----------|-------|
| **Entries** | {total_entries} |
| **Train** | {train_entries} |
| **Validation** | {val_entries} |
| **Test** | {test_entries} |
| **Avg Words/Entry** | {avg_words} |
| **Format** | {format} |
| **License** | {license} |
| **Created** | {created_at} |

## Languages / Langues

{languages}

## Usage / Utilisation

```python
from datasets import load_dataset

dataset = load_dataset("{repo_id}")
print(dataset)
print(dataset["train"][0])
```

## Data Format / Format des Donnees

{format_description}

## Sample / Exemple

```json
{sample_json}
```

## Source

Created with [DatasetForge](https://github.com/ayinedjimi/DatasetForge) by [Ayi NEDJIMI](https://ayinedjimi-consultants.fr)

[![Website](https://img.shields.io/badge/Website-ayinedjimi--consultants.fr-blue)](https://ayinedjimi-consultants.fr)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-AYI--NEDJIMI-yellow?logo=huggingface)](https://huggingface.co/AYI-NEDJIMI)
"""

    FORMAT_DESCRIPTIONS = {
        "alpaca": (
            "### Alpaca Format\n"
            "Each entry has `instruction`, `input`, and `output` fields.\n\n"
            "### Format Alpaca\n"
            "Chaque entree a les champs `instruction`, `input`, et `output`."
        ),
        "instruction": (
            "### Instruction Format\n"
            "Each entry has `instruction`, `input`, and `output` fields.\n\n"
            "### Format Instruction\n"
            "Chaque entree a les champs `instruction`, `input`, et `output`."
        ),
        "sharegpt": (
            "### ShareGPT Format\n"
            "Each entry has a `conversations` field with alternating human/gpt turns.\n\n"
            "### Format ShareGPT\n"
            "Chaque entree a un champ `conversations` avec des tours human/gpt alternes."
        ),
        "chatml": (
            "### ChatML Format\n"
            "Each entry has a `messages` field with system/user/assistant roles.\n\n"
            "### Format ChatML\n"
            "Chaque entree a un champ `messages` avec les roles system/user/assistant."
        ),
        "qa_pairs": (
            "### Q&A Format\n"
            "Each entry has `question` and `answer` fields.\n\n"
            "### Format Q&R\n"
            "Chaque entree a les champs `question` et `answer`."
        ),
        "raw": (
            "### Raw Text Format\n"
            "Each entry has a `text` field with raw content.\n\n"
            "### Format Texte Brut\n"
            "Chaque entree a un champ `text` avec le contenu brut."
        ),
    }

    def __init__(self, config: PublishConfig):
        self.config = config
        self._hub_api = None

    def _get_hub_api(self):
        """Get or initialize HuggingFace Hub API."""
        if self._hub_api is None:
            from huggingface_hub import HfApi
            self._hub_api = HfApi(token=self.config.token)
        return self._hub_api

    def _generate_yaml_metadata(self, stats: DatasetStats) -> str:
        """Generate YAML front-matter for dataset card."""
        metadata = {
            "language": self.config.language,
            "license": self.config.license_id,
            "task_categories": self.config.task_categories,
            "tags": self.config.tags + ["datasetforge", "ayi-nedjimi"],
            "pretty_name": self.config.repo_id.split("/")[-1].replace("-", " ").title(),
        }

        if self.config.size_category:
            metadata["size_categories"] = [self.config.size_category]
        elif stats:
            n = stats.total_entries
            if n < 1000:
                metadata["size_categories"] = ["n<1K"]
            elif n < 10000:
                metadata["size_categories"] = ["1K<n<10K"]
            elif n < 100000:
                metadata["size_categories"] = ["10K<n<100K"]
            elif n < 1000000:
                metadata["size_categories"] = ["100K<n<1M"]
            else:
                metadata["size_categories"] = ["1M<n<10M"]

        import yaml
        return yaml.dump(metadata, default_flow_style=False, allow_unicode=True).strip()

    def _generate_dataset_card(
        self,
        stats: DatasetStats,
        entries: List[DatasetEntry],
        data_format: str = "instruction",
    ) -> str:
        """Generate a complete dataset card."""
        description_parts = []
        if self.config.description_en:
            description_parts.append(f"## English\n\n{self.config.description_en}")
        if self.config.description_fr:
            description_parts.append(f"## Francais\n\n{self.config.description_fr}")
        if not description_parts:
            description_parts.append(
                f"A dataset created with DatasetForge containing {stats.total_entries} entries."
            )
        description = "\n\n".join(description_parts)

        lang_str = ", ".join(self.config.language)

        sample = {}
        if entries:
            sample_entry = entries[0]
            if data_format in ("alpaca", "instruction"):
                sample = sample_entry.to_alpaca()
            elif data_format == "sharegpt":
                sample = sample_entry.to_sharegpt()
            elif data_format == "chatml":
                sample = sample_entry.to_chatml()
            elif data_format == "qa_pairs":
                sample = {"question": sample_entry.question, "answer": sample_entry.answer}
            else:
                sample = {"text": (sample_entry.text or "")[:500]}

        sample_json = json.dumps(sample, indent=2, ensure_ascii=False, default=str)
        if len(sample_json) > 1000:
            sample_json = sample_json[:997] + "..."

        try:
            yaml_meta = self._generate_yaml_metadata(stats)
        except ImportError:
            yaml_meta = f"language: {self.config.language}\nlicense: {self.config.license_id}"

        format_desc = self.FORMAT_DESCRIPTIONS.get(data_format, self.FORMAT_DESCRIPTIONS["raw"])

        return self.CARD_TEMPLATE.format(
            yaml_metadata=yaml_meta,
            title=self.config.repo_id.split("/")[-1].replace("-", " ").title(),
            description=description,
            total_entries=stats.total_entries,
            train_entries=stats.train_entries,
            val_entries=stats.validation_entries,
            test_entries=stats.test_entries,
            avg_words=f"{stats.avg_words_per_entry:.1f}",
            format=data_format,
            license=self.config.license_id,
            created_at=stats.created_at,
            languages=lang_str,
            repo_id=self.config.repo_id,
            format_description=format_desc,
            sample_json=sample_json,
        )

    def _entries_to_records(self, entries: List[DatasetEntry], data_format: str) -> List[Dict]:
        """Convert entries to flat dictionaries for DataFrame conversion."""
        records = []
        for entry in entries:
            if data_format in ("alpaca", "instruction"):
                record = entry.to_alpaca()
            elif data_format == "sharegpt":
                record = entry.to_sharegpt()
                if "conversations" in record:
                    record["conversations"] = json.dumps(record["conversations"], ensure_ascii=False)
            elif data_format == "chatml":
                record = entry.to_chatml()
                if "messages" in record:
                    record["messages"] = json.dumps(record["messages"], ensure_ascii=False)
            elif data_format == "qa_pairs":
                record = {"question": entry.question or "", "answer": entry.answer or ""}
            else:
                record = {"text": entry.text or entry.get_text_content()}

            if entry.source_url:
                record["source_url"] = entry.source_url
            if entry.id:
                record["id"] = entry.id

            records.append(record)
        return records

    def publish(
        self,
        train_entries: List[DatasetEntry],
        val_entries: Optional[List[DatasetEntry]] = None,
        test_entries: Optional[List[DatasetEntry]] = None,
        stats: Optional[DatasetStats] = None,
        data_format: str = "instruction",
    ) -> str:
        """
        Publish dataset to HuggingFace Hub.
        
        Args:
            train_entries: Training split entries
            val_entries: Validation split entries (optional)
            test_entries: Test split entries (optional)
            stats: Dataset statistics
            data_format: Output format for records
        
        Returns:
            URL of the published dataset
        """
        import pandas as pd
        from huggingface_hub import HfApi

        api = self._get_hub_api()

        logger.info(f"Creating/updating repository: {self.config.repo_id}")
        try:
            api.create_repo(
                repo_id=self.config.repo_id,
                repo_type="dataset",
                private=self.config.private,
                exist_ok=True,
            )
        except Exception as e:
            logger.warning(f"Repo creation: {e}")

        all_entries = list(train_entries)
        if val_entries:
            all_entries.extend(val_entries)
        if test_entries:
            all_entries.extend(test_entries)

        if stats is None:
            stats = DatasetStats(
                total_entries=len(all_entries),
                train_entries=len(train_entries),
                validation_entries=len(val_entries) if val_entries else 0,
                test_entries=len(test_entries) if test_entries else 0,
                format=data_format,
            )

        card_content = self._generate_dataset_card(stats, all_entries, data_format)

        with tempfile.TemporaryDirectory(prefix="datasetforge_pub_") as tmpdir:
            readme_path = os.path.join(tmpdir, "README.md")
            with open(readme_path, "w", encoding="utf-8") as f:
                f.write(card_content)

            splits = {"train": train_entries}
            if val_entries:
                splits["validation"] = val_entries
            if test_entries:
                splits["test"] = test_entries

            parquet_paths = []
            for split_name, split_entries in splits.items():
                if not split_entries:
                    continue
                records = self._entries_to_records(split_entries, data_format)
                df = pd.DataFrame(records)
                parquet_path = os.path.join(tmpdir, f"{split_name}.parquet")
                df.to_parquet(parquet_path, index=False, compression="snappy")
                parquet_paths.append((split_name, parquet_path))
                logger.info(f"Created {split_name}.parquet ({len(records)} records)")

            logger.info(f"Uploading to {self.config.repo_id}...")
            api.upload_file(
                path_or_fileobj=readme_path,
                path_in_repo="README.md",
                repo_id=self.config.repo_id,
                repo_type="dataset",
                commit_message=f"{self.config.commit_message} - Update README",
            )

            for split_name, parquet_path in parquet_paths:
                api.upload_file(
                    path_or_fileobj=parquet_path,
                    path_in_repo=f"data/{split_name}.parquet",
                    repo_id=self.config.repo_id,
                    repo_type="dataset",
                    commit_message=f"{self.config.commit_message} - Upload {split_name} split",
                )

        hub_url = f"https://huggingface.co/datasets/{self.config.repo_id}"
        logger.info(f"Dataset published: {hub_url}")
        return hub_url

    def update_card_only(
        self,
        stats: DatasetStats,
        entries: List[DatasetEntry],
        data_format: str = "instruction",
    ) -> str:
        """Update only the dataset card without re-uploading data."""
        api = self._get_hub_api()
        card_content = self._generate_dataset_card(stats, entries, data_format)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False, encoding="utf-8") as f:
            f.write(card_content)
            temp_path = f.name

        try:
            api.upload_file(
                path_or_fileobj=temp_path,
                path_in_repo="README.md",
                repo_id=self.config.repo_id,
                repo_type="dataset",
                commit_message="Update dataset card",
            )
        finally:
            os.unlink(temp_path)

        return f"https://huggingface.co/datasets/{self.config.repo_id}"
