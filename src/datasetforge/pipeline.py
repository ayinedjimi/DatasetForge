"""
Complete dataset pipeline for DatasetForge.
Orchestrates scraping, cleaning, transformation, validation, splitting, and publishing.

Author: Ayi NEDJIMI
Website: https://ayinedjimi-consultants.fr
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from datasetforge.models import (
    DataFormat,
    DatasetConfig,
    DatasetEntry,
    DatasetStats,
    PipelineResult,
    PublishConfig,
    ScraperConfig,
    SourceType,
    SplitRatio,
    TransformConfig,
)
from datasetforge.scrapers import create_scraper
from datasetforge.transformers import (
    Anonymizer,
    Deduplicator,
    InstructionFormatter,
    QAPairGenerator,
    TextCleaner,
)
from datasetforge.publisher import HuggingFacePublisher

logger = logging.getLogger(__name__)


class PipelineError(Exception):
    """Raised when pipeline execution fails."""
    pass


class DatasetPipeline:
    """
    Complete dataset creation pipeline.
    
    Orchestrates the full workflow:
        1. Scraping from multiple sources (web, PDF, API, GitHub)
        2. Text cleaning and normalization
        3. Deduplication (exact + MinHash)
        4. Optional anonymization (PII removal)
        5. Format transformation (Alpaca, ShareGPT, ChatML, Q&A)
        6. Validation (schema, types, length)
        7. Train/val/test splitting
        8. Statistics computation
        9. Local export (JSON, JSONL, Parquet, CSV)
        10. HuggingFace Hub publishing
    
    Usage:
        >>> config = DatasetConfig(name="my-dataset")
        >>> pipeline = DatasetPipeline(config)
        >>> pipeline.add_entries(entries)
        >>> result = pipeline.execute()
    """

    def __init__(self, config: DatasetConfig):
        self.config = config
        self._raw_entries: List[DatasetEntry] = []
        self._processed_entries: List[DatasetEntry] = []
        self._train: List[DatasetEntry] = []
        self._val: List[DatasetEntry] = []
        self._test: List[DatasetEntry] = []
        self._stats: Optional[DatasetStats] = None
        self._errors: List[str] = []
        self._warnings: List[str] = []

        random.seed(config.seed)

    def add_entries(self, entries: List[DatasetEntry]) -> "DatasetPipeline":
        """Add pre-existing entries to the pipeline."""
        self._raw_entries.extend(entries)
        logger.info(f"Added {len(entries)} entries (total: {len(self._raw_entries)})")
        return self

    def add_texts(self, texts: List[str], source: str = "manual") -> "DatasetPipeline":
        """Add raw text strings as entries."""
        for i, text in enumerate(texts):
            entry = DatasetEntry(
                id=hashlib.md5(f"{source}_{i}_{text[:50]}".encode()).hexdigest()[:12],
                text=text,
                source_type=source,
                timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )
            self._raw_entries.append(entry)
        logger.info(f"Added {len(texts)} text entries (total: {len(self._raw_entries)})")
        return self

    def add_qa_pairs(
        self,
        pairs: List[Tuple[str, str]],
        source: str = "manual",
    ) -> "DatasetPipeline":
        """Add question-answer pairs."""
        for i, (question, answer) in enumerate(pairs):
            entry = DatasetEntry(
                id=hashlib.md5(f"qa_{i}_{question[:30]}".encode()).hexdigest()[:12],
                question=question,
                answer=answer,
                source_type=source,
                timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )
            self._raw_entries.append(entry)
        logger.info(f"Added {len(pairs)} Q&A pairs (total: {len(self._raw_entries)})")
        return self

    def add_instructions(
        self,
        instructions: List[Dict[str, str]],
        source: str = "manual",
    ) -> "DatasetPipeline":
        """Add instruction-formatted entries (dicts with instruction/input/output keys)."""
        for i, inst in enumerate(instructions):
            entry = DatasetEntry(
                id=hashlib.md5(f"inst_{i}".encode()).hexdigest()[:12],
                instruction=inst.get("instruction", ""),
                input=inst.get("input", ""),
                output=inst.get("output", ""),
                source_type=source,
                timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )
            self._raw_entries.append(entry)
        logger.info(f"Added {len(instructions)} instruction entries (total: {len(self._raw_entries)})")
        return self

    def scrape(self, scraper_config: Optional[ScraperConfig] = None) -> "DatasetPipeline":
        """Execute scraping step."""
        sc = scraper_config or self.config.scraper
        if sc is None:
            logger.warning("No scraper configuration provided, skipping scrape step")
            return self

        logger.info(f"Starting scraping ({sc.source_type})...")
        try:
            scraper = create_scraper(sc)
            entries = scraper.scrape()
            self._raw_entries.extend(entries)
            logger.info(f"Scraped {len(entries)} entries (total: {len(self._raw_entries)})")
        except Exception as e:
            error_msg = f"Scraping failed: {e}"
            logger.error(error_msg)
            self._errors.append(error_msg)

        return self

    def clean(self) -> "DatasetPipeline":
        """Execute text cleaning step."""
        logger.info(f"Cleaning {len(self._raw_entries)} entries...")
        cleaner = TextCleaner(self.config.transform)
        self._processed_entries = cleaner.transform(
            self._raw_entries if not self._processed_entries else self._processed_entries
        )
        return self

    def deduplicate(self) -> "DatasetPipeline":
        """Execute deduplication step."""
        if not self.config.transform.deduplicate:
            logger.info("Deduplication disabled, skipping")
            return self

        entries = self._processed_entries or self._raw_entries
        logger.info(f"Deduplicating {len(entries)} entries...")
        dedup = Deduplicator(
            threshold=self.config.transform.dedup_threshold,
            use_minhash=True,
        )
        self._processed_entries = dedup.transform(entries)
        return self

    def anonymize(self) -> "DatasetPipeline":
        """Execute anonymization step."""
        if not self.config.transform.anonymize:
            logger.info("Anonymization disabled, skipping")
            return self

        entries = self._processed_entries or self._raw_entries
        logger.info(f"Anonymizing {len(entries)} entries...")
        anon = Anonymizer()
        self._processed_entries = anon.transform(entries)
        return self

    def generate_qa_pairs(self) -> "DatasetPipeline":
        """Generate Q&A pairs from text entries."""
        entries = self._processed_entries or self._raw_entries
        logger.info(f"Generating Q&A pairs from {len(entries)} entries...")
        qa_gen = QAPairGenerator()
        qa_entries = qa_gen.transform(entries)
        self._processed_entries = qa_entries
        return self

    def format_instructions(self) -> "DatasetPipeline":
        """Format entries into instruction-tuning format."""
        entries = self._processed_entries or self._raw_entries
        output_format = DataFormat(self.config.transform.output_format)
        logger.info(f"Formatting {len(entries)} entries to {output_format} format...")
        formatter = InstructionFormatter(
            output_format=output_format,
            system_prompt=self.config.transform.system_prompt,
        )
        self._processed_entries = formatter.transform(entries)
        return self

    def validate(self) -> "DatasetPipeline":
        """Validate all entries."""
        entries = self._processed_entries or self._raw_entries
        logger.info(f"Validating {len(entries)} entries...")
        valid = []
        invalid_count = 0

        for entry in entries:
            issues = self._validate_entry(entry)
            if issues:
                invalid_count += 1
                self._warnings.extend(issues)
            else:
                valid.append(entry)

        self._processed_entries = valid
        if invalid_count > 0:
            logger.warning(f"Validation: {invalid_count} entries removed")
        logger.info(f"Validation complete: {len(valid)} valid entries")
        return self

    def _validate_entry(self, entry: DatasetEntry) -> List[str]:
        """Validate a single entry. Returns list of issues (empty = valid)."""
        issues = []
        text = entry.get_text_content()

        if not text or len(text.strip()) == 0:
            content_fields = [entry.instruction, entry.output, entry.question, entry.answer]
            has_content = any(f and len(f.strip()) > 0 for f in content_fields if f)
            if not has_content:
                issues.append(f"Entry {entry.id}: no text content")

        if text and len(text) < self.config.transform.min_length:
            issues.append(f"Entry {entry.id}: text too short ({len(text)} < {self.config.transform.min_length})")

        if text and len(text) > self.config.transform.max_length:
            issues.append(f"Entry {entry.id}: text too long ({len(text)} > {self.config.transform.max_length})")

        output_format = self.config.transform.output_format
        if output_format in ("alpaca", "instruction"):
            if not entry.instruction and not entry.question:
                if not entry.text:
                    issues.append(f"Entry {entry.id}: missing instruction/question for instruction format")

        if output_format == "qa_pairs":
            if not entry.question or not entry.answer:
                if not entry.text:
                    issues.append(f"Entry {entry.id}: missing question/answer for Q&A format")

        return issues

    def split(self) -> "DatasetPipeline":
        """Split entries into train/validation/test sets."""
        entries = list(self._processed_entries or self._raw_entries)
        random.shuffle(entries)

        n = len(entries)
        train_end = int(n * self.config.split.train)
        val_end = train_end + int(n * self.config.split.validation)

        self._train = entries[:train_end]
        self._val = entries[train_end:val_end]
        self._test = entries[val_end:]

        logger.info(
            f"Split: train={len(self._train)}, "
            f"val={len(self._val)}, test={len(self._test)}"
        )
        return self

    def compute_stats(self) -> "DatasetPipeline":
        """Compute dataset statistics."""
        all_entries = self._train + self._val + self._test
        if not all_entries:
            all_entries = self._processed_entries or self._raw_entries

        word_counts = []
        char_counts = []
        sources = set()
        languages = set()

        for entry in all_entries:
            text = entry.get_text_content()
            words = len(text.split())
            chars = len(text)
            word_counts.append(words)
            char_counts.append(chars)
            if entry.source_url:
                sources.add(entry.source_url)
            if entry.language:
                languages.add(entry.language)

        total_words = sum(word_counts) if word_counts else 0
        total_chars = sum(char_counts) if char_counts else 0
        n = len(all_entries)

        self._stats = DatasetStats(
            total_entries=n,
            train_entries=len(self._train),
            validation_entries=len(self._val),
            test_entries=len(self._test),
            total_words=total_words,
            total_characters=total_chars,
            avg_words_per_entry=round(total_words / n, 1) if n > 0 else 0,
            avg_chars_per_entry=round(total_chars / n, 1) if n > 0 else 0,
            min_words=min(word_counts) if word_counts else 0,
            max_words=max(word_counts) if word_counts else 0,
            unique_sources=len(sources),
            languages=sorted(languages) if languages else [],
            format=self.config.transform.output_format,
        )

        logger.info(
            f"Stats: {n} entries, {total_words} words, "
            f"avg {self._stats.avg_words_per_entry} words/entry"
        )
        return self

    def export_local(self, output_dir: Optional[str] = None) -> Dict[str, str]:
        """Export dataset to local files in multiple formats."""
        output_dir = output_dir or self.config.output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        paths = {}
        data_format = self.config.transform.output_format
        splits = {"train": self._train, "validation": self._val, "test": self._test}

        for split_name, entries in splits.items():
            if not entries:
                continue

            records = self._entries_to_records(entries, data_format)

            jsonl_path = os.path.join(output_dir, f"{split_name}.jsonl")
            with open(jsonl_path, "w", encoding="utf-8") as f:
                for record in records:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
            paths[f"{split_name}_jsonl"] = jsonl_path

            json_path = os.path.join(output_dir, f"{split_name}.json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(records, f, indent=2, ensure_ascii=False)
            paths[f"{split_name}_json"] = json_path

        try:
            import pandas as pd
            for split_name, entries in splits.items():
                if not entries:
                    continue
                records = self._entries_to_records(entries, data_format)
                df = pd.DataFrame(records)

                parquet_path = os.path.join(output_dir, f"{split_name}.parquet")
                df.to_parquet(parquet_path, index=False, compression="snappy")
                paths[f"{split_name}_parquet"] = parquet_path

                csv_path = os.path.join(output_dir, f"{split_name}.csv")
                df.to_csv(csv_path, index=False, encoding="utf-8")
                paths[f"{split_name}_csv"] = csv_path
        except ImportError:
            logger.debug("pandas not available, skipping parquet/csv export")

        if self._stats:
            stats_path = os.path.join(output_dir, "stats.json")
            with open(stats_path, "w", encoding="utf-8") as f:
                json.dump(self._stats.model_dump(), f, indent=2, default=str)
            paths["stats"] = stats_path

        logger.info(f"Exported {len(paths)} files to {output_dir}")
        return paths

    def _entries_to_records(self, entries: List[DatasetEntry], data_format: str) -> List[Dict]:
        """Convert entries to flat records."""
        records = []
        for entry in entries:
            if data_format in ("alpaca", "instruction"):
                record = entry.to_alpaca()
            elif data_format == "sharegpt":
                record = entry.to_sharegpt()
                if "conversations" in record and isinstance(record["conversations"], list):
                    record["conversations"] = json.dumps(record["conversations"], ensure_ascii=False)
            elif data_format == "chatml":
                record = entry.to_chatml()
                if "messages" in record and isinstance(record["messages"], list):
                    record["messages"] = json.dumps(record["messages"], ensure_ascii=False)
            elif data_format == "qa_pairs":
                record = {"question": entry.question or "", "answer": entry.answer or ""}
            else:
                record = {"text": entry.text or entry.get_text_content()}

            if entry.source_url:
                record["source"] = entry.source_url
            records.append(record)
        return records

    def publish(self, publish_config: Optional[PublishConfig] = None) -> Optional[str]:
        """Publish dataset to HuggingFace Hub."""
        pc = publish_config or self.config.publish
        if pc is None:
            logger.warning("No publish configuration, skipping")
            return None

        publisher = HuggingFacePublisher(pc)
        try:
            url = publisher.publish(
                train_entries=self._train,
                val_entries=self._val if self._val else None,
                test_entries=self._test if self._test else None,
                stats=self._stats,
                data_format=self.config.transform.output_format,
            )
            return url
        except Exception as e:
            error_msg = f"Publishing failed: {e}"
            logger.error(error_msg)
            self._errors.append(error_msg)
            return None

    def execute(self) -> PipelineResult:
        """
        Execute the complete pipeline.
        
        Steps:
            1. Scrape (if configured)
            2. Clean
            3. Deduplicate
            4. Anonymize (if configured)
            5. Generate Q&A pairs (if format is qa_pairs)
            6. Format instructions
            7. Validate
            8. Split
            9. Compute stats
            10. Export locally
            11. Publish (if configured)
        """
        start_time = time.time()
        logger.info(f"Starting pipeline: {self.config.name}")

        if self.config.scraper:
            self.scrape()

        if not self._raw_entries:
            return PipelineResult(
                success=False,
                dataset_name=self.config.name,
                errors=["No entries to process"],
                duration_sec=time.time() - start_time,
            )

        self.clean()
        self.deduplicate()
        self.anonymize()

        output_format = DataFormat(self.config.transform.output_format)
        if output_format == DataFormat.QA_PAIRS:
            self.generate_qa_pairs()
        else:
            self.format_instructions()

        self.validate()
        self.split()
        self.compute_stats()

        export_paths = self.export_local()

        hub_url = None
        if self.config.publish:
            hub_url = self.publish()

        duration = time.time() - start_time

        result = PipelineResult(
            success=len(self._errors) == 0,
            dataset_name=self.config.name,
            stats=self._stats,
            output_path=self.config.output_dir,
            hub_url=hub_url,
            errors=self._errors,
            warnings=self._warnings[:50],
            duration_sec=round(duration, 2),
        )

        logger.info(
            f"Pipeline complete: {self._stats.total_entries if self._stats else 0} entries "
            f"in {duration:.1f}s ({len(self._errors)} errors)"
        )
        return result

    def get_entries(self) -> List[DatasetEntry]:
        """Get current processed entries."""
        return self._processed_entries or self._raw_entries

    def get_stats(self) -> Optional[DatasetStats]:
        """Get computed statistics."""
        return self._stats

    def get_splits(self) -> Tuple[List[DatasetEntry], List[DatasetEntry], List[DatasetEntry]]:
        """Get train/val/test splits."""
        return self._train, self._val, self._test

    def reset(self) -> "DatasetPipeline":
        """Reset pipeline state."""
        self._raw_entries.clear()
        self._processed_entries.clear()
        self._train.clear()
        self._val.clear()
        self._test.clear()
        self._stats = None
        self._errors.clear()
        self._warnings.clear()
        return self
