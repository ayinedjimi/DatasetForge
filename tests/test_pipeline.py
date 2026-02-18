"""
Tests for DatasetForge pipeline module.

Author: Ayi NEDJIMI
"""

import json
import os
import tempfile

import pytest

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
from datasetforge.pipeline import DatasetPipeline


class TestDatasetConfig:
    """Tests for DatasetConfig model."""

    def test_default_config(self):
        config = DatasetConfig(name="test-dataset")
        assert config.name == "test-dataset"
        assert config.seed == 42
        assert config.split.train == 0.8
        assert config.split.validation == 0.1
        assert config.split.test == 0.1

    def test_custom_split(self):
        config = DatasetConfig(
            name="test",
            split=SplitRatio(train=0.7, validation=0.15, test=0.15),
        )
        assert config.split.train == 0.7
        assert config.split.validation == 0.15

    def test_invalid_split(self):
        with pytest.raises(ValueError):
            SplitRatio(train=0.5, validation=0.1, test=0.1)

    def test_config_serialization(self):
        config = DatasetConfig(name="test", description="A test dataset")
        data = config.model_dump()
        assert data["name"] == "test"
        restored = DatasetConfig(**data)
        assert restored.name == config.name


class TestDatasetEntry:
    """Tests for DatasetEntry model."""

    def test_basic_entry(self):
        entry = DatasetEntry(text="Hello world", source_url="https://example.com")
        assert entry.text == "Hello world"
        assert entry.source_url == "https://example.com"

    def test_qa_entry(self):
        entry = DatasetEntry(question="What is AI?", answer="Artificial Intelligence")
        assert entry.question == "What is AI?"
        assert entry.answer == "Artificial Intelligence"

    def test_instruction_entry(self):
        entry = DatasetEntry(
            instruction="Translate to French",
            input="Hello",
            output="Bonjour",
        )
        assert entry.instruction == "Translate to French"
        assert entry.output == "Bonjour"

    def test_to_alpaca(self):
        entry = DatasetEntry(
            instruction="Summarize", input="Long text", output="Short summary"
        )
        alpaca = entry.to_alpaca()
        assert alpaca["instruction"] == "Summarize"
        assert alpaca["input"] == "Long text"
        assert alpaca["output"] == "Short summary"

    def test_to_sharegpt(self):
        entry = DatasetEntry(instruction="Hello", output="Hi there!")
        sharegpt = entry.to_sharegpt()
        assert "conversations" in sharegpt
        assert len(sharegpt["conversations"]) == 2
        assert sharegpt["conversations"][0]["from"] == "human"
        assert sharegpt["conversations"][1]["from"] == "gpt"

    def test_to_chatml(self):
        entry = DatasetEntry(instruction="Hello", output="Hi!")
        chatml = entry.to_chatml(system_prompt="You are helpful.")
        assert "messages" in chatml
        assert len(chatml["messages"]) == 3
        assert chatml["messages"][0]["role"] == "system"
        assert chatml["messages"][1]["role"] == "user"
        assert chatml["messages"][2]["role"] == "assistant"

    def test_get_text_content(self):
        entry1 = DatasetEntry(text="Primary text")
        assert entry1.get_text_content() == "Primary text"

        entry2 = DatasetEntry(output="Output text")
        assert entry2.get_text_content() == "Output text"

        entry3 = DatasetEntry(answer="Answer text")
        assert entry3.get_text_content() == "Answer text"

    def test_word_count(self):
        entry = DatasetEntry(text="This is a simple test sentence with eight words")
        assert entry.word_count() == 9

    def test_empty_entry(self):
        entry = DatasetEntry()
        assert entry.get_text_content() == ""
        assert entry.word_count() == 0


class TestDatasetPipeline:
    """Tests for DatasetPipeline."""

    def _make_entries(self, n: int = 20) -> list:
        return [
            DatasetEntry(
                id=f"entry_{i}",
                text=f"This is test entry number {i} with enough content to pass validation "
                     f"and some additional words to make it longer for testing purposes. "
                     f"Entry {i} contains important information about topic {i % 5}.",
                source_url=f"https://example.com/page/{i}",
                source_type="web",
            )
            for i in range(n)
        ]

    def test_pipeline_init(self):
        config = DatasetConfig(name="test")
        pipeline = DatasetPipeline(config)
        assert len(pipeline._raw_entries) == 0

    def test_add_entries(self):
        config = DatasetConfig(name="test")
        pipeline = DatasetPipeline(config)
        entries = self._make_entries(10)
        pipeline.add_entries(entries)
        assert len(pipeline._raw_entries) == 10

    def test_add_texts(self):
        config = DatasetConfig(name="test")
        pipeline = DatasetPipeline(config)
        texts = ["Text one with enough content", "Text two with enough content"]
        pipeline.add_texts(texts)
        assert len(pipeline._raw_entries) == 2

    def test_add_qa_pairs(self):
        config = DatasetConfig(name="test")
        pipeline = DatasetPipeline(config)
        pairs = [("What is X?", "X is Y"), ("How does Z?", "Z works by...")]
        pipeline.add_qa_pairs(pairs)
        assert len(pipeline._raw_entries) == 2
        assert pipeline._raw_entries[0].question == "What is X?"

    def test_add_instructions(self):
        config = DatasetConfig(name="test")
        pipeline = DatasetPipeline(config)
        instructions = [
            {"instruction": "Translate", "input": "Hello", "output": "Bonjour"},
        ]
        pipeline.add_instructions(instructions)
        assert len(pipeline._raw_entries) == 1
        assert pipeline._raw_entries[0].instruction == "Translate"

    def test_clean(self):
        config = DatasetConfig(name="test")
        pipeline = DatasetPipeline(config)
        entries = [
            DatasetEntry(
                text="<p>Hello <b>world</b></p> &amp; more text with enough length for test"
            ),
        ]
        pipeline.add_entries(entries)
        pipeline.clean()
        cleaned = pipeline.get_entries()
        assert "<p>" not in cleaned[0].text
        assert "<b>" not in cleaned[0].text

    def test_deduplicate(self):
        config = DatasetConfig(
            name="test",
            transform=TransformConfig(deduplicate=True),
        )
        pipeline = DatasetPipeline(config)
        entries = [
            DatasetEntry(text="This is a duplicate text entry with enough words for testing purposes"),
            DatasetEntry(text="This is a duplicate text entry with enough words for testing purposes"),
            DatasetEntry(text="This is a completely different unique text entry for testing"),
        ]
        pipeline.add_entries(entries)
        pipeline.clean()
        pipeline.deduplicate()
        result = pipeline.get_entries()
        assert len(result) == 2

    def test_split(self):
        config = DatasetConfig(
            name="test",
            split=SplitRatio(train=0.6, validation=0.2, test=0.2),
        )
        pipeline = DatasetPipeline(config)
        entries = self._make_entries(100)
        pipeline.add_entries(entries)
        pipeline.clean()
        pipeline.split()
        train, val, test = pipeline.get_splits()
        assert len(train) + len(val) + len(test) == len(pipeline.get_entries())
        assert len(train) >= 50

    def test_compute_stats(self):
        config = DatasetConfig(name="test")
        pipeline = DatasetPipeline(config)
        entries = self._make_entries(20)
        pipeline.add_entries(entries)
        pipeline.clean()
        pipeline.split()
        pipeline.compute_stats()
        stats = pipeline.get_stats()
        assert stats is not None
        assert stats.total_entries == 20
        assert stats.total_words > 0
        assert stats.avg_words_per_entry > 0

    def test_export_local(self):
        config = DatasetConfig(name="test")
        pipeline = DatasetPipeline(config)
        entries = self._make_entries(10)
        pipeline.add_entries(entries)
        pipeline.clean()
        pipeline.format_instructions()
        pipeline.split()
        pipeline.compute_stats()

        with tempfile.TemporaryDirectory() as tmpdir:
            config.output_dir = tmpdir
            paths = pipeline.export_local(tmpdir)
            assert "train_jsonl" in paths
            assert os.path.exists(paths["train_jsonl"])

            with open(paths["train_jsonl"]) as f:
                lines = [l for l in f if l.strip()]
            assert len(lines) > 0

            first = json.loads(lines[0])
            assert "instruction" in first or "text" in first

    def test_validate(self):
        config = DatasetConfig(
            name="test",
            transform=TransformConfig(min_length=10, max_length=5000),
        )
        pipeline = DatasetPipeline(config)
        entries = [
            DatasetEntry(text="Short"),
            DatasetEntry(text="This is a valid entry with enough content for validation"),
            DatasetEntry(text=""),
        ]
        pipeline.add_entries(entries)
        pipeline.validate()
        valid = pipeline.get_entries()
        assert len(valid) <= 3

    def test_full_pipeline_execution(self):
        config = DatasetConfig(
            name="test-pipeline",
            transform=TransformConfig(
                output_format=DataFormat.ALPACA,
                deduplicate=True,
                anonymize=False,
            ),
        )
        pipeline = DatasetPipeline(config)
        entries = self._make_entries(30)
        pipeline.add_entries(entries)

        with tempfile.TemporaryDirectory() as tmpdir:
            config.output_dir = tmpdir
            result = pipeline.execute()
            assert result.success
            assert result.stats is not None
            assert result.stats.total_entries > 0

    def test_reset(self):
        config = DatasetConfig(name="test")
        pipeline = DatasetPipeline(config)
        pipeline.add_entries(self._make_entries(5))
        assert len(pipeline._raw_entries) == 5
        pipeline.reset()
        assert len(pipeline._raw_entries) == 0

    def test_pipeline_chaining(self):
        config = DatasetConfig(name="test")
        pipeline = DatasetPipeline(config)
        result = (
            pipeline
            .add_entries(self._make_entries(10))
            .clean()
            .deduplicate()
        )
        assert result is pipeline
        assert len(pipeline.get_entries()) > 0


class TestPipelineResult:
    """Tests for PipelineResult model."""

    def test_success_result(self):
        result = PipelineResult(
            success=True,
            dataset_name="test",
            stats=DatasetStats(total_entries=100, train_entries=80),
            output_path="/tmp/test",
            duration_sec=5.0,
        )
        assert result.success
        assert result.stats.total_entries == 100

    def test_failure_result(self):
        result = PipelineResult(
            success=False,
            dataset_name="test",
            errors=["Scraping failed", "No data"],
        )
        assert not result.success
        assert len(result.errors) == 2

    def test_serialization(self):
        result = PipelineResult(
            success=True,
            dataset_name="test",
            duration_sec=2.5,
        )
        data = result.model_dump()
        assert data["success"] is True
        restored = PipelineResult(**data)
        assert restored.dataset_name == "test"
