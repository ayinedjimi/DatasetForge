"""
Tests for DatasetForge transformers module.

Author: Ayi NEDJIMI
"""

import pytest

from datasetforge.models import DataFormat, DatasetEntry, TransformConfig
from datasetforge.transformers import (
    Anonymizer,
    Deduplicator,
    InstructionFormatter,
    QAPairGenerator,
    TextCleaner,
)


class TestTextCleaner:
    """Tests for TextCleaner transformer."""

    def _make_config(self, **kwargs):
        defaults = {"strip_html": True, "normalize_unicode": True, "min_length": 5, "max_length": 10000}
        defaults.update(kwargs)
        return TransformConfig(**defaults)

    def test_strip_html_tags(self):
        config = self._make_config()
        cleaner = TextCleaner(config)
        entries = [DatasetEntry(text="<p>Hello <b>world</b></p> this is a test with enough words")]
        result = cleaner.transform(entries)
        assert len(result) == 1
        assert "<p>" not in result[0].text
        assert "<b>" not in result[0].text
        assert "Hello" in result[0].text

    def test_html_entities(self):
        config = self._make_config()
        cleaner = TextCleaner(config)
        entries = [DatasetEntry(text="Tom &amp; Jerry are &lt;friends&gt; in the show")]
        result = cleaner.transform(entries)
        assert "&amp;" not in result[0].text
        assert "&lt;" not in result[0].text

    def test_unicode_normalization(self):
        config = self._make_config()
        cleaner = TextCleaner(config)
        entries = [DatasetEntry(text="caf\u00e9 na\u00efve re\u0301sume\u0301 enough text for the test")]
        result = cleaner.transform(entries)
        assert len(result) == 1

    def test_whitespace_normalization(self):
        config = self._make_config()
        cleaner = TextCleaner(config)
        entries = [DatasetEntry(text="Hello    world\n\n\n\nThis   is    a    test    for    spaces")]
        result = cleaner.transform(entries)
        assert "    " not in result[0].text

    def test_min_length_filter(self):
        config = self._make_config(min_length=50)
        cleaner = TextCleaner(config)
        entries = [
            DatasetEntry(text="Short"),
            DatasetEntry(text="This is a long enough text that should pass the minimum length filter easily"),
        ]
        result = cleaner.transform(entries)
        assert len(result) == 1

    def test_max_length_truncation(self):
        config = self._make_config(max_length=100)
        cleaner = TextCleaner(config)
        long_text = "A " * 200
        entries = [DatasetEntry(text=long_text)]
        result = cleaner.transform(entries)
        assert len(result[0].text) <= 100

    def test_url_removal(self):
        config = self._make_config()
        cleaner = TextCleaner(config, remove_urls=True)
        entries = [DatasetEntry(text="Visit https://example.com for more information about this topic")]
        result = cleaner.transform(entries)
        assert "https://example.com" not in result[0].text
        assert "[URL]" in result[0].text

    def test_email_removal(self):
        config = self._make_config()
        cleaner = TextCleaner(config, remove_emails=True)
        entries = [DatasetEntry(text="Contact us at user@example.com for details about the project")]
        result = cleaner.transform(entries)
        assert "user@example.com" not in result[0].text
        assert "[EMAIL]" in result[0].text


class TestDeduplicator:
    """Tests for Deduplicator transformer."""

    def test_exact_dedup(self):
        dedup = Deduplicator(use_minhash=False)
        entries = [
            DatasetEntry(text="This is entry A with enough content for dedup testing"),
            DatasetEntry(text="This is entry A with enough content for dedup testing"),
            DatasetEntry(text="This is entry B which is completely different and unique"),
        ]
        result = dedup.transform(entries)
        assert len(result) == 2
        assert dedup.duplicates_found == 1

    def test_near_dedup_minhash(self):
        dedup = Deduplicator(threshold=0.8, use_minhash=True)
        entries = [
            DatasetEntry(text="The quick brown fox jumps over the lazy dog in the park"),
            DatasetEntry(text="The quick brown fox jumps over the lazy dog in the yard"),
            DatasetEntry(text="A completely different sentence about machine learning and AI"),
        ]
        result = dedup.transform(entries)
        assert len(result) >= 2

    def test_no_dedup_needed(self):
        dedup = Deduplicator()
        entries = [
            DatasetEntry(text="First completely unique entry for deduplication test"),
            DatasetEntry(text="Second entry that is entirely different from the first one"),
            DatasetEntry(text="Third unique piece of content with its own meaning and context"),
        ]
        result = dedup.transform(entries)
        assert len(result) == 3
        assert dedup.duplicates_found == 0

    def test_empty_input(self):
        dedup = Deduplicator()
        result = dedup.transform([])
        assert len(result) == 0

    def test_single_entry(self):
        dedup = Deduplicator()
        entries = [DatasetEntry(text="Single entry with no duplicates possible")]
        result = dedup.transform(entries)
        assert len(result) == 1


class TestAnonymizer:
    """Tests for Anonymizer transformer."""

    def test_email_anonymization(self):
        anon = Anonymizer()
        entries = [DatasetEntry(text="Contact john@example.com for information about the project")]
        result = anon.transform(entries)
        assert "john@example.com" not in result[0].text
        assert "[EMAIL]" in result[0].text

    def test_phone_anonymization(self):
        anon = Anonymizer()
        entries = [DatasetEntry(text="Call us at 555-123-4567 for support and assistance today")]
        result = anon.transform(entries)
        assert "555-123-4567" not in result[0].text
        assert "[PHONE]" in result[0].text

    def test_ssn_anonymization(self):
        anon = Anonymizer()
        entries = [DatasetEntry(text="His SSN is 123-45-6789 and should be kept private always")]
        result = anon.transform(entries)
        assert "123-45-6789" not in result[0].text
        assert "[SSN]" in result[0].text

    def test_ip_anonymization(self):
        anon = Anonymizer()
        entries = [DatasetEntry(text="Server IP is 192.168.1.100 which should be hidden from public")]
        result = anon.transform(entries)
        assert "192.168.1.100" not in result[0].text
        assert "[IP_ADDRESS]" in result[0].text

    def test_multiple_pii(self):
        anon = Anonymizer()
        entries = [DatasetEntry(
            text="Email john@test.com, call 555-111-2222, SSN 111-22-3333 please keep safe"
        )]
        result = anon.transform(entries)
        assert "[EMAIL]" in result[0].text
        assert "[PHONE]" in result[0].text
        assert "[SSN]" in result[0].text
        assert anon.pii_count >= 3

    def test_no_pii(self):
        anon = Anonymizer()
        entries = [DatasetEntry(text="This text contains no personal information whatsoever")]
        result = anon.transform(entries)
        assert result[0].text == "This text contains no personal information whatsoever"
        assert anon.pii_count == 0


class TestQAPairGenerator:
    """Tests for QAPairGenerator."""

    def test_heading_qa(self):
        gen = QAPairGenerator()
        entries = [DatasetEntry(
            text="# Introduction\n\nThis is the introduction section with enough text.\n\n"
                 "# Methods\n\nThese are the methods used in this research project."
        )]
        result = gen.transform(entries)
        assert len(result) >= 2

    def test_paragraph_qa(self):
        gen = QAPairGenerator()
        entries = [DatasetEntry(
            text="Machine learning is a branch of artificial intelligence. "
                 "It focuses on building systems that learn from data.\n\n"
                 "Deep learning is a subset of machine learning. "
                 "It uses neural networks with many layers for complex tasks."
        )]
        result = gen.transform(entries)
        assert len(result) >= 1

    def test_empty_text(self):
        gen = QAPairGenerator()
        entries = [DatasetEntry(text="")]
        result = gen.transform(entries)
        assert len(result) == 0


class TestInstructionFormatter:
    """Tests for InstructionFormatter."""

    def test_alpaca_format(self):
        formatter = InstructionFormatter(output_format=DataFormat.ALPACA)
        entries = [DatasetEntry(
            instruction="Translate to French", input="Hello", output="Bonjour"
        )]
        result = formatter.transform(entries)
        assert result[0].instruction == "Translate to French"
        assert result[0].output == "Bonjour"

    def test_sharegpt_format(self):
        formatter = InstructionFormatter(output_format=DataFormat.SHAREGPT)
        entries = [DatasetEntry(instruction="Hello", output="Hi there!")]
        result = formatter.transform(entries)
        assert result[0].conversations is not None
        assert len(result[0].conversations) == 2

    def test_chatml_format(self):
        formatter = InstructionFormatter(
            output_format=DataFormat.CHATML,
            system_prompt="You are a helpful assistant.",
        )
        entries = [DatasetEntry(instruction="Hello", output="Hi!")]
        result = formatter.transform(entries)
        convs = result[0].conversations
        assert convs[0]["role"] == "system"
        assert convs[1]["role"] == "user"
        assert convs[2]["role"] == "assistant"

    def test_from_text_entry(self):
        formatter = InstructionFormatter(output_format=DataFormat.ALPACA)
        entries = [DatasetEntry(text="A long text about machine learning and deep learning concepts")]
        result = formatter.transform(entries)
        assert result[0].output == "A long text about machine learning and deep learning concepts"
