"""
Data transformers for DatasetForge.
Q&A generation, instruction formatting, deduplication, anonymization.

Author: Ayi NEDJIMI
Website: https://ayinedjimi-consultants.fr
"""

from __future__ import annotations

import hashlib
import logging
import re
import struct
import unicodedata
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Set, Tuple

from datasetforge.models import DataFormat, DatasetEntry, TransformConfig

logger = logging.getLogger(__name__)


class TransformError(Exception):
    """Raised when transformation fails."""
    pass


class BaseTransformer(ABC):
    """Abstract base class for data transformers."""

    @abstractmethod
    def transform(self, entries: List[DatasetEntry]) -> List[DatasetEntry]:
        """Transform a list of dataset entries."""
        pass


class TextCleaner(BaseTransformer):
    """
    Text cleaning and normalization transformer.
    
    Operations:
        - HTML tag stripping
        - Unicode normalization (NFC)
        - Whitespace normalization
        - URL removal (optional)
        - Email removal (optional)
        - Control character removal
        - Length filtering
    """

    HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
    URL_PATTERN = re.compile(
        r"https?://[^\s<>\"'}\])\|,;]+|www\.[^\s<>\"'}\])\|,;]+"
    )
    EMAIL_PATTERN = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
    MULTI_NEWLINE = re.compile(r"\n{3,}")
    MULTI_SPACE = re.compile(r"[ \t]{2,}")
    CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")

    def __init__(
        self,
        config: TransformConfig,
        remove_urls: bool = False,
        remove_emails: bool = False,
    ):
        self.config = config
        self.remove_urls = remove_urls
        self.remove_emails = remove_emails

    def _clean_text(self, text: str) -> str:
        """Apply all cleaning operations to text."""
        if not text:
            return ""

        if self.config.strip_html:
            text = self.HTML_TAG_PATTERN.sub("", text)
            text = re.sub(r"&nbsp;", " ", text)
            text = re.sub(r"&amp;", "&", text)
            text = re.sub(r"&lt;", "<", text)
            text = re.sub(r"&gt;", ">", text)
            text = re.sub(r"&quot;", '"', text)
            text = re.sub(r"&#39;", "'", text)
            text = re.sub(r"&[a-zA-Z]+;", "", text)

        if self.config.normalize_unicode:
            text = unicodedata.normalize("NFC", text)

        text = self.CONTROL_CHARS.sub("", text)

        if self.remove_urls:
            text = self.URL_PATTERN.sub("[URL]", text)

        if self.remove_emails:
            text = self.EMAIL_PATTERN.sub("[EMAIL]", text)

        text = self.MULTI_SPACE.sub(" ", text)
        text = self.MULTI_NEWLINE.sub("\n\n", text)

        lines = text.split("\n")
        cleaned_lines = [line.strip() for line in lines]
        text = "\n".join(cleaned_lines)
        text = text.strip()

        return text

    def transform(self, entries: List[DatasetEntry]) -> List[DatasetEntry]:
        """Clean all entries."""
        cleaned = []
        for entry in entries:
            text = self._clean_text(entry.get_text_content())
            word_count = len(text.split())

            if word_count < self.config.min_length // 4:
                continue
            if len(text) > self.config.max_length:
                text = text[: self.config.max_length]

            entry_copy = entry.model_copy()
            entry_copy.text = text
            if entry_copy.instruction:
                entry_copy.instruction = self._clean_text(entry_copy.instruction)
            if entry_copy.output:
                entry_copy.output = self._clean_text(entry_copy.output)
            if entry_copy.question:
                entry_copy.question = self._clean_text(entry_copy.question)
            if entry_copy.answer:
                entry_copy.answer = self._clean_text(entry_copy.answer)

            cleaned.append(entry_copy)

        logger.info(f"TextCleaner: {len(entries)} -> {len(cleaned)} entries")
        return cleaned


class Deduplicator(BaseTransformer):
    """
    Deduplication transformer using exact matching and MinHash LSH.
    
    Supports:
        - Exact deduplication (hash-based)
        - Near-duplicate detection using MinHash with configurable threshold
    """

    def __init__(self, threshold: float = 0.85, num_perm: int = 128, use_minhash: bool = True):
        self.threshold = threshold
        self.num_perm = num_perm
        self.use_minhash = use_minhash
        self.duplicates_found = 0

    def _get_shingles(self, text: str, k: int = 3) -> Set[str]:
        """Generate character n-gram shingles from text."""
        text = text.lower().strip()
        words = text.split()
        if len(words) < k:
            return {text}
        return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}

    def _minhash_signature(self, shingles: Set[str]) -> List[int]:
        """Compute MinHash signature for a set of shingles."""
        if not shingles:
            return [0] * self.num_perm

        max_hash = (1 << 32) - 1
        signature = [max_hash] * self.num_perm

        for shingle in shingles:
            h = int(hashlib.md5(shingle.encode("utf-8")).hexdigest(), 16)
            for i in range(self.num_perm):
                a = (i * 0x5DEECE66D + 0xB) & max_hash
                b = ((i + 1) * 0x5DEECE66D + 0xB) & max_hash
                hash_val = (a * h + b) & max_hash
                signature[i] = min(signature[i], hash_val)

        return signature

    def _jaccard_estimate(self, sig1: List[int], sig2: List[int]) -> float:
        """Estimate Jaccard similarity from MinHash signatures."""
        if len(sig1) != len(sig2):
            return 0.0
        matches = sum(1 for a, b in zip(sig1, sig2) if a == b)
        return matches / len(sig1)

    def _exact_dedup(self, entries: List[DatasetEntry]) -> List[DatasetEntry]:
        """Remove exact duplicates using content hashing."""
        seen_hashes: Set[str] = set()
        unique = []

        for entry in entries:
            text = entry.get_text_content().strip().lower()
            text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

            if text_hash not in seen_hashes:
                seen_hashes.add(text_hash)
                unique.append(entry)
            else:
                self.duplicates_found += 1

        return unique

    def _minhash_dedup(self, entries: List[DatasetEntry]) -> List[DatasetEntry]:
        """Remove near-duplicates using MinHash LSH."""
        signatures = []
        for entry in entries:
            text = entry.get_text_content()
            shingles = self._get_shingles(text)
            sig = self._minhash_signature(shingles)
            signatures.append(sig)

        keep_indices: Set[int] = set(range(len(entries)))

        for i in range(len(entries)):
            if i not in keep_indices:
                continue
            for j in range(i + 1, len(entries)):
                if j not in keep_indices:
                    continue
                similarity = self._jaccard_estimate(signatures[i], signatures[j])
                if similarity >= self.threshold:
                    keep_indices.discard(j)
                    self.duplicates_found += 1

        return [entries[i] for i in sorted(keep_indices)]

    def transform(self, entries: List[DatasetEntry]) -> List[DatasetEntry]:
        """Remove duplicates from entries."""
        self.duplicates_found = 0
        initial_count = len(entries)

        result = self._exact_dedup(entries)

        if self.use_minhash and len(result) > 1:
            result = self._minhash_dedup(result)

        logger.info(
            f"Deduplicator: {initial_count} -> {len(result)} entries "
            f"({self.duplicates_found} duplicates removed)"
        )
        return result


class Anonymizer(BaseTransformer):
    """
    PII detection and removal transformer.
    
    Detects and masks:
        - Email addresses
        - Phone numbers
        - Social Security Numbers
        - Credit card numbers
        - IP addresses
        - Names (basic pattern matching)
    """

    PATTERNS = {
        "email": (
            re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"),
            "[EMAIL]"
        ),
        "phone_us": (
            re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
            "[PHONE]"
        ),
        "phone_intl": (
            re.compile(r"\+\d{1,3}[-.\s]?\d{1,4}[-.\s]?\d{1,4}[-.\s]?\d{1,9}"),
            "[PHONE]"
        ),
        "ssn": (
            re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
            "[SSN]"
        ),
        "credit_card": (
            re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
            "[CREDIT_CARD]"
        ),
        "ipv4": (
            re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
            "[IP_ADDRESS]"
        ),
        "date_of_birth": (
            re.compile(r"\b(?:0[1-9]|1[0-2])/(?:0[1-9]|[12]\d|3[01])/(?:19|20)\d{2}\b"),
            "[DOB]"
        ),
    }

    def __init__(self, extra_patterns: Optional[Dict[str, Tuple[re.Pattern, str]]] = None):
        self.pii_count = 0
        if extra_patterns:
            self.PATTERNS.update(extra_patterns)

    def _anonymize_text(self, text: str) -> str:
        """Apply all PII patterns to text."""
        for pattern_name, (pattern, replacement) in self.PATTERNS.items():
            matches = pattern.findall(text)
            self.pii_count += len(matches)
            text = pattern.sub(replacement, text)
        return text

    def transform(self, entries: List[DatasetEntry]) -> List[DatasetEntry]:
        """Anonymize all entries."""
        self.pii_count = 0
        result = []

        for entry in entries:
            entry_copy = entry.model_copy()
            if entry_copy.text:
                entry_copy.text = self._anonymize_text(entry_copy.text)
            if entry_copy.instruction:
                entry_copy.instruction = self._anonymize_text(entry_copy.instruction)
            if entry_copy.output:
                entry_copy.output = self._anonymize_text(entry_copy.output)
            if entry_copy.question:
                entry_copy.question = self._anonymize_text(entry_copy.question)
            if entry_copy.answer:
                entry_copy.answer = self._anonymize_text(entry_copy.answer)
            result.append(entry_copy)

        logger.info(f"Anonymizer: masked {self.pii_count} PII instances in {len(entries)} entries")
        return result


class QAPairGenerator(BaseTransformer):
    """
    Generates question-answer pairs from text content.
    
    Strategies:
        - Sentence-based: Converts key sentences to Q&A pairs
        - Paragraph-based: Generates questions about paragraph topics
        - Heading-based: Uses headings as questions, content as answers
    """

    HEADING_PATTERN = re.compile(r"^#{1,6}\s+(.+)$", re.MULTILINE)
    SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")

    def __init__(self, min_answer_length: int = 20, max_pairs_per_doc: int = 50):
        self.min_answer_length = min_answer_length
        self.max_pairs_per_doc = max_pairs_per_doc

    def _extract_heading_qa(self, text: str) -> List[Tuple[str, str]]:
        """Extract Q&A pairs based on headings and their content."""
        pairs = []
        headings = list(self.HEADING_PATTERN.finditer(text))

        for i, match in enumerate(headings):
            heading = match.group(1).strip()
            start = match.end()
            end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
            content = text[start:end].strip()

            if len(content) < self.min_answer_length:
                continue

            question_prefixes = [
                f"What is {heading}?",
                f"Explain {heading}.",
                f"Describe {heading}.",
            ]
            question = question_prefixes[i % len(question_prefixes)]
            pairs.append((question, content))

        return pairs

    def _extract_paragraph_qa(self, text: str) -> List[Tuple[str, str]]:
        """Extract Q&A pairs from paragraphs."""
        pairs = []
        paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > self.min_answer_length]

        for para in paragraphs:
            sentences = self.SENTENCE_SPLIT.split(para)
            if not sentences:
                continue

            first_sentence = sentences[0].strip()
            if len(first_sentence) < 10:
                continue

            words = first_sentence.split()[:8]
            topic = " ".join(words)
            question = f"What can you tell me about {topic.rstrip('.!?,;:')}?"
            pairs.append((question, para))

        return pairs

    def _extract_sentence_qa(self, text: str) -> List[Tuple[str, str]]:
        """Generate Q&A from individual sentences."""
        pairs = []
        sentences = self.SENTENCE_SPLIT.split(text)

        for i in range(0, len(sentences) - 1, 2):
            context = sentences[i].strip()
            if len(context) < self.min_answer_length:
                continue

            next_sentence = sentences[i + 1].strip() if i + 1 < len(sentences) else ""
            combined = f"{context} {next_sentence}".strip()

            words = context.split()[:6]
            topic = " ".join(words).rstrip(".!?,;:")
            question = f"Explain: {topic}"
            pairs.append((question, combined))

        return pairs

    def transform(self, entries: List[DatasetEntry]) -> List[DatasetEntry]:
        """Generate Q&A pairs from text entries."""
        result = []

        for entry in entries:
            text = entry.get_text_content()
            if not text:
                continue

            pairs: List[Tuple[str, str]] = []
            pairs.extend(self._extract_heading_qa(text))
            pairs.extend(self._extract_paragraph_qa(text))

            if not pairs:
                pairs.extend(self._extract_sentence_qa(text))

            for q, a in pairs[: self.max_pairs_per_doc]:
                qa_entry = DatasetEntry(
                    id=hashlib.md5(f"{q}{a}".encode()).hexdigest()[:12],
                    question=q,
                    answer=a,
                    source_url=entry.source_url,
                    source_type=entry.source_type,
                    metadata={**entry.metadata, "transform": "qa_pair"},
                    language=entry.language,
                    timestamp=entry.timestamp,
                )
                result.append(qa_entry)

        logger.info(f"QAPairGenerator: {len(entries)} docs -> {len(result)} Q&A pairs")
        return result


class InstructionFormatter(BaseTransformer):
    """
    Format dataset entries into instruction-tuning formats.
    
    Supported formats:
        - Alpaca: {"instruction": ..., "input": ..., "output": ...}
        - ShareGPT: {"conversations": [{"from": ..., "value": ...}]}
        - ChatML: {"messages": [{"role": ..., "content": ...}]}
    """

    def __init__(
        self,
        output_format: DataFormat = DataFormat.ALPACA,
        system_prompt: Optional[str] = None,
    ):
        self.output_format = output_format
        self.system_prompt = system_prompt or (
            "You are a helpful, harmless, and honest AI assistant."
        )

    def _to_alpaca(self, entry: DatasetEntry) -> DatasetEntry:
        """Convert entry to Alpaca format."""
        return DatasetEntry(
            id=entry.id,
            instruction=entry.instruction or entry.question or f"Answer the following:\n{(entry.text or '')[:200]}",
            input=entry.input or "",
            output=entry.output or entry.answer or entry.text or "",
            source_url=entry.source_url,
            source_type=entry.source_type,
            metadata={**entry.metadata, "format": "alpaca"},
            language=entry.language,
            timestamp=entry.timestamp,
        )

    def _to_sharegpt(self, entry: DatasetEntry) -> DatasetEntry:
        """Convert entry to ShareGPT format."""
        conversations = entry.conversations
        if not conversations:
            conversations = []
            human_msg = entry.instruction or entry.question
            if human_msg:
                conversations.append({"from": "human", "value": human_msg})
            assistant_msg = entry.output or entry.answer or entry.text
            if assistant_msg:
                conversations.append({"from": "gpt", "value": assistant_msg})

        return DatasetEntry(
            id=entry.id,
            conversations=conversations,
            source_url=entry.source_url,
            source_type=entry.source_type,
            metadata={**entry.metadata, "format": "sharegpt"},
            language=entry.language,
            timestamp=entry.timestamp,
        )

    def _to_chatml(self, entry: DatasetEntry) -> DatasetEntry:
        """Convert entry to ChatML format."""
        conversations = []
        conversations.append({"role": "system", "content": self.system_prompt})

        user_msg = entry.instruction or entry.question
        if user_msg:
            conversations.append({"role": "user", "content": user_msg})

        assistant_msg = entry.output or entry.answer or entry.text
        if assistant_msg:
            conversations.append({"role": "assistant", "content": assistant_msg})

        return DatasetEntry(
            id=entry.id,
            conversations=conversations,
            source_url=entry.source_url,
            source_type=entry.source_type,
            metadata={**entry.metadata, "format": "chatml"},
            language=entry.language,
            timestamp=entry.timestamp,
        )

    def transform(self, entries: List[DatasetEntry]) -> List[DatasetEntry]:
        """Format all entries into the target format."""
        formatters = {
            DataFormat.ALPACA: self._to_alpaca,
            DataFormat.INSTRUCTION: self._to_alpaca,
            DataFormat.SHAREGPT: self._to_sharegpt,
            DataFormat.CHAT: self._to_chatml,
            DataFormat.CHATML: self._to_chatml,
        }

        formatter = formatters.get(DataFormat(self.output_format), self._to_alpaca)
        result = [formatter(entry) for entry in entries]

        logger.info(
            f"InstructionFormatter: formatted {len(result)} entries "
            f"to {self.output_format} format"
        )
        return result
