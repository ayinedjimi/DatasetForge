"""
Pydantic data models for DatasetForge.

Author: Ayi NEDJIMI
Website: https://ayinedjimi-consultants.fr
"""

from __future__ import annotations

import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field, field_validator


class DataFormat(str, Enum):
    """Supported dataset output formats."""
    RAW = "raw"
    QA_PAIRS = "qa_pairs"
    INSTRUCTION = "instruction"
    CHAT = "chat"
    ALPACA = "alpaca"
    SHAREGPT = "sharegpt"
    CHATML = "chatml"


class SourceType(str, Enum):
    """Supported data source types."""
    WEB = "web"
    PDF = "pdf"
    API = "api"
    GITHUB = "github"
    LOCAL_FILE = "local_file"
    TEXT = "text"


class SplitRatio(BaseModel):
    """Train/validation/test split ratios."""
    train: float = Field(default=0.8, ge=0, le=1.0)
    validation: float = Field(default=0.1, ge=0, le=1.0)
    test: float = Field(default=0.1, ge=0, le=1.0)

    @field_validator("test")
    @classmethod
    def validate_ratios(cls, v, info):
        train = info.data.get("train", 0.8)
        val = info.data.get("validation", 0.1)
        total = train + val + v
        if abs(total - 1.0) > 0.01:
            raise ValueError(f"Split ratios must sum to 1.0, got {total}")
        return v


class ScraperConfig(BaseModel):
    """Configuration for data scraping."""
    source_type: SourceType = Field(..., description="Type of data source")
    urls: List[str] = Field(default_factory=list, description="URLs to scrape")
    max_pages: int = Field(default=100, ge=1, description="Maximum pages to scrape")
    rate_limit_sec: float = Field(default=1.0, ge=0, description="Delay between requests")
    timeout_sec: int = Field(default=30, ge=1, description="Request timeout in seconds")
    respect_robots_txt: bool = Field(default=True, description="Respect robots.txt")
    user_agents: List[str] = Field(
        default_factory=lambda: [
            "Mozilla/5.0 (compatible; DatasetForge/1.0; +https://ayinedjimi-consultants.fr)",
        ],
        description="User agent strings for rotation"
    )
    follow_links: bool = Field(default=False, description="Follow links on scraped pages")
    max_depth: int = Field(default=2, ge=1, description="Maximum link-following depth")
    css_selectors: Optional[Dict[str, str]] = Field(None, description="CSS selectors for extraction")
    api_headers: Optional[Dict[str, str]] = Field(None, description="API request headers")
    api_params: Optional[Dict[str, Any]] = Field(None, description="API query parameters")
    github_repo: Optional[str] = Field(None, description="GitHub repo (owner/name)")
    github_token: Optional[str] = Field(None, description="GitHub personal access token")
    pdf_paths: List[str] = Field(default_factory=list, description="Local PDF file paths")

    class Config:
        use_enum_values = True


class TransformConfig(BaseModel):
    """Configuration for data transformation."""
    output_format: DataFormat = Field(default=DataFormat.INSTRUCTION, description="Output format")
    min_length: int = Field(default=10, ge=0, description="Minimum text length")
    max_length: int = Field(default=10000, ge=1, description="Maximum text length")
    deduplicate: bool = Field(default=True, description="Remove duplicate entries")
    dedup_threshold: float = Field(default=0.85, ge=0, le=1.0, description="Dedup similarity threshold")
    anonymize: bool = Field(default=False, description="Remove PII")
    normalize_unicode: bool = Field(default=True, description="Normalize unicode characters")
    strip_html: bool = Field(default=True, description="Strip HTML tags from text")
    language: Optional[str] = Field(None, description="Filter by language (ISO 639-1)")
    system_prompt: Optional[str] = Field(None, description="System prompt for chat format")
    instruction_template: Optional[str] = Field(None, description="Template for instruction format")

    class Config:
        use_enum_values = True


class PublishConfig(BaseModel):
    """Configuration for HuggingFace Hub publishing."""
    repo_id: str = Field(..., description="HuggingFace repo ID (user/dataset-name)")
    private: bool = Field(default=False, description="Make dataset private")
    token: Optional[str] = Field(None, description="HuggingFace API token")
    commit_message: str = Field(default="Update dataset", description="Commit message")
    tags: List[str] = Field(default_factory=list, description="Dataset tags")
    language: List[str] = Field(default_factory=lambda: ["en"], description="Languages")
    license_id: str = Field(default="mit", description="License identifier")
    description_en: Optional[str] = Field(None, description="English description")
    description_fr: Optional[str] = Field(None, description="French description")
    task_categories: List[str] = Field(
        default_factory=lambda: ["text-generation"],
        description="Task categories"
    )
    size_category: Optional[str] = Field(None, description="Size category (e.g., '1K<n<10K')")


class DatasetEntry(BaseModel):
    """A single dataset entry."""
    id: Optional[str] = Field(None, description="Unique entry ID")
    text: Optional[str] = Field(None, description="Raw text content")
    instruction: Optional[str] = Field(None, description="Instruction text")
    input: Optional[str] = Field(default="", description="Input context")
    output: Optional[str] = Field(None, description="Expected output")
    question: Optional[str] = Field(None, description="Question (for Q&A)")
    answer: Optional[str] = Field(None, description="Answer (for Q&A)")
    conversations: Optional[List[Dict[str, str]]] = Field(None, description="Chat conversations")
    source_url: Optional[str] = Field(None, description="Source URL")
    source_type: Optional[str] = Field(None, description="Source type")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    language: Optional[str] = Field(None, description="Language code")
    timestamp: Optional[str] = Field(None, description="Collection timestamp")

    def to_alpaca(self) -> Dict[str, str]:
        """Convert to Alpaca format."""
        return {
            "instruction": self.instruction or self.question or "",
            "input": self.input or "",
            "output": self.output or self.answer or self.text or "",
        }

    def to_sharegpt(self) -> Dict[str, Any]:
        """Convert to ShareGPT format."""
        if self.conversations:
            return {"conversations": self.conversations}
        convs = []
        if self.instruction or self.question:
            convs.append({"from": "human", "value": self.instruction or self.question})
        if self.output or self.answer:
            convs.append({"from": "gpt", "value": self.output or self.answer})
        return {"conversations": convs}

    def to_chatml(self, system_prompt: Optional[str] = None) -> Dict[str, Any]:
        """Convert to ChatML format."""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if self.instruction or self.question:
            messages.append({"role": "user", "content": self.instruction or self.question})
        if self.output or self.answer:
            messages.append({"role": "assistant", "content": self.output or self.answer})
        return {"messages": messages}

    def get_text_content(self) -> str:
        """Get the primary text content."""
        return self.text or self.output or self.answer or self.instruction or ""

    def word_count(self) -> int:
        """Get word count of primary text content."""
        return len(self.get_text_content().split())


class DatasetStats(BaseModel):
    """Statistics about the dataset."""
    total_entries: int = Field(default=0, ge=0)
    train_entries: int = Field(default=0, ge=0)
    validation_entries: int = Field(default=0, ge=0)
    test_entries: int = Field(default=0, ge=0)
    total_words: int = Field(default=0, ge=0)
    total_characters: int = Field(default=0, ge=0)
    avg_words_per_entry: float = Field(default=0.0, ge=0)
    avg_chars_per_entry: float = Field(default=0.0, ge=0)
    min_words: int = Field(default=0, ge=0)
    max_words: int = Field(default=0, ge=0)
    unique_sources: int = Field(default=0, ge=0)
    languages: List[str] = Field(default_factory=list)
    duplicates_removed: int = Field(default=0, ge=0)
    pii_removed: int = Field(default=0, ge=0)
    format: str = Field(default="raw")
    created_at: str = Field(default_factory=lambda: datetime.datetime.now().isoformat())


class DatasetConfig(BaseModel):
    """Complete dataset pipeline configuration."""
    name: str = Field(..., description="Dataset name")
    description: str = Field(default="", description="Dataset description")
    scraper: Optional[ScraperConfig] = Field(None, description="Scraper configuration")
    transform: TransformConfig = Field(default_factory=TransformConfig, description="Transform config")
    split: SplitRatio = Field(default_factory=SplitRatio, description="Train/val/test split")
    publish: Optional[PublishConfig] = Field(None, description="Publishing configuration")
    output_dir: str = Field(default="./datasets", description="Local output directory")
    seed: int = Field(default=42, description="Random seed for reproducibility")


class PipelineResult(BaseModel):
    """Result of a pipeline execution."""
    success: bool = Field(default=True)
    dataset_name: str = Field(default="")
    stats: Optional[DatasetStats] = Field(None)
    output_path: Optional[str] = Field(None)
    hub_url: Optional[str] = Field(None)
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    duration_sec: float = Field(default=0.0, ge=0)
