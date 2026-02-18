"""
CLI interface for DatasetForge.
Commands: scrape, transform, validate, publish, stats

Author: Ayi NEDJIMI
Website: https://ayinedjimi-consultants.fr
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import List, Optional

from datasetforge import __version__
from datasetforge.models import (
    DataFormat,
    DatasetConfig,
    DatasetEntry,
    PublishConfig,
    ScraperConfig,
    SourceType,
    TransformConfig,
)


BANNER = r"""
  ____        _          _   _____
 |  _ \  __ _| |_ __ _  | |_|  ___|__  _ __ __ _  ___
 | | | |/ _` | __/ _` | | __| |_ / _ \| '__/ _` |/ _ \
 | |_| | (_| | || (_| | | |_|  _| (_) | | | (_| |  __/
 |____/ \__,_|\__\__,_|  \__|_|  \___/|_|  \__, |\___|
                                            |___/
  Dataset Creation & Publishing Pipeline v{version}
  By Ayi NEDJIMI | https://ayinedjimi-consultants.fr
"""


def setup_logging(verbose: bool = False) -> None:
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def cmd_scrape(args: argparse.Namespace) -> None:
    """Execute scraping command."""
    from datasetforge.pipeline import DatasetPipeline

    print(BANNER.format(version=__version__))

    source_map = {
        "web": SourceType.WEB,
        "pdf": SourceType.PDF,
        "api": SourceType.API,
        "github": SourceType.GITHUB,
    }
    source_type = source_map.get(args.source, SourceType.WEB)

    scraper_config = ScraperConfig(
        source_type=source_type,
        urls=args.urls,
        max_pages=args.max_pages,
        rate_limit_sec=args.rate_limit,
        timeout_sec=args.timeout,
        respect_robots_txt=not args.ignore_robots,
        follow_links=args.follow_links,
        max_depth=args.max_depth,
        github_repo=args.github_repo,
        github_token=args.github_token,
    )

    config = DatasetConfig(
        name=args.name or "scraped-dataset",
        scraper=scraper_config,
        output_dir=args.output,
    )

    pipeline = DatasetPipeline(config)
    pipeline.scrape()

    entries = pipeline.get_entries()
    print(f"\nScraped {len(entries)} entries")

    output_dir = args.output or "./datasets"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    output_path = os.path.join(output_dir, "scraped.jsonl")
    with open(output_path, "w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry.model_dump(), ensure_ascii=False, default=str) + "\n")
    print(f"Saved to: {output_path}")


def cmd_transform(args: argparse.Namespace) -> None:
    """Execute transformation command."""
    from datasetforge.pipeline import DatasetPipeline

    print(BANNER.format(version=__version__))

    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)

    entries = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data = json.loads(line)
                entries.append(DatasetEntry(**data))

    print(f"Loaded {len(entries)} entries from {args.input}")

    transform_config = TransformConfig(
        output_format=DataFormat(args.format),
        min_length=args.min_length,
        max_length=args.max_length,
        deduplicate=not args.no_dedup,
        dedup_threshold=args.dedup_threshold,
        anonymize=args.anonymize,
        strip_html=True,
        normalize_unicode=True,
        system_prompt=args.system_prompt,
    )

    config = DatasetConfig(
        name=args.name or "transformed-dataset",
        transform=transform_config,
        output_dir=args.output,
    )

    pipeline = DatasetPipeline(config)
    pipeline.add_entries(entries)
    pipeline.clean()
    pipeline.deduplicate()
    if args.anonymize:
        pipeline.anonymize()

    if args.format == "qa_pairs":
        pipeline.generate_qa_pairs()
    else:
        pipeline.format_instructions()

    pipeline.validate()
    pipeline.split()
    pipeline.compute_stats()
    paths = pipeline.export_local()

    stats = pipeline.get_stats()
    print(f"\nTransformation complete:")
    print(f"  Total entries: {stats.total_entries}")
    print(f"  Train: {stats.train_entries}")
    print(f"  Validation: {stats.validation_entries}")
    print(f"  Test: {stats.test_entries}")
    print(f"  Avg words/entry: {stats.avg_words_per_entry:.1f}")
    print(f"\nExported files:")
    for name, path in paths.items():
        print(f"  [{name}] {path}")


def cmd_validate(args: argparse.Namespace) -> None:
    """Validate a dataset file."""
    from datasetforge.pipeline import DatasetPipeline

    print(BANNER.format(version=__version__))

    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)

    entries = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data = json.loads(line)
                entries.append(DatasetEntry(**data))

    config = DatasetConfig(
        name="validation",
        transform=TransformConfig(
            output_format=DataFormat(args.format),
            min_length=args.min_length,
            max_length=args.max_length,
        ),
    )

    pipeline = DatasetPipeline(config)
    pipeline.add_entries(entries)
    pipeline.validate()

    valid_entries = pipeline.get_entries()
    invalid = len(entries) - len(valid_entries)

    print(f"\nValidation Results:")
    print(f"  Total entries: {len(entries)}")
    print(f"  Valid entries: {len(valid_entries)}")
    print(f"  Invalid entries: {invalid}")

    if pipeline._warnings:
        print(f"\nWarnings ({len(pipeline._warnings)}):")
        for w in pipeline._warnings[:20]:
            print(f"  - {w}")
        if len(pipeline._warnings) > 20:
            print(f"  ... and {len(pipeline._warnings) - 20} more")


def cmd_publish(args: argparse.Namespace) -> None:
    """Publish dataset to HuggingFace Hub."""
    from datasetforge.pipeline import DatasetPipeline

    print(BANNER.format(version=__version__))

    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)

    entries = []
    with open(args.input, "r", encoding="utf-8") as f:
        if args.input.endswith(".json"):
            data = json.load(f)
            if isinstance(data, list):
                entries = [DatasetEntry(**d) for d in data]
        else:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(DatasetEntry(**json.loads(line)))

    print(f"Loaded {len(entries)} entries")

    publish_config = PublishConfig(
        repo_id=args.repo_id,
        private=args.private,
        token=args.token,
        tags=args.tags.split(",") if args.tags else [],
        language=args.language.split(",") if args.language else ["en"],
        license_id=args.license,
        description_en=args.description,
    )

    config = DatasetConfig(
        name=args.repo_id.split("/")[-1],
        publish=publish_config,
        transform=TransformConfig(output_format=DataFormat(args.format)),
    )

    pipeline = DatasetPipeline(config)
    pipeline.add_entries(entries)
    pipeline.clean()
    pipeline.split()
    pipeline.compute_stats()
    url = pipeline.publish()

    if url:
        print(f"\nDataset published: {url}")
    else:
        print("\nPublishing failed. Check logs for details.")


def cmd_stats(args: argparse.Namespace) -> None:
    """Display dataset statistics."""
    from datasetforge.pipeline import DatasetPipeline

    print(BANNER.format(version=__version__))

    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)

    entries = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(DatasetEntry(**json.loads(line)))

    config = DatasetConfig(name="stats")
    pipeline = DatasetPipeline(config)
    pipeline.add_entries(entries)
    pipeline._processed_entries = entries
    pipeline.split()
    pipeline.compute_stats()

    stats = pipeline.get_stats()
    if stats:
        print(f"\nDataset Statistics:")
        print(f"  Total entries:      {stats.total_entries}")
        print(f"  Total words:        {stats.total_words:,}")
        print(f"  Total characters:   {stats.total_characters:,}")
        print(f"  Avg words/entry:    {stats.avg_words_per_entry:.1f}")
        print(f"  Avg chars/entry:    {stats.avg_chars_per_entry:.1f}")
        print(f"  Min words:          {stats.min_words}")
        print(f"  Max words:          {stats.max_words}")
        print(f"  Unique sources:     {stats.unique_sources}")
        if stats.languages:
            print(f"  Languages:          {', '.join(stats.languages)}")


def main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="datasetforge",
        description="DatasetForge - Dataset Creation & Publishing Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"DatasetForge {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")

    subparsers = parser.add_subparsers(dest="command", help="Command to execute")

    # scrape
    sp = subparsers.add_parser("scrape", help="Scrape data from sources")
    sp.add_argument("urls", nargs="+", help="URLs to scrape")
    sp.add_argument("--source", choices=["web", "pdf", "api", "github"], default="web")
    sp.add_argument("--name", help="Dataset name")
    sp.add_argument("--max-pages", type=int, default=100)
    sp.add_argument("--rate-limit", type=float, default=1.0)
    sp.add_argument("--timeout", type=int, default=30)
    sp.add_argument("--ignore-robots", action="store_true")
    sp.add_argument("--follow-links", action="store_true")
    sp.add_argument("--max-depth", type=int, default=2)
    sp.add_argument("--github-repo", help="GitHub repo (owner/name)")
    sp.add_argument("--github-token", help="GitHub token")
    sp.add_argument("--output", "-o", default="./datasets")

    # transform
    tp = subparsers.add_parser("transform", help="Transform dataset")
    tp.add_argument("input", help="Input JSONL file")
    tp.add_argument("--format", choices=["alpaca", "sharegpt", "chatml", "qa_pairs", "raw"],
                    default="alpaca")
    tp.add_argument("--name", help="Dataset name")
    tp.add_argument("--min-length", type=int, default=10)
    tp.add_argument("--max-length", type=int, default=10000)
    tp.add_argument("--no-dedup", action="store_true")
    tp.add_argument("--dedup-threshold", type=float, default=0.85)
    tp.add_argument("--anonymize", action="store_true")
    tp.add_argument("--system-prompt", help="System prompt for chat format")
    tp.add_argument("--output", "-o", default="./datasets")

    # validate
    vp = subparsers.add_parser("validate", help="Validate dataset")
    vp.add_argument("input", help="Input JSONL file")
    vp.add_argument("--format", default="instruction")
    vp.add_argument("--min-length", type=int, default=10)
    vp.add_argument("--max-length", type=int, default=10000)

    # publish
    pp = subparsers.add_parser("publish", help="Publish to HuggingFace Hub")
    pp.add_argument("input", help="Input JSONL or JSON file")
    pp.add_argument("--repo-id", required=True, help="HuggingFace repo ID")
    pp.add_argument("--format", default="instruction")
    pp.add_argument("--private", action="store_true")
    pp.add_argument("--token", help="HuggingFace token")
    pp.add_argument("--tags", help="Comma-separated tags")
    pp.add_argument("--language", default="en", help="Comma-separated languages")
    pp.add_argument("--license", default="mit")
    pp.add_argument("--description", help="Dataset description")

    # stats
    stp = subparsers.add_parser("stats", help="Show dataset statistics")
    stp.add_argument("input", help="Input JSONL file")

    args = parser.parse_args()
    setup_logging(args.verbose if hasattr(args, "verbose") else False)

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    commands = {
        "scrape": cmd_scrape,
        "transform": cmd_transform,
        "validate": cmd_validate,
        "publish": cmd_publish,
        "stats": cmd_stats,
    }

    cmd_func = commands.get(args.command)
    if cmd_func:
        cmd_func(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
