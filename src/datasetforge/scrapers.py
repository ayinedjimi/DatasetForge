"""
Specialized scrapers for DatasetForge.
Web, PDF, API, and GitHub scrapers with retry, timeout, and rate limiting.

Author: Ayi NEDJIMI
Website: https://ayinedjimi-consultants.fr
"""

from __future__ import annotations

import hashlib
import logging
import random
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Set
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

from datasetforge.models import DatasetEntry, ScraperConfig, SourceType

logger = logging.getLogger(__name__)


class ScraperError(Exception):
    """Raised when scraping fails."""
    pass


class BaseScraper(ABC):
    """Abstract base class for all scrapers."""

    def __init__(self, config: ScraperConfig):
        self.config = config
        self._seen_urls: Set[str] = set()
        self._request_count = 0
        self._error_count = 0

    @abstractmethod
    def scrape(self) -> List[DatasetEntry]:
        """Execute scraping and return dataset entries."""
        pass

    def _get_user_agent(self) -> str:
        """Get a random user agent from the rotation list."""
        agents = self.config.user_agents
        if not agents:
            return "DatasetForge/1.0 (+https://ayinedjimi-consultants.fr)"
        return random.choice(agents)

    def _rate_limit(self) -> None:
        """Apply rate limiting between requests."""
        if self.config.rate_limit_sec > 0:
            time.sleep(self.config.rate_limit_sec)

    def _make_entry(
        self,
        text: str,
        source_url: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> DatasetEntry:
        """Create a DatasetEntry from scraped text."""
        entry_id = hashlib.md5(text.encode("utf-8")).hexdigest()[:12]
        return DatasetEntry(
            id=entry_id,
            text=text.strip(),
            source_url=source_url,
            source_type=self.config.source_type,
            metadata=metadata or {},
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )

    def get_stats(self) -> Dict[str, int]:
        """Get scraping statistics."""
        return {
            "requests_made": self._request_count,
            "errors": self._error_count,
            "unique_urls": len(self._seen_urls),
        }


class WebScraper(BaseScraper):
    """
    Web scraper with BeautifulSoup, robots.txt respect, and rate limiting.
    
    Features:
        - HTML content extraction with CSS selectors
        - robots.txt compliance
        - User agent rotation
        - Rate limiting
        - Link following with depth control
        - Retry on failure
    """

    MAX_RETRIES = 3
    RETRY_DELAY = 2.0

    def __init__(self, config: ScraperConfig):
        super().__init__(config)
        self._robots_parsers: Dict[str, RobotFileParser] = {}

    def _check_robots_txt(self, url: str) -> bool:
        """Check if URL is allowed by robots.txt."""
        if not self.config.respect_robots_txt:
            return True

        parsed = urlparse(url)
        base_url = f"{parsed.scheme}://{parsed.netloc}"

        if base_url not in self._robots_parsers:
            rp = RobotFileParser()
            robots_url = f"{base_url}/robots.txt"
            try:
                rp.set_url(robots_url)
                rp.read()
                self._robots_parsers[base_url] = rp
            except Exception as e:
                logger.debug(f"Could not read robots.txt for {base_url}: {e}")
                self._robots_parsers[base_url] = RobotFileParser()

        parser = self._robots_parsers[base_url]
        user_agent = self._get_user_agent()
        return parser.can_fetch(user_agent, url)

    def _fetch_page(self, url: str) -> Optional[str]:
        """Fetch a page with retry logic."""
        import requests

        if url in self._seen_urls:
            return None
        self._seen_urls.add(url)

        if not self._check_robots_txt(url):
            logger.info(f"Blocked by robots.txt: {url}")
            return None

        for attempt in range(self.MAX_RETRIES):
            try:
                self._rate_limit()
                headers = {"User-Agent": self._get_user_agent()}
                response = requests.get(
                    url,
                    headers=headers,
                    timeout=self.config.timeout_sec,
                    allow_redirects=True,
                )
                self._request_count += 1
                response.raise_for_status()

                content_type = response.headers.get("content-type", "")
                if "text/html" not in content_type and "text/plain" not in content_type:
                    logger.debug(f"Skipping non-text content: {content_type} at {url}")
                    return None

                return response.text

            except Exception as e:
                self._error_count += 1
                logger.warning(f"Fetch failed (attempt {attempt+1}/{self.MAX_RETRIES}): {url} - {e}")
                if attempt < self.MAX_RETRIES - 1:
                    time.sleep(self.RETRY_DELAY * (attempt + 1))

        return None

    def _extract_text(self, html: str, url: str) -> str:
        """Extract text content from HTML using BeautifulSoup."""
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")

        for tag in soup(["script", "style", "nav", "footer", "header", "aside",
                         "noscript", "iframe", "svg", "form"]):
            tag.decompose()

        selectors = self.config.css_selectors
        if selectors and "content" in selectors:
            content_el = soup.select_one(selectors["content"])
            if content_el:
                return content_el.get_text(separator="\n", strip=True)

        article = soup.find("article")
        if article:
            return article.get_text(separator="\n", strip=True)

        main = soup.find("main")
        if main:
            return main.get_text(separator="\n", strip=True)

        body = soup.find("body")
        if body:
            return body.get_text(separator="\n", strip=True)

        return soup.get_text(separator="\n", strip=True)

    def _extract_links(self, html: str, base_url: str) -> List[str]:
        """Extract links from HTML page."""
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        links = []
        for a_tag in soup.find_all("a", href=True):
            href = a_tag["href"]
            full_url = urljoin(base_url, href)
            parsed = urlparse(full_url)
            if parsed.scheme in ("http", "https"):
                base_parsed = urlparse(base_url)
                if parsed.netloc == base_parsed.netloc:
                    clean_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
                    if clean_url not in self._seen_urls:
                        links.append(clean_url)
        return links

    def _extract_title(self, html: str) -> Optional[str]:
        """Extract page title."""
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "html.parser")
        title = soup.find("title")
        return title.get_text(strip=True) if title else None

    def scrape(self) -> List[DatasetEntry]:
        """Scrape all configured URLs and return entries."""
        entries = []
        urls_to_process = list(self.config.urls)
        current_depth = 0
        next_depth_urls = []

        while urls_to_process and len(entries) < self.config.max_pages:
            for url in urls_to_process:
                if len(entries) >= self.config.max_pages:
                    break

                logger.info(f"Scraping: {url} (depth={current_depth})")
                html = self._fetch_page(url)
                if html is None:
                    continue

                text = self._extract_text(html, url)
                if not text or len(text.strip()) < 50:
                    logger.debug(f"Skipping low-content page: {url}")
                    continue

                title = self._extract_title(html)
                entry = self._make_entry(
                    text=text,
                    source_url=url,
                    metadata={"title": title, "depth": current_depth},
                )
                entries.append(entry)
                logger.debug(f"Extracted {len(text)} chars from {url}")

                if self.config.follow_links and current_depth < self.config.max_depth:
                    new_links = self._extract_links(html, url)
                    next_depth_urls.extend(new_links[:20])

            if not self.config.follow_links or current_depth >= self.config.max_depth:
                break

            urls_to_process = next_depth_urls[:self.config.max_pages - len(entries)]
            next_depth_urls = []
            current_depth += 1

        logger.info(f"Web scraping complete: {len(entries)} entries from {self._request_count} requests")
        return entries


class PDFScraper(BaseScraper):
    """
    PDF text extraction scraper.
    
    Extracts text and tables from PDF files using PyPDF2 or pdfplumber.
    """

    def _extract_with_pypdf2(self, pdf_path: str) -> str:
        """Extract text using PyPDF2."""
        from PyPDF2 import PdfReader

        reader = PdfReader(pdf_path)
        text_parts = []
        for i, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text_parts.append(f"--- Page {i+1} ---\n{page_text}")
        return "\n\n".join(text_parts)

    def _extract_with_pdfplumber(self, pdf_path: str) -> str:
        """Extract text using pdfplumber (better table support)."""
        import pdfplumber

        text_parts = []
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages):
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(f"--- Page {i+1} ---\n{page_text}")

                tables = page.extract_tables()
                for t_idx, table in enumerate(tables):
                    if table:
                        rows = []
                        for row in table:
                            cleaned = [str(cell or "").strip() for cell in row]
                            rows.append(" | ".join(cleaned))
                        text_parts.append(f"[Table {t_idx+1}]\n" + "\n".join(rows))

        return "\n\n".join(text_parts)

    def _extract_pdf(self, pdf_path: str) -> str:
        """Extract text from PDF using the best available library."""
        try:
            return self._extract_with_pdfplumber(pdf_path)
        except ImportError:
            logger.debug("pdfplumber not available, falling back to PyPDF2")
        try:
            return self._extract_with_pypdf2(pdf_path)
        except ImportError:
            raise ScraperError("Neither pdfplumber nor PyPDF2 is installed")

    def _download_pdf(self, url: str, temp_dir: str) -> Optional[str]:
        """Download PDF from URL to temp directory."""
        import requests

        try:
            headers = {"User-Agent": self._get_user_agent()}
            response = requests.get(url, headers=headers, timeout=self.config.timeout_sec, stream=True)
            response.raise_for_status()

            filename = urlparse(url).path.split("/")[-1] or "download.pdf"
            filepath = Path(temp_dir) / filename
            with open(filepath, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            return str(filepath)
        except Exception as e:
            logger.error(f"Failed to download PDF: {url} - {e}")
            self._error_count += 1
            return None

    def scrape(self) -> List[DatasetEntry]:
        """Extract text from all configured PDFs."""
        import tempfile

        entries = []
        pdf_sources = list(self.config.pdf_paths)

        pdf_urls = [u for u in self.config.urls if u.lower().endswith(".pdf")]
        if pdf_urls:
            temp_dir = tempfile.mkdtemp(prefix="datasetforge_pdf_")
            for url in pdf_urls:
                local_path = self._download_pdf(url, temp_dir)
                if local_path:
                    pdf_sources.append(local_path)

        for pdf_path in pdf_sources:
            if not Path(pdf_path).exists():
                logger.warning(f"PDF not found: {pdf_path}")
                continue

            logger.info(f"Extracting text from: {pdf_path}")
            try:
                text = self._extract_pdf(pdf_path)
                if text and len(text.strip()) > 50:
                    entry = self._make_entry(
                        text=text,
                        source_url=pdf_path,
                        metadata={
                            "filename": Path(pdf_path).name,
                            "file_size_kb": round(Path(pdf_path).stat().st_size / 1024, 1),
                        },
                    )
                    entries.append(entry)
                    self._request_count += 1
            except Exception as e:
                logger.error(f"PDF extraction failed: {pdf_path} - {e}")
                self._error_count += 1

        logger.info(f"PDF scraping complete: {len(entries)} entries")
        return entries


class APIScraper(BaseScraper):
    """
    REST API scraper with pagination support.
    
    Supports standard REST APIs with configurable pagination,
    headers, and parameters.
    """

    PAGINATION_STRATEGIES = {
        "page": lambda params, page: {**params, "page": page},
        "offset": lambda params, page: {**params, "offset": page * params.get("limit", 100)},
        "cursor": None,
    }

    def __init__(self, config: ScraperConfig):
        super().__init__(config)
        self.pagination_strategy = "page"
        self.pagination_key = "page"
        self.data_key: Optional[str] = None
        self.next_cursor_key: Optional[str] = None

    def _fetch_api(self, url: str, params: Optional[Dict] = None) -> Optional[Dict]:
        """Fetch API endpoint and return JSON response."""
        import requests

        headers = dict(self.config.api_headers or {})
        headers.setdefault("User-Agent", self._get_user_agent())
        headers.setdefault("Accept", "application/json")

        for attempt in range(3):
            try:
                self._rate_limit()
                response = requests.get(
                    url,
                    headers=headers,
                    params=params,
                    timeout=self.config.timeout_sec,
                )
                self._request_count += 1
                response.raise_for_status()
                return response.json()
            except Exception as e:
                self._error_count += 1
                logger.warning(f"API request failed (attempt {attempt+1}/3): {url} - {e}")
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))

        return None

    def _extract_items(self, data: Any) -> List[Any]:
        """Extract data items from API response."""
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            if self.data_key and self.data_key in data:
                items = data[self.data_key]
                return items if isinstance(items, list) else [items]
            for key in ("data", "results", "items", "records", "entries", "hits"):
                if key in data and isinstance(data[key], list):
                    return data[key]
            return [data]
        return []

    def _item_to_text(self, item: Any) -> str:
        """Convert an API item to text."""
        if isinstance(item, str):
            return item
        if isinstance(item, dict):
            text_fields = ["text", "content", "body", "description", "message",
                          "title", "name", "summary", "abstract"]
            parts = []
            for field in text_fields:
                if field in item and item[field]:
                    parts.append(str(item[field]))
            if parts:
                return "\n".join(parts)
            return str(item)
        return str(item)

    def scrape(self) -> List[DatasetEntry]:
        """Scrape all configured API endpoints with pagination."""
        entries = []
        base_params = dict(self.config.api_params or {})

        for url in self.config.urls:
            page = 1
            total_fetched = 0

            while total_fetched < self.config.max_pages:
                params = dict(base_params)
                if self.pagination_strategy == "page":
                    params["page"] = page
                elif self.pagination_strategy == "offset":
                    limit = params.get("limit", 100)
                    params["offset"] = (page - 1) * limit

                logger.info(f"Fetching API: {url} (page={page})")
                data = self._fetch_api(url, params)
                if data is None:
                    break

                items = self._extract_items(data)
                if not items:
                    break

                for item in items:
                    text = self._item_to_text(item)
                    if text and len(text.strip()) > 10:
                        metadata = {}
                        if isinstance(item, dict):
                            for k in ("id", "url", "created_at", "updated_at", "author"):
                                if k in item:
                                    metadata[k] = item[k]

                        entry = self._make_entry(
                            text=text,
                            source_url=url,
                            metadata=metadata,
                        )
                        entries.append(entry)

                total_fetched += len(items)
                page += 1

                if isinstance(data, dict) and self.next_cursor_key:
                    cursor = data.get(self.next_cursor_key)
                    if not cursor:
                        break
                    base_params["cursor"] = cursor

        logger.info(f"API scraping complete: {len(entries)} entries")
        return entries


class GitHubScraper(BaseScraper):
    """
    GitHub content scraper.
    
    Scrapes issues, README files, code, and discussions from GitHub repositories.
    """

    GITHUB_API = "https://api.github.com"

    def __init__(self, config: ScraperConfig):
        super().__init__(config)
        self._headers = {
            "Accept": "application/vnd.github.v3+json",
            "User-Agent": self._get_user_agent(),
        }
        if config.github_token:
            self._headers["Authorization"] = f"token {config.github_token}"

    def _github_get(self, endpoint: str, params: Optional[Dict] = None) -> Optional[Any]:
        """Make authenticated GitHub API request."""
        import requests

        url = f"{self.GITHUB_API}/{endpoint.lstrip('/')}"

        for attempt in range(3):
            try:
                self._rate_limit()
                response = requests.get(
                    url,
                    headers=self._headers,
                    params=params,
                    timeout=self.config.timeout_sec,
                )
                self._request_count += 1

                if response.status_code == 403:
                    remaining = response.headers.get("X-RateLimit-Remaining", "0")
                    if remaining == "0":
                        reset_time = int(response.headers.get("X-RateLimit-Reset", "0"))
                        wait = max(0, reset_time - time.time()) + 1
                        logger.warning(f"GitHub rate limit hit, waiting {wait:.0f}s")
                        time.sleep(min(wait, 60))
                        continue

                response.raise_for_status()
                return response.json()
            except Exception as e:
                self._error_count += 1
                logger.warning(f"GitHub API failed (attempt {attempt+1}/3): {endpoint} - {e}")
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))

        return None

    def _scrape_issues(self, repo: str) -> List[DatasetEntry]:
        """Scrape issues from a GitHub repository."""
        entries = []
        page = 1
        per_page = 100

        while len(entries) < self.config.max_pages:
            data = self._github_get(
                f"repos/{repo}/issues",
                params={
                    "state": "all",
                    "per_page": per_page,
                    "page": page,
                    "sort": "updated",
                    "direction": "desc",
                },
            )
            if not data or not isinstance(data, list) or len(data) == 0:
                break

            for issue in data:
                if issue.get("pull_request"):
                    continue

                title = issue.get("title", "")
                body = issue.get("body", "") or ""
                labels = [l.get("name", "") for l in issue.get("labels", [])]

                text = f"# {title}\n\n{body}"
                if len(text.strip()) < 20:
                    continue

                entry = self._make_entry(
                    text=text,
                    source_url=issue.get("html_url"),
                    metadata={
                        "issue_number": issue.get("number"),
                        "state": issue.get("state"),
                        "labels": labels,
                        "author": issue.get("user", {}).get("login"),
                        "comments_count": issue.get("comments", 0),
                    },
                )
                entries.append(entry)

            page += 1
            if len(data) < per_page:
                break

        logger.info(f"Scraped {len(entries)} issues from {repo}")
        return entries

    def _scrape_readme(self, repo: str) -> List[DatasetEntry]:
        """Scrape README file from a GitHub repository."""
        entries = []
        data = self._github_get(f"repos/{repo}/readme")
        if data and "content" in data:
            import base64
            try:
                content = base64.b64decode(data["content"]).decode("utf-8")
                if len(content.strip()) > 50:
                    entry = self._make_entry(
                        text=content,
                        source_url=data.get("html_url"),
                        metadata={"type": "readme", "encoding": data.get("encoding")},
                    )
                    entries.append(entry)
            except Exception as e:
                logger.error(f"Failed to decode README: {e}")
        return entries

    def _scrape_code_files(self, repo: str, extensions: Optional[List[str]] = None) -> List[DatasetEntry]:
        """Scrape code files from a repository."""
        extensions = extensions or [".py", ".js", ".ts", ".md", ".rst"]
        entries = []

        data = self._github_get(f"repos/{repo}/git/trees/HEAD", params={"recursive": "1"})
        if not data or "tree" not in data:
            return entries

        for item in data["tree"]:
            if item.get("type") != "blob":
                continue
            path = item.get("path", "")
            if not any(path.endswith(ext) for ext in extensions):
                continue
            if item.get("size", 0) > 100000:
                continue

            if len(entries) >= self.config.max_pages:
                break

            blob_data = self._github_get(f"repos/{repo}/git/blobs/{item['sha']}")
            if blob_data and "content" in blob_data:
                import base64
                try:
                    content = base64.b64decode(blob_data["content"]).decode("utf-8")
                    if len(content.strip()) > 20:
                        entry = self._make_entry(
                            text=content,
                            source_url=f"https://github.com/{repo}/blob/HEAD/{path}",
                            metadata={
                                "type": "code",
                                "path": path,
                                "size": item.get("size"),
                                "extension": Path(path).suffix,
                            },
                        )
                        entries.append(entry)
                except Exception:
                    pass

        logger.info(f"Scraped {len(entries)} code files from {repo}")
        return entries

    def scrape(self) -> List[DatasetEntry]:
        """Scrape content from configured GitHub repository."""
        entries = []
        repo = self.config.github_repo

        if not repo:
            for url in self.config.urls:
                parsed = urlparse(url)
                if "github.com" in parsed.netloc:
                    parts = parsed.path.strip("/").split("/")
                    if len(parts) >= 2:
                        repo = f"{parts[0]}/{parts[1]}"
                        break

        if not repo:
            logger.error("No GitHub repository specified")
            return entries

        logger.info(f"Scraping GitHub repository: {repo}")

        entries.extend(self._scrape_readme(repo))
        entries.extend(self._scrape_issues(repo))
        entries.extend(self._scrape_code_files(repo))

        logger.info(f"GitHub scraping complete: {len(entries)} entries from {repo}")
        return entries


def create_scraper(config: ScraperConfig) -> BaseScraper:
    """Factory function to create the appropriate scraper."""
    scrapers = {
        SourceType.WEB: WebScraper,
        SourceType.PDF: PDFScraper,
        SourceType.API: APIScraper,
        SourceType.GITHUB: GitHubScraper,
    }
    source_type = SourceType(config.source_type)
    scraper_class = scrapers.get(source_type)
    if scraper_class is None:
        raise ScraperError(f"No scraper available for source type: {config.source_type}")
    return scraper_class(config)
