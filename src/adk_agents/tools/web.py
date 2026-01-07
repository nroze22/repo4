"""
Web Tools for ADK Agents.

Tools for web search, fetching, and scraping.
Includes Gemini-powered grounded search for accurate, up-to-date information.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from datetime import datetime
from typing import Any
from urllib.parse import quote_plus, urljoin, urlparse

import httpx
from pydantic import BaseModel, Field

from adk_agents.core.tools import Tool, ToolDefinition, ToolParameter, ToolError


class GeminiGroundedSearchTool(Tool):
    """
    Grounded search using Google Gemini with Google Search grounding.

    This tool uses Gemini's built-in grounding capability to provide
    accurate, up-to-date information backed by Google Search results.
    Much more reliable than traditional web scraping.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-1.5-flash",
        timeout_seconds: float = 60.0,
    ):
        super().__init__(
            name="gemini_grounded_search",
            description="Search for information using Gemini with Google Search grounding",
            timeout_seconds=timeout_seconds,
            tags=["web", "search", "grounded", "gemini"],
        )
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        self.model = model
        self._client = None

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                ToolParameter(
                    name="query",
                    type="str",
                    description="The search query or question to answer",
                    required=True,
                ),
                ToolParameter(
                    name="detailed",
                    type="bool",
                    description="Whether to provide a detailed response",
                    required=False,
                    default=True,
                ),
            ],
            returns="dict",
            returns_description="Search results with grounded answer, sources, and citations",
            tags=self.tags,
        )

    async def _ensure_client(self):
        """Initialize the Gemini client lazily."""
        if self._client is None:
            try:
                import google.generativeai as genai
                from google.generativeai import protos

                genai.configure(api_key=self.api_key)
                self._client = genai
                self._protos = protos
            except ImportError:
                raise ToolError(
                    "google-generativeai package required: pip install google-generativeai",
                    tool_name=self.name,
                )

    async def execute(
        self,
        query: str,
        detailed: bool = True,
    ) -> dict[str, Any]:
        """Execute grounded search using Gemini."""
        await self._ensure_client()

        try:
            # Configure the model with Google Search grounding
            model = self._client.GenerativeModel(
                model_name=self.model,
                tools="google_search_retrieval",
            )

            # Create the prompt
            if detailed:
                prompt = f"""Based on current information from Google Search, please answer the following question thoroughly:

{query}

Provide a comprehensive answer with:
1. The main answer to the question
2. Key supporting facts
3. Any relevant context or nuances
4. Sources of information where available

Be specific and cite your sources."""
            else:
                prompt = f"Using current Google Search results, briefly answer: {query}"

            # Generate response with grounding
            response = await asyncio.to_thread(
                model.generate_content,
                prompt,
            )

            # Extract grounding metadata if available
            grounding_metadata = {}
            sources = []

            if hasattr(response, 'candidates') and response.candidates:
                candidate = response.candidates[0]

                if hasattr(candidate, 'grounding_metadata'):
                    gm = candidate.grounding_metadata

                    if hasattr(gm, 'grounding_chunks'):
                        for chunk in gm.grounding_chunks:
                            if hasattr(chunk, 'web'):
                                sources.append({
                                    "title": getattr(chunk.web, 'title', ''),
                                    "url": getattr(chunk.web, 'uri', ''),
                                })

                    if hasattr(gm, 'grounding_supports'):
                        grounding_metadata['supports'] = [
                            {
                                "text": getattr(s, 'segment', {}).get('text', ''),
                                "confidence": getattr(s, 'confidence_scores', []),
                            }
                            for s in gm.grounding_supports
                        ]

                    if hasattr(gm, 'search_entry_point'):
                        grounding_metadata['search_query'] = getattr(
                            gm.search_entry_point, 'rendered_content', ''
                        )

            return {
                "query": query,
                "answer": response.text,
                "sources": sources,
                "grounding_metadata": grounding_metadata,
                "model": self.model,
                "grounded": True,
            }

        except Exception as e:
            # Fall back to non-grounded search if grounding fails
            return await self._fallback_search(query, str(e))

    async def _fallback_search(self, query: str, error: str) -> dict[str, Any]:
        """Fallback to regular Gemini if grounding is unavailable."""
        try:
            model = self._client.GenerativeModel(model_name=self.model)
            response = await asyncio.to_thread(
                model.generate_content,
                f"Please answer this question based on your knowledge: {query}"
            )

            return {
                "query": query,
                "answer": response.text,
                "sources": [],
                "grounding_metadata": {},
                "model": self.model,
                "grounded": False,
                "fallback_reason": error,
            }
        except Exception as e:
            raise ToolError(f"Search failed: {e}", tool_name=self.name)


class GeminiResearchTool(Tool):
    """
    Advanced research tool using Gemini for multi-query synthesis.

    Performs multiple grounded searches and synthesizes results
    into a comprehensive research report.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-1.5-pro",
        timeout_seconds: float = 120.0,
    ):
        super().__init__(
            name="gemini_research",
            description="Conduct comprehensive research on a topic using multiple searches",
            timeout_seconds=timeout_seconds,
            tags=["web", "research", "grounded", "gemini"],
        )
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        self.model = model
        self._search_tool = GeminiGroundedSearchTool(api_key=api_key)

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                ToolParameter(
                    name="topic",
                    type="str",
                    description="The topic to research",
                    required=True,
                ),
                ToolParameter(
                    name="aspects",
                    type="list",
                    description="Specific aspects to explore (optional)",
                    required=False,
                    default=[],
                ),
                ToolParameter(
                    name="depth",
                    type="str",
                    description="Research depth: 'quick', 'standard', 'deep'",
                    required=False,
                    default="standard",
                    enum=["quick", "standard", "deep"],
                ),
            ],
            returns="dict",
            returns_description="Comprehensive research report with findings and sources",
            tags=self.tags,
        )

    async def execute(
        self,
        topic: str,
        aspects: list[str] | None = None,
        depth: str = "standard",
    ) -> dict[str, Any]:
        """Execute comprehensive research."""
        aspects = aspects or []

        # Generate research queries based on depth
        if depth == "quick":
            queries = [topic]
        elif depth == "standard":
            queries = [
                topic,
                f"latest developments in {topic}",
                f"{topic} key facts and statistics",
            ]
            queries.extend([f"{topic} {aspect}" for aspect in aspects[:2]])
        else:  # deep
            queries = [
                topic,
                f"latest developments in {topic}",
                f"{topic} key facts and statistics",
                f"{topic} history and background",
                f"{topic} future trends and predictions",
                f"challenges and controversies in {topic}",
            ]
            queries.extend([f"{topic} {aspect}" for aspect in aspects])

        # Execute searches in parallel
        search_tasks = [
            self._search_tool.execute(query, detailed=True)
            for query in queries
        ]
        results = await asyncio.gather(*search_tasks, return_exceptions=True)

        # Compile findings
        all_findings = []
        all_sources = []

        for i, result in enumerate(results):
            if isinstance(result, Exception):
                continue

            all_findings.append({
                "query": queries[i],
                "answer": result.get("answer", ""),
                "grounded": result.get("grounded", False),
            })

            all_sources.extend(result.get("sources", []))

        # Deduplicate sources
        seen_urls = set()
        unique_sources = []
        for source in all_sources:
            url = source.get("url", "")
            if url and url not in seen_urls:
                seen_urls.add(url)
                unique_sources.append(source)

        # Synthesize report
        synthesis = self._synthesize_findings(topic, all_findings)

        return {
            "topic": topic,
            "depth": depth,
            "queries_executed": len(queries),
            "findings": all_findings,
            "synthesis": synthesis,
            "sources": unique_sources[:20],  # Top 20 sources
            "timestamp": datetime.now().isoformat(),
        }

    def _synthesize_findings(
        self,
        topic: str,
        findings: list[dict[str, Any]],
    ) -> str:
        """Synthesize findings into a coherent summary."""
        if not findings:
            return f"No findings available for '{topic}'."

        sections = [f"# Research Summary: {topic}\n"]

        for finding in findings:
            query = finding.get("query", "")
            answer = finding.get("answer", "")

            if answer:
                sections.append(f"## {query}\n{answer}\n")

        return "\n".join(sections)


class SearchResult(BaseModel):
    """A single search result."""
    title: str
    url: str
    snippet: str
    source: str = ""
    published_date: str | None = None


class WebSearchTool(Tool):
    """
    Web search tool using multiple search providers.

    Supports:
    - Google Custom Search API
    - Bing Search API
    - DuckDuckGo (no API key required)
    - Serper API
    """

    def __init__(
        self,
        provider: str = "duckduckgo",
        api_key: str | None = None,
        max_results: int = 10,
        timeout_seconds: float = 30.0,
    ):
        super().__init__(
            name="web_search",
            description="Search the web for information on any topic",
            timeout_seconds=timeout_seconds,
            tags=["web", "search", "information"],
        )
        self.provider = provider
        self.api_key = api_key or os.getenv(f"{provider.upper()}_API_KEY")
        self.max_results = max_results

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                ToolParameter(
                    name="query",
                    type="str",
                    description="The search query",
                    required=True,
                ),
                ToolParameter(
                    name="num_results",
                    type="int",
                    description="Number of results to return (max 20)",
                    required=False,
                    default=5,
                ),
                ToolParameter(
                    name="search_type",
                    type="str",
                    description="Type of search: 'web', 'news', 'images'",
                    required=False,
                    default="web",
                    enum=["web", "news", "images"],
                ),
            ],
            returns="list[SearchResult]",
            returns_description="List of search results with title, URL, and snippet",
            tags=self.tags,
        )

    async def execute(
        self,
        query: str,
        num_results: int = 5,
        search_type: str = "web",
    ) -> list[dict[str, Any]]:
        """Execute web search."""
        num_results = min(num_results, self.max_results)

        if self.provider == "duckduckgo":
            return await self._search_duckduckgo(query, num_results)
        elif self.provider == "google":
            return await self._search_google(query, num_results, search_type)
        elif self.provider == "bing":
            return await self._search_bing(query, num_results, search_type)
        elif self.provider == "serper":
            return await self._search_serper(query, num_results, search_type)
        else:
            return await self._search_duckduckgo(query, num_results)

    async def _search_duckduckgo(
        self,
        query: str,
        num_results: int,
    ) -> list[dict[str, Any]]:
        """Search using DuckDuckGo HTML scraping."""
        url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"

        async with httpx.AsyncClient() as client:
            response = await client.get(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
                },
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()

        # Parse results from HTML
        results = []
        html = response.text

        # Simple regex-based parsing
        result_pattern = r'<a class="result__a" href="([^"]+)"[^>]*>([^<]+)</a>'
        snippet_pattern = r'<a class="result__snippet"[^>]*>([^<]+)</a>'

        urls = re.findall(result_pattern, html)
        snippets = re.findall(snippet_pattern, html)

        for i, (url, title) in enumerate(urls[:num_results]):
            snippet = snippets[i] if i < len(snippets) else ""
            results.append({
                "title": title.strip(),
                "url": url,
                "snippet": snippet.strip(),
                "source": "duckduckgo",
            })

        return results

    async def _search_google(
        self,
        query: str,
        num_results: int,
        search_type: str,
    ) -> list[dict[str, Any]]:
        """Search using Google Custom Search API."""
        if not self.api_key:
            raise ToolError("Google API key required", tool_name=self.name)

        cx = os.getenv("GOOGLE_CSE_ID", "")
        url = "https://www.googleapis.com/customsearch/v1"
        params = {
            "key": self.api_key,
            "cx": cx,
            "q": query,
            "num": num_results,
        }

        if search_type == "images":
            params["searchType"] = "image"

        async with httpx.AsyncClient() as client:
            response = await client.get(url, params=params, timeout=self.timeout_seconds)
            response.raise_for_status()
            data = response.json()

        results = []
        for item in data.get("items", []):
            results.append({
                "title": item.get("title", ""),
                "url": item.get("link", ""),
                "snippet": item.get("snippet", ""),
                "source": "google",
            })

        return results

    async def _search_bing(
        self,
        query: str,
        num_results: int,
        search_type: str,
    ) -> list[dict[str, Any]]:
        """Search using Bing Search API."""
        if not self.api_key:
            raise ToolError("Bing API key required", tool_name=self.name)

        url = "https://api.bing.microsoft.com/v7.0/search"
        if search_type == "news":
            url = "https://api.bing.microsoft.com/v7.0/news/search"
        elif search_type == "images":
            url = "https://api.bing.microsoft.com/v7.0/images/search"

        headers = {"Ocp-Apim-Subscription-Key": self.api_key}
        params = {"q": query, "count": num_results}

        async with httpx.AsyncClient() as client:
            response = await client.get(
                url, headers=headers, params=params, timeout=self.timeout_seconds
            )
            response.raise_for_status()
            data = response.json()

        results = []
        items = data.get("webPages", {}).get("value", []) or data.get("value", [])

        for item in items:
            results.append({
                "title": item.get("name", ""),
                "url": item.get("url", ""),
                "snippet": item.get("snippet", item.get("description", "")),
                "source": "bing",
                "published_date": item.get("datePublished"),
            })

        return results

    async def _search_serper(
        self,
        query: str,
        num_results: int,
        search_type: str,
    ) -> list[dict[str, Any]]:
        """Search using Serper API."""
        if not self.api_key:
            raise ToolError("Serper API key required", tool_name=self.name)

        url = "https://google.serper.dev/search"
        if search_type == "news":
            url = "https://google.serper.dev/news"
        elif search_type == "images":
            url = "https://google.serper.dev/images"

        headers = {
            "X-API-KEY": self.api_key,
            "Content-Type": "application/json",
        }
        data = {"q": query, "num": num_results}

        async with httpx.AsyncClient() as client:
            response = await client.post(
                url, headers=headers, json=data, timeout=self.timeout_seconds
            )
            response.raise_for_status()
            result = response.json()

        results = []
        for item in result.get("organic", []):
            results.append({
                "title": item.get("title", ""),
                "url": item.get("link", ""),
                "snippet": item.get("snippet", ""),
                "source": "serper",
            })

        return results


class WebFetchTool(Tool):
    """
    Fetch and extract content from web pages.

    Features:
    - HTML to text conversion
    - Metadata extraction
    - Content summarization
    """

    def __init__(
        self,
        timeout_seconds: float = 30.0,
        max_content_length: int = 50000,
    ):
        super().__init__(
            name="web_fetch",
            description="Fetch and extract content from a web page",
            timeout_seconds=timeout_seconds,
            tags=["web", "fetch", "content"],
        )
        self.max_content_length = max_content_length

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                ToolParameter(
                    name="url",
                    type="str",
                    description="The URL to fetch",
                    required=True,
                ),
                ToolParameter(
                    name="extract_mode",
                    type="str",
                    description="Extraction mode: 'text', 'html', 'markdown'",
                    required=False,
                    default="text",
                    enum=["text", "html", "markdown"],
                ),
                ToolParameter(
                    name="include_metadata",
                    type="bool",
                    description="Include page metadata (title, description, etc.)",
                    required=False,
                    default=True,
                ),
            ],
            returns="dict",
            returns_description="Page content and metadata",
            tags=self.tags,
        )

    async def execute(
        self,
        url: str,
        extract_mode: str = "text",
        include_metadata: bool = True,
    ) -> dict[str, Any]:
        """Fetch web page content."""
        async with httpx.AsyncClient() as client:
            response = await client.get(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
                },
                timeout=self.timeout_seconds,
                follow_redirects=True,
            )
            response.raise_for_status()

        html = response.text

        result = {
            "url": str(response.url),
            "status_code": response.status_code,
        }

        if include_metadata:
            result["metadata"] = self._extract_metadata(html)

        if extract_mode == "html":
            result["content"] = html[:self.max_content_length]
        elif extract_mode == "markdown":
            result["content"] = self._html_to_markdown(html)[:self.max_content_length]
        else:
            result["content"] = self._html_to_text(html)[:self.max_content_length]

        return result

    def _extract_metadata(self, html: str) -> dict[str, Any]:
        """Extract metadata from HTML."""
        metadata = {}

        # Title
        title_match = re.search(r"<title[^>]*>([^<]+)</title>", html, re.IGNORECASE)
        if title_match:
            metadata["title"] = title_match.group(1).strip()

        # Meta description
        desc_match = re.search(
            r'<meta[^>]+name=["\']description["\'][^>]+content=["\']([^"\']+)["\']',
            html,
            re.IGNORECASE,
        )
        if desc_match:
            metadata["description"] = desc_match.group(1).strip()

        # Open Graph tags
        og_patterns = {
            "og_title": r'<meta[^>]+property=["\']og:title["\'][^>]+content=["\']([^"\']+)["\']',
            "og_description": r'<meta[^>]+property=["\']og:description["\'][^>]+content=["\']([^"\']+)["\']',
            "og_image": r'<meta[^>]+property=["\']og:image["\'][^>]+content=["\']([^"\']+)["\']',
        }

        for key, pattern in og_patterns.items():
            match = re.search(pattern, html, re.IGNORECASE)
            if match:
                metadata[key] = match.group(1).strip()

        return metadata

    def _html_to_text(self, html: str) -> str:
        """Convert HTML to plain text."""
        # Remove scripts and styles
        text = re.sub(r"<script[^>]*>.*?</script>", "", html, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<style[^>]*>.*?</style>", "", text, flags=re.DOTALL | re.IGNORECASE)

        # Remove HTML tags
        text = re.sub(r"<[^>]+>", " ", text)

        # Decode HTML entities
        text = text.replace("&nbsp;", " ")
        text = text.replace("&amp;", "&")
        text = text.replace("&lt;", "<")
        text = text.replace("&gt;", ">")
        text = text.replace("&quot;", '"')

        # Clean up whitespace
        text = re.sub(r"\s+", " ", text)
        text = text.strip()

        return text

    def _html_to_markdown(self, html: str) -> str:
        """Convert HTML to Markdown."""
        # Remove scripts and styles
        md = re.sub(r"<script[^>]*>.*?</script>", "", html, flags=re.DOTALL | re.IGNORECASE)
        md = re.sub(r"<style[^>]*>.*?</style>", "", md, flags=re.DOTALL | re.IGNORECASE)

        # Convert headers
        for i in range(1, 7):
            md = re.sub(
                rf"<h{i}[^>]*>(.*?)</h{i}>",
                r"\n" + "#" * i + r" \1\n",
                md,
                flags=re.DOTALL | re.IGNORECASE,
            )

        # Convert paragraphs
        md = re.sub(r"<p[^>]*>(.*?)</p>", r"\n\1\n", md, flags=re.DOTALL | re.IGNORECASE)

        # Convert links
        md = re.sub(
            r'<a[^>]+href=["\']([^"\']+)["\'][^>]*>(.*?)</a>',
            r"[\2](\1)",
            md,
            flags=re.DOTALL | re.IGNORECASE,
        )

        # Convert bold/strong
        md = re.sub(r"<(b|strong)[^>]*>(.*?)</\1>", r"**\2**", md, flags=re.DOTALL | re.IGNORECASE)

        # Convert italic/em
        md = re.sub(r"<(i|em)[^>]*>(.*?)</\1>", r"*\2*", md, flags=re.DOTALL | re.IGNORECASE)

        # Convert lists
        md = re.sub(r"<li[^>]*>(.*?)</li>", r"\n- \1", md, flags=re.DOTALL | re.IGNORECASE)
        md = re.sub(r"</?[uo]l[^>]*>", "", md, flags=re.IGNORECASE)

        # Remove remaining tags
        md = re.sub(r"<[^>]+>", "", md)

        # Clean up whitespace
        md = re.sub(r"\n{3,}", "\n\n", md)
        md = md.strip()

        return md


class WebScrapeTool(Tool):
    """
    Advanced web scraping tool with CSS/XPath selectors.

    Features:
    - CSS selector support
    - Multiple element extraction
    - Table extraction
    - Link extraction
    """

    def __init__(self, timeout_seconds: float = 30.0):
        super().__init__(
            name="web_scrape",
            description="Scrape specific content from web pages using selectors",
            timeout_seconds=timeout_seconds,
            tags=["web", "scrape", "extraction"],
        )

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                ToolParameter(
                    name="url",
                    type="str",
                    description="The URL to scrape",
                    required=True,
                ),
                ToolParameter(
                    name="selectors",
                    type="dict",
                    description="Dictionary of name: CSS selector pairs",
                    required=True,
                ),
                ToolParameter(
                    name="extract_type",
                    type="str",
                    description="What to extract: 'text', 'html', 'attribute'",
                    required=False,
                    default="text",
                    enum=["text", "html", "attribute"],
                ),
                ToolParameter(
                    name="attribute",
                    type="str",
                    description="Attribute to extract (if extract_type is 'attribute')",
                    required=False,
                ),
            ],
            returns="dict",
            returns_description="Extracted content keyed by selector names",
            tags=self.tags,
        )

    async def execute(
        self,
        url: str,
        selectors: dict[str, str],
        extract_type: str = "text",
        attribute: str | None = None,
    ) -> dict[str, Any]:
        """Scrape content using selectors."""
        async with httpx.AsyncClient() as client:
            response = await client.get(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
                },
                timeout=self.timeout_seconds,
                follow_redirects=True,
            )
            response.raise_for_status()

        html = response.text
        results = {"url": str(response.url)}

        for name, selector in selectors.items():
            # Simple CSS selector implementation
            extracted = self._extract_by_selector(html, selector, extract_type, attribute)
            results[name] = extracted

        return results

    def _extract_by_selector(
        self,
        html: str,
        selector: str,
        extract_type: str,
        attribute: str | None,
    ) -> list[str]:
        """Extract content using a CSS-like selector."""
        # Simple implementation - supports tag, class, and id selectors
        results = []

        if selector.startswith("#"):
            # ID selector
            pattern = rf'<[^>]+id=["\']?{re.escape(selector[1:])}["\']?[^>]*>(.*?)</[^>]+>'
        elif selector.startswith("."):
            # Class selector
            pattern = rf'<[^>]+class=["\'][^"\']*{re.escape(selector[1:])}[^"\']*["\'][^>]*>(.*?)</[^>]+>'
        else:
            # Tag selector
            pattern = rf"<{re.escape(selector)}[^>]*>(.*?)</{re.escape(selector)}>"

        matches = re.findall(pattern, html, re.DOTALL | re.IGNORECASE)

        for match in matches:
            if extract_type == "html":
                results.append(match)
            elif extract_type == "attribute" and attribute:
                attr_match = re.search(
                    rf'{attribute}=["\']([^"\']+)["\']',
                    match,
                    re.IGNORECASE,
                )
                if attr_match:
                    results.append(attr_match.group(1))
            else:
                # Text extraction
                text = re.sub(r"<[^>]+>", "", match)
                text = re.sub(r"\s+", " ", text).strip()
                if text:
                    results.append(text)

        return results
