"""
Knowledge and Information Tools for ADK Agents.

Tools for accessing knowledge bases and fact-checking.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import quote_plus

import httpx

from adk_agents.core.tools import Tool, ToolDefinition, ToolParameter, ToolError


class WikipediaTool(Tool):
    """
    Wikipedia search and content retrieval tool.

    Features:
    - Search Wikipedia articles
    - Retrieve article summaries
    - Get full article content
    - Extract specific sections
    """

    BASE_URL = "https://en.wikipedia.org/api/rest_v1"
    API_URL = "https://en.wikipedia.org/w/api.php"

    def __init__(
        self,
        language: str = "en",
        timeout_seconds: float = 30.0,
    ):
        super().__init__(
            name="wikipedia",
            description="Search and retrieve information from Wikipedia",
            timeout_seconds=timeout_seconds,
            tags=["knowledge", "wikipedia", "encyclopedia"],
        )
        self.language = language
        self.base_url = f"https://{language}.wikipedia.org/api/rest_v1"
        self.api_url = f"https://{language}.wikipedia.org/w/api.php"

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                ToolParameter(
                    name="query",
                    type="str",
                    description="Search query or article title",
                    required=True,
                ),
                ToolParameter(
                    name="operation",
                    type="str",
                    description="Operation: 'search', 'summary', 'content', 'sections'",
                    required=False,
                    default="summary",
                    enum=["search", "summary", "content", "sections"],
                ),
                ToolParameter(
                    name="section",
                    type="str",
                    description="Specific section to retrieve (for 'content' operation)",
                    required=False,
                ),
            ],
            returns="dict",
            returns_description="Wikipedia content or search results",
            tags=self.tags,
        )

    async def execute(
        self,
        query: str,
        operation: str = "summary",
        section: str | None = None,
    ) -> dict[str, Any]:
        """Query Wikipedia."""
        if operation == "search":
            return await self._search(query)
        elif operation == "summary":
            return await self._get_summary(query)
        elif operation == "content":
            return await self._get_content(query, section)
        elif operation == "sections":
            return await self._get_sections(query)
        else:
            raise ToolError(f"Unknown operation: {operation}", tool_name=self.name)

    async def _search(self, query: str) -> dict[str, Any]:
        """Search Wikipedia for articles."""
        params = {
            "action": "opensearch",
            "search": query,
            "limit": 10,
            "format": "json",
        }

        async with httpx.AsyncClient() as client:
            response = await client.get(
                self.api_url,
                params=params,
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            data = response.json()

        # OpenSearch returns [query, titles, descriptions, urls]
        if len(data) >= 4:
            results = [
                {"title": title, "description": desc, "url": url}
                for title, desc, url in zip(data[1], data[2], data[3])
            ]
        else:
            results = []

        return {
            "query": query,
            "results": results,
            "count": len(results),
        }

    async def _get_summary(self, title: str) -> dict[str, Any]:
        """Get article summary."""
        encoded_title = quote_plus(title.replace(" ", "_"))
        url = f"{self.base_url}/page/summary/{encoded_title}"

        async with httpx.AsyncClient() as client:
            response = await client.get(
                url,
                timeout=self.timeout_seconds,
                follow_redirects=True,
            )

            if response.status_code == 404:
                # Try search instead
                search_result = await self._search(title)
                if search_result["results"]:
                    first_title = search_result["results"][0]["title"]
                    return await self._get_summary(first_title)
                raise ToolError(f"Article not found: {title}", tool_name=self.name)

            response.raise_for_status()
            data = response.json()

        return {
            "title": data.get("title", ""),
            "description": data.get("description", ""),
            "extract": data.get("extract", ""),
            "url": data.get("content_urls", {}).get("desktop", {}).get("page", ""),
            "thumbnail": data.get("thumbnail", {}).get("source"),
            "coordinates": data.get("coordinates"),
        }

    async def _get_content(
        self,
        title: str,
        section: str | None = None,
    ) -> dict[str, Any]:
        """Get full article content."""
        params = {
            "action": "query",
            "titles": title,
            "prop": "extracts|info",
            "exlimit": 1,
            "explaintext": True,
            "inprop": "url",
            "format": "json",
        }

        async with httpx.AsyncClient() as client:
            response = await client.get(
                self.api_url,
                params=params,
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            data = response.json()

        pages = data.get("query", {}).get("pages", {})
        if not pages:
            raise ToolError(f"Article not found: {title}", tool_name=self.name)

        page = list(pages.values())[0]
        if "missing" in page:
            raise ToolError(f"Article not found: {title}", tool_name=self.name)

        content = page.get("extract", "")

        # Extract specific section if requested
        if section:
            section_pattern = rf"== {re.escape(section)} ==\n(.*?)(?=\n== |\Z)"
            match = re.search(section_pattern, content, re.DOTALL | re.IGNORECASE)
            if match:
                content = match.group(1).strip()
            else:
                return {
                    "title": page.get("title", ""),
                    "section": section,
                    "content": None,
                    "error": f"Section '{section}' not found",
                }

        return {
            "title": page.get("title", ""),
            "section": section,
            "content": content[:10000],  # Limit content length
            "url": page.get("fullurl", ""),
            "truncated": len(content) > 10000,
        }

    async def _get_sections(self, title: str) -> dict[str, Any]:
        """Get article section structure."""
        params = {
            "action": "parse",
            "page": title,
            "prop": "sections",
            "format": "json",
        }

        async with httpx.AsyncClient() as client:
            response = await client.get(
                self.api_url,
                params=params,
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            data = response.json()

        if "error" in data:
            raise ToolError(data["error"].get("info", "Unknown error"), tool_name=self.name)

        sections = data.get("parse", {}).get("sections", [])

        return {
            "title": data.get("parse", {}).get("title", title),
            "sections": [
                {
                    "title": s.get("line", ""),
                    "level": int(s.get("level", 1)),
                    "index": s.get("index", ""),
                }
                for s in sections
            ],
            "count": len(sections),
        }


class FactCheckerTool(Tool):
    """
    Fact checking and verification tool.

    Uses multiple sources to verify claims and provide
    confidence scores for factual accuracy.
    """

    def __init__(self, timeout_seconds: float = 60.0):
        super().__init__(
            name="fact_checker",
            description="Verify claims and check facts using multiple sources",
            timeout_seconds=timeout_seconds,
            tags=["knowledge", "factcheck", "verification"],
        )
        self._wikipedia = WikipediaTool()

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                ToolParameter(
                    name="claim",
                    type="str",
                    description="The claim or statement to verify",
                    required=True,
                ),
                ToolParameter(
                    name="context",
                    type="str",
                    description="Additional context for the claim",
                    required=False,
                ),
            ],
            returns="dict",
            returns_description="Verification result with sources and confidence",
            tags=self.tags,
        )

    async def execute(
        self,
        claim: str,
        context: str | None = None,
    ) -> dict[str, Any]:
        """Verify a claim."""
        # Extract key entities and topics from claim
        keywords = self._extract_keywords(claim)

        sources = []
        evidence = []

        # Search Wikipedia for relevant articles
        for keyword in keywords[:3]:  # Limit searches
            try:
                search_result = await self._wikipedia._search(keyword)
                if search_result["results"]:
                    top_result = search_result["results"][0]
                    summary = await self._wikipedia._get_summary(top_result["title"])

                    sources.append({
                        "type": "wikipedia",
                        "title": summary.get("title", ""),
                        "url": summary.get("url", ""),
                    })

                    # Check if claim terms appear in summary
                    extract = summary.get("extract", "").lower()
                    claim_terms = set(claim.lower().split())

                    matching_terms = sum(1 for term in claim_terms if term in extract)
                    relevance = matching_terms / len(claim_terms) if claim_terms else 0

                    if relevance > 0.3:
                        evidence.append({
                            "source": summary.get("title", ""),
                            "excerpt": summary.get("extract", "")[:500],
                            "relevance": round(relevance, 2),
                        })

            except Exception:
                continue

        # Calculate confidence based on evidence
        if evidence:
            avg_relevance = sum(e["relevance"] for e in evidence) / len(evidence)
            confidence = min(0.9, avg_relevance + 0.3)
        else:
            confidence = 0.3

        # Determine verdict
        if confidence >= 0.7:
            verdict = "likely_true"
            explanation = "Multiple sources provide supporting evidence."
        elif confidence >= 0.5:
            verdict = "uncertain"
            explanation = "Some supporting evidence found, but verification incomplete."
        else:
            verdict = "unverified"
            explanation = "Insufficient evidence found to verify the claim."

        return {
            "claim": claim,
            "verdict": verdict,
            "confidence": round(confidence, 2),
            "explanation": explanation,
            "sources": sources,
            "evidence": evidence,
            "note": "This is an automated fact-check. Always verify important claims with authoritative sources.",
        }

    def _extract_keywords(self, text: str) -> list[str]:
        """Extract key terms from text for searching."""
        # Remove common words
        stopwords = {
            "the", "a", "an", "is", "are", "was", "were", "be", "been",
            "being", "have", "has", "had", "do", "does", "did", "will",
            "would", "could", "should", "may", "might", "must", "shall",
            "can", "need", "dare", "ought", "used", "to", "of", "in",
            "for", "on", "with", "at", "by", "from", "as", "into",
            "through", "during", "before", "after", "above", "below",
            "between", "under", "again", "further", "then", "once",
            "here", "there", "when", "where", "why", "how", "all",
            "each", "few", "more", "most", "other", "some", "such",
            "no", "nor", "not", "only", "own", "same", "so", "than",
            "too", "very", "just", "also", "now", "and", "but", "or",
            "if", "because", "until", "while", "that", "this", "it",
        }

        # Extract words and filter
        words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
        keywords = [w for w in words if w not in stopwords]

        # Prioritize capitalized words from original text
        capitalized = re.findall(r"\b[A-Z][a-zA-Z]+\b", text)
        for word in capitalized:
            if word.lower() in keywords:
                keywords.remove(word.lower())
                keywords.insert(0, word)

        return keywords[:10]
