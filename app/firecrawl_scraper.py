import requests
import logging
from typing import Dict, List, Optional
from firecrawl import FirecrawlApp
from .config import FIRECRAWL_API_KEY, OPENROUTER_API_KEY, OPENROUTER_BASE_URL, GEMINI_MODEL

logger = logging.getLogger(__name__)

class FirecrawlScraper:
    """AI-powered web scraping for educational content using Firecrawl"""
    
    def __init__(self):
        self.firecrawl_app = FirecrawlApp(api_key=FIRECRAWL_API_KEY) if FIRECRAWL_API_KEY else None
        self.headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "Zava Educational AI"
        }
        
        # Educational websites to prioritize
        self.educational_sites = [
            "khanacademy.org",
            "coursera.org",
            "edx.org",
            "mit.edu",
            "stanford.edu",
            "wikipedia.org",
            "britannica.com",
            "mathworld.wolfram.com",
            "physicsworld.com",
            "chemguide.co.uk"
        ]
    
    def search_educational_content(self, query: str, subject: str = None) -> Dict:
        """Search for educational content using AI-powered web scraping"""
        try:
            if not self.firecrawl_app:
                logger.error("Firecrawl API key not configured")
                return {"success": False, "error": "Firecrawl not configured"}
            
            # Generate search URLs using AI
            search_urls = self._generate_search_urls(query, subject)
            
            # Scrape content from educational sites
            scraped_content = []
            for url in search_urls[:3]:  # Limit to top 3 URLs
                content = self._scrape_url(url)
                if content:
                    scraped_content.append(content)
            
            if not scraped_content:
                return {"success": False, "error": "No content found"}
            
            # Process and filter content
            processed_content = self._process_scraped_content(scraped_content, query)
            
            return {
                "success": True,
                "content": processed_content,
                "sources": [item["url"] for item in scraped_content],
                "total_results": len(scraped_content)
            }
            
        except Exception as e:
            logger.error(f"Web scraping error: {str(e)}")
            return {"success": False, "error": str(e)}
    
    def _generate_search_urls(self, query: str, subject: str = None) -> List[str]:
        """AI-powered generation of educational search URLs"""
        try:
            prompt = f"""Generate 3 educational website URLs to search for this query. Focus on reputable educational sites.

Query: "{query}"
Subject: {subject or "general"}

Prioritize these educational sites:
- Khan Academy (khanacademy.org)
- Wikipedia (wikipedia.org)
- MIT OpenCourseWare (ocw.mit.edu)
- Coursera (coursera.org)
- Britannica (britannica.com)

Return JSON array of URLs: ["url1", "url2", "url3"]

Return ONLY valid JSON:"""

            payload = {
                "model": GEMINI_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
                "max_tokens": 300
            }
            
            response = requests.post(
                f"{OPENROUTER_BASE_URL}/chat/completions",
                headers=self.headers,
                json=payload,
                timeout=15
            )
            
            if response.status_code == 200:
                ai_response = response.json()["choices"][0]["message"]["content"]
                urls = self._extract_json_response(ai_response)
                return urls if isinstance(urls, list) else []
            else:
                return self._fallback_urls(query, subject)
                
        except Exception as e:
            logger.error(f"URL generation error: {str(e)}")
            return self._fallback_urls(query, subject)
    
    def _scrape_url(self, url: str) -> Optional[Dict]:
        """Scrape content from a single URL using Firecrawl"""
        try:
            result = self.firecrawl_app.scrape_url(
                url,
                params={
                    'formats': ['markdown'],
                    'onlyMainContent': True,
                    'includeTags': ['h1', 'h2', 'h3', 'p', 'li'],
                    'excludeTags': ['nav', 'footer', 'aside', 'script']
                }
            )
            
            if result and result.get('markdown'):
                return {
                    "url": url,
                    "content": result['markdown'],
                    "title": result.get('metadata', {}).get('title', ''),
                    "description": result.get('metadata', {}).get('description', '')
                }
            
            return None
            
        except Exception as e:
            logger.error(f"Scraping error for {url}: {str(e)}")
            return None
    
    def _process_scraped_content(self, scraped_content: List[Dict], query: str) -> str:
        """Process and combine scraped content using AI"""
        try:
            # Combine all content
            combined_content = "\n\n".join([
                f"Source: {item['title']} ({item['url']})\n{item['content'][:1000]}..."
                for item in scraped_content
            ])
            
            prompt = f"""Process this scraped educational content to answer the query. Extract the most relevant information and create a comprehensive educational response.

Query: "{query}"

Scraped Content:
{combined_content}

Create a well-structured educational response that:
1. Directly answers the query
2. Includes relevant examples
3. Provides educational context
4. Cites sources appropriately

Return a comprehensive educational response:"""

            payload = {
                "model": GEMINI_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
                "max_tokens": 800
            }
            
            response = requests.post(
                f"{OPENROUTER_BASE_URL}/chat/completions",
                headers=self.headers,
                json=payload,
                timeout=20
            )
            
            if response.status_code == 200:
                return response.json()["choices"][0]["message"]["content"].strip()
            else:
                return self._fallback_content_processing(scraped_content)
                
        except Exception as e:
            logger.error(f"Content processing error: {str(e)}")
            return self._fallback_content_processing(scraped_content)
    
    def _fallback_urls(self, query: str, subject: str = None) -> List[str]:
        """Fallback URL generation"""
        base_urls = [
            f"https://en.wikipedia.org/wiki/{query.replace(' ', '_')}",
            f"https://www.khanacademy.org/search?page_search_query={query.replace(' ', '%20')}",
            f"https://www.britannica.com/search?query={query.replace(' ', '%20')}"
        ]
        return base_urls
    
    def _fallback_content_processing(self, scraped_content: List[Dict]) -> str:
        """Fallback content processing"""
        if not scraped_content:
            return "No educational content found from web sources."
        
        # Simple concatenation of content
        processed = "Educational content from web sources:\n\n"
        for item in scraped_content:
            processed += f"From {item['title']}:\n{item['content'][:500]}...\n\n"
        
        return processed
    
    def _extract_json_response(self, ai_response: str) -> List[str]:
        """Extract JSON from AI response"""
        try:
            import json
            if "```json" in ai_response:
                json_str = ai_response.split("```json")[1].split("```")[0].strip()
            else:
                json_str = ai_response.strip()
            
            return json.loads(json_str)
        except:
            return []
