"""
Google Shopping API Client using SerpApi

This module provides a client for fetching product data from Google Shopping
via the SerpApi service.
"""

import os
import json
import hashlib
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any

import pandas as pd
from serpapi import GoogleSearch
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class GoogleShoppingClient:
    """
    Client for fetching Google Shopping data via SerpApi.
    
    Features:
    - Search products by query and category
    - Caching to minimize API calls
    - Rate limiting support
    - Data transformation to pandas DataFrame
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        cache_dir: str = "data/raw",
        cache_ttl_hours: int = 24
    ):
        """
        Initialize the Google Shopping client.
        
        Args:
            api_key: SerpApi API key (defaults to SERPAPI_KEY env var)
            cache_dir: Directory for caching API responses
            cache_ttl_hours: Cache time-to-live in hours
        """
        self.api_key = api_key or os.getenv("SERPAPI_KEY")
        if not self.api_key:
            raise ValueError(
                "SerpApi key not found. Set SERPAPI_KEY environment variable "
                "or pass api_key parameter."
            )
        
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_ttl = timedelta(hours=cache_ttl_hours)
        
        # Default categories
        self.categories = {
            "electronics": "Electronics",
            "fashion": "Apparel & Accessories",
            "skincare": "Health & Beauty",
            "furniture": "Home & Garden"
        }
    
    def _get_cache_path(self, query: str, params: Dict) -> Path:
        """Generate cache file path based on query parameters."""
        cache_key = hashlib.md5(
            f"{query}_{json.dumps(params, sort_keys=True)}".encode()
        ).hexdigest()
        return self.cache_dir / f"shopping_{cache_key}.json"
    
    def _is_cache_valid(self, cache_path: Path) -> bool:
        """Check if cached data is still valid."""
        if not cache_path.exists():
            return False
        
        mtime = datetime.fromtimestamp(cache_path.stat().st_mtime)
        return datetime.now() - mtime < self.cache_ttl
    
    def _load_cache(self, cache_path: Path) -> Optional[Dict]:
        """Load data from cache."""
        if self._is_cache_valid(cache_path):
            with open(cache_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None
    
    def _save_cache(self, cache_path: Path, data: Dict) -> None:
        """Save data to cache."""
        with open(cache_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, default=str)
    
    def search_products(
        self,
        query: str,
        location: str = "United States",
        num_results: int = 100,
        min_price: Optional[float] = None,
        max_price: Optional[float] = None,
        use_cache: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Search for products on Google Shopping.
        
        Args:
            query: Search query string
            location: Geographic location for search
            num_results: Maximum number of results to fetch
            min_price: Minimum price filter
            max_price: Maximum price filter
            use_cache: Whether to use cached results
            
        Returns:
            List of product dictionaries
        """
        params = {
            "engine": "google_shopping",
            "q": query,
            "location": location,
            "hl": "en",
            "gl": "us",
            "api_key": self.api_key,
            "num": min(num_results, 100)  # API max is 100 per page
        }
        
        # Add price filters if specified
        if min_price is not None:
            params["tbs"] = f"mr:1,price:1,ppr_min:{min_price}"
        if max_price is not None:
            tbs = params.get("tbs", "mr:1,price:1")
            params["tbs"] = f"{tbs},ppr_max:{max_price}"
        
        # Check cache
        cache_path = self._get_cache_path(query, params)
        if use_cache:
            cached_data = self._load_cache(cache_path)
            if cached_data:
                print(f"📦 Using cached data for: {query}")
                return cached_data.get("shopping_results", [])
        
        # Fetch from API
        print(f"🔍 Fetching from Google Shopping: {query}")
        try:
            search = GoogleSearch(params)
            results = search.get_dict()
            
            # Save to cache
            self._save_cache(cache_path, results)
            
            return results.get("shopping_results", [])
        
        except Exception as e:
            print(f"❌ Error fetching data: {e}")
            return []
    
    def search_category(
        self,
        category: str,
        num_products: int = 50,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Search for products in a specific category.
        
        Args:
            category: Category key (electronics, fashion, skincare, furniture)
            num_products: Number of products to fetch
            **kwargs: Additional parameters for search_products
            
        Returns:
            List of product dictionaries
        """
        category_name = self.categories.get(
            category.lower(),
            category
        )
        return self.search_products(
            query=category_name,
            num_results=num_products,
            **kwargs
        )
    
    def fetch_all_categories(
        self,
        categories: Optional[List[str]] = None,
        products_per_category: int = 50
    ) -> Dict[str, List[Dict]]:
        """
        Fetch products from multiple categories.
        
        Args:
            categories: List of category keys (defaults to all)
            products_per_category: Products to fetch per category
            
        Returns:
            Dictionary mapping category to product list
        """
        categories = categories or list(self.categories.keys())
        results = {}
        
        for category in categories:
            print(f"\n📂 Fetching category: {category}")
            products = self.search_category(
                category,
                num_products=products_per_category
            )
            results[category] = products
            print(f"   Found {len(products)} products")
        
        return results
    
    def to_dataframe(
        self,
        products: List[Dict[str, Any]],
        category: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Convert product list to pandas DataFrame.
        
        Args:
            products: List of product dictionaries
            category: Category label to add
            
        Returns:
            Pandas DataFrame with cleaned product data
        """
        if not products:
            return pd.DataFrame()
        
        # Extract relevant fields
        rows = []
        for product in products:
            row = {
                "product_id": product.get("product_id", ""),
                "title": product.get("title", ""),
                "link": product.get("link", ""),
                "source": product.get("source", ""),
                "price": self._parse_price(product.get("price", "")),
                "extracted_price": product.get("extracted_price"),
                "old_price": self._parse_price(product.get("old_price", "")),
                "rating": product.get("rating"),
                "reviews": product.get("reviews", 0),
                "thumbnail": product.get("thumbnail", ""),
                "delivery": product.get("delivery", ""),
                "category": category
            }
            rows.append(row)
        
        df = pd.DataFrame(rows)
        
        # Clean price column
        df["price"] = pd.to_numeric(df["price"], errors="coerce")
        df["old_price"] = pd.to_numeric(df["old_price"], errors="coerce")
        
        # Calculate discount
        df["discount_pct"] = (
            (df["old_price"] - df["price"]) / df["old_price"] * 100
        ).fillna(0).clip(lower=0)
        
        return df
    
    @staticmethod
    def _parse_price(price_str: str) -> Optional[float]:
        """Parse price string to float."""
        if not price_str:
            return None
        
        # Remove currency symbols and commas
        cleaned = price_str.replace("$", "").replace(",", "").strip()
        
        try:
            return float(cleaned)
        except ValueError:
            return None


if __name__ == "__main__":
    # Example usage
    client = GoogleShoppingClient()
    
    # Search for electronics
    products = client.search_products("smartphone", num_results=10)
    print(f"\nFound {len(products)} products")
    
    # Convert to DataFrame
    df = client.to_dataframe(products, category="electronics")
    print(df[["title", "price", "rating"]].head())
