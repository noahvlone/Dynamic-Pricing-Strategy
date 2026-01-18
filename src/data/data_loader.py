"""
Data Loader for Dynamic Pricing

Unified interface for loading data from SerpApi or mock generator.
"""

import os
from pathlib import Path
from typing import Dict, Optional, Union
import pandas as pd
import yaml
from dotenv import load_dotenv

from .serpapi_client import GoogleShoppingClient
from .mock_data_generator import MockDataGenerator


class DataLoader:
    """
    Unified data loader that can fetch from SerpApi or generate mock data.
    
    Usage:
        loader = DataLoader()
        data = loader.load_data(use_mock=True)  # For development
        data = loader.load_data(use_mock=False)  # For production (uses API)
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize the data loader.
        
        Args:
            config_path: Path to configuration file
        """
        load_dotenv()
        
        # Load configuration
        self.config = self._load_config(config_path)
        
        # Initialize clients
        self.serpapi_client = None
        self.mock_generator = MockDataGenerator()
        
        # Data cache
        self._catalog: Optional[pd.DataFrame] = None
        self._sales: Optional[pd.DataFrame] = None
        self._competitors: Optional[pd.DataFrame] = None
    
    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file."""
        config_file = Path(config_path)
        if config_file.exists():
            with open(config_file, 'r') as f:
                return yaml.safe_load(f)
        return {}
    
    def _init_serpapi_client(self) -> GoogleShoppingClient:
        """Initialize SerpApi client with configuration."""
        if self.serpapi_client is None:
            data_config = self.config.get("data", {})
            self.serpapi_client = GoogleShoppingClient(
                cache_dir=data_config.get("cache_dir", "data/raw"),
                cache_ttl_hours=data_config.get("cache_ttl_hours", 24)
            )
        return self.serpapi_client
    
    def load_data(
        self,
        use_mock: bool = True,
        categories: Optional[list] = None,
        products_per_category: int = 20,
        days_history: int = 365,
        force_refresh: bool = False
    ) -> Dict[str, pd.DataFrame]:
        """
        Load data from either mock generator or SerpApi.
        
        Args:
            use_mock: If True, use mock data; if False, use SerpApi
            categories: List of categories to load
            products_per_category: Products per category
            days_history: Days of sales history (mock only)
            force_refresh: Force reload even if cached
            
        Returns:
            Dictionary with catalog, sales, and competitors DataFrames
        """
        # Use configured categories if not specified
        categories = categories or self.config.get(
            "categories",
            ["electronics", "fashion", "skincare", "furniture"]
        )
        
        # Check cache
        if not force_refresh and self._catalog is not None:
            return {
                "catalog": self._catalog,
                "sales": self._sales,
                "competitors": self._competitors
            }
        
        if use_mock:
            print("🎲 Using mock data generator...")
            data = self.mock_generator.generate_complete_dataset(
                categories=categories,
                products_per_category=products_per_category,
                days_history=days_history
            )
        else:
            print("🌐 Fetching from Google Shopping API...")
            data = self._load_from_serpapi(categories, products_per_category)
        
        # Cache the data
        self._catalog = data["catalog"]
        self._sales = data.get("sales")
        self._competitors = data.get("competitors")
        
        return data
    
    def _load_from_serpapi(
        self,
        categories: list,
        products_per_category: int
    ) -> Dict[str, pd.DataFrame]:
        """Load data from SerpApi."""
        client = self._init_serpapi_client()
        
        # Fetch products for each category
        all_products = []
        for category in categories:
            products = client.search_category(
                category,
                num_products=products_per_category
            )
            df = client.to_dataframe(products, category=category)
            all_products.append(df)
        
        catalog = pd.concat(all_products, ignore_index=True)
        
        # Add synthetic fields needed for pricing
        catalog["product_id"] = [
            f"{row['category'][:3].upper()}-{i+1:04d}"
            for i, row in catalog.iterrows()
        ]
        
        # Estimate cost based on typical margins
        margin_estimates = {
            "electronics": 0.25,
            "fashion": 0.55,
            "skincare": 0.60,
            "furniture": 0.40
        }
        catalog["margin"] = catalog["category"].map(
            lambda x: margin_estimates.get(x, 0.40)
        )
        catalog["cost"] = catalog["price"] * (1 - catalog["margin"])
        
        # Estimate elasticity based on category
        elasticity_estimates = {
            "electronics": -1.8,
            "fashion": -2.2,
            "skincare": -1.3,
            "furniture": -1.0
        }
        catalog["elasticity"] = catalog["category"].map(
            lambda x: elasticity_estimates.get(x, -1.5)
        )
        
        catalog["base_price"] = catalog["price"]
        catalog["current_price"] = catalog["price"]
        catalog["base_demand"] = 100  # Default estimate
        
        # Generate synthetic sales history
        sales = self.mock_generator.generate_sales_history(catalog)
        
        # Generate competitor prices
        competitors = self.mock_generator.generate_competitor_prices(catalog)
        
        return {
            "catalog": catalog,
            "sales": sales,
            "competitors": competitors
        }
    
    def save_data(
        self,
        data: Dict[str, pd.DataFrame],
        output_dir: str = "data/processed"
    ) -> None:
        """
        Save data to CSV files.
        
        Args:
            data: Dictionary of DataFrames to save
            output_dir: Output directory
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for name, df in data.items():
            if df is not None:
                filepath = output_path / f"{name}.csv"
                df.to_csv(filepath, index=False)
                print(f"💾 Saved {name} to {filepath}")
    
    def load_from_csv(
        self,
        input_dir: str = "data/processed"
    ) -> Dict[str, pd.DataFrame]:
        """
        Load data from saved CSV files.
        
        Args:
            input_dir: Directory with CSV files
            
        Returns:
            Dictionary of loaded DataFrames
        """
        input_path = Path(input_dir)
        data = {}
        
        for name in ["catalog", "sales", "competitors"]:
            filepath = input_path / f"{name}.csv"
            if filepath.exists():
                df = pd.read_csv(filepath)
                if name == "sales" and "date" in df.columns:
                    df["date"] = pd.to_datetime(df["date"])
                data[name] = df
                print(f"📂 Loaded {name} from {filepath}")
        
        return data
    
    @property
    def catalog(self) -> Optional[pd.DataFrame]:
        """Get cached catalog DataFrame."""
        return self._catalog
    
    @property
    def sales(self) -> Optional[pd.DataFrame]:
        """Get cached sales DataFrame."""
        return self._sales
    
    @property
    def competitors(self) -> Optional[pd.DataFrame]:
        """Get cached competitors DataFrame."""
        return self._competitors


if __name__ == "__main__":
    # Example usage
    loader = DataLoader()
    
    # Load mock data
    data = loader.load_data(use_mock=True, days_history=90)
    
    print("\n📊 Data Summary:")
    print(f"Catalog: {len(data['catalog'])} products")
    print(f"Sales: {len(data['sales'])} records")
    print(f"Competitors: {len(data['competitors'])} price points")
    
    # Save to CSV
    loader.save_data(data)
