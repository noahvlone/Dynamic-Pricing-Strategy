"""
Utility Functions for Dynamic Pricing

Common helper functions used across the project.
"""

import os
import yaml
import logging
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Dictionary with configuration values
    """
    config_file = Path(config_path)
    
    if not config_file.exists():
        # Return default configuration
        return {
            "categories": ["electronics", "fashion", "skincare", "furniture"],
            "data": {
                "cache_enabled": True,
                "cache_ttl_hours": 24,
                "max_products_per_category": 100
            },
            "model": {
                "xgboost": {
                    "n_estimators": 100,
                    "max_depth": 6,
                    "learning_rate": 0.1
                },
                "reinforcement_learning": {
                    "algorithm": "PPO",
                    "total_timesteps": 100000
                }
            }
        }
    
    with open(config_file, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def setup_logging(
    log_level: str = "INFO",
    log_file: Optional[str] = None
) -> logging.Logger:
    """
    Set up logging configuration.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional log file path
        
    Returns:
        Configured logger
    """
    logger = logging.getLogger("dynamic_pricing")
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        file_format = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)
    
    return logger


def format_currency(value: float, currency: str = "$") -> str:
    """
    Format a number as currency.
    
    Args:
        value: Numeric value
        currency: Currency symbol
        
    Returns:
        Formatted currency string
    """
    if abs(value) >= 1_000_000:
        return f"{currency}{value/1_000_000:.2f}M"
    elif abs(value) >= 1_000:
        return f"{currency}{value/1_000:.2f}K"
    else:
        return f"{currency}{value:,.2f}"


def format_percentage(value: float, decimals: int = 1) -> str:
    """
    Format a number as percentage.
    
    Args:
        value: Numeric value (already in percentage)
        decimals: Number of decimal places
        
    Returns:
        Formatted percentage string
    """
    sign = "+" if value > 0 else ""
    return f"{sign}{value:.{decimals}f}%"


def calculate_metrics(
    revenue: float,
    cost: float,
    sales_volume: int,
    previous_revenue: Optional[float] = None
) -> Dict[str, float]:
    """
    Calculate common business metrics.
    
    Args:
        revenue: Total revenue
        cost: Total cost
        sales_volume: Number of units sold
        previous_revenue: Previous period revenue for comparison
        
    Returns:
        Dictionary with calculated metrics
    """
    profit = revenue - cost
    
    metrics = {
        "revenue": round(revenue, 2),
        "cost": round(cost, 2),
        "profit": round(profit, 2),
        "margin_pct": round(profit / revenue * 100, 2) if revenue > 0 else 0,
        "avg_price": round(revenue / sales_volume, 2) if sales_volume > 0 else 0,
        "sales_volume": sales_volume
    }
    
    if previous_revenue is not None:
        metrics["revenue_change_pct"] = round(
            (revenue - previous_revenue) / previous_revenue * 100, 2
        ) if previous_revenue > 0 else 0
    
    return metrics


def get_elasticity_label(elasticity: float) -> str:
    """
    Get human-readable label for elasticity value.
    
    Args:
        elasticity: Price elasticity value
        
    Returns:
        Descriptive label
    """
    abs_e = abs(elasticity)
    
    if abs_e > 2.0:
        return "Highly Elastic"
    elif abs_e > 1.5:
        return "Elastic"
    elif abs_e > 1.0:
        return "Moderately Elastic"
    elif abs_e > 0.5:
        return "Inelastic"
    else:
        return "Highly Inelastic"


def get_price_recommendation(
    current_price: float,
    optimal_price: float,
    threshold_pct: float = 5.0
) -> Dict[str, Any]:
    """
    Get price change recommendation.
    
    Args:
        current_price: Current product price
        optimal_price: Model-recommended price
        threshold_pct: Minimum change to trigger recommendation
        
    Returns:
        Dictionary with recommendation details
    """
    change_pct = (optimal_price - current_price) / current_price * 100
    
    if abs(change_pct) < threshold_pct:
        action = "maintain"
        urgency = "low"
    elif change_pct > 0:
        action = "increase"
        urgency = "high" if change_pct > 15 else "medium"
    else:
        action = "decrease"
        urgency = "high" if change_pct < -15 else "medium"
    
    return {
        "action": action,
        "current_price": current_price,
        "optimal_price": optimal_price,
        "change_pct": round(change_pct, 2),
        "urgency": urgency,
        "recommendation": f"{action.title()} price by {abs(change_pct):.1f}%"
    }


class Timer:
    """Context manager for timing code blocks."""
    
    def __init__(self, label: str = "Operation"):
        self.label = label
        self.start = None
        self.end = None
        self.duration = None
    
    def __enter__(self):
        self.start = datetime.now()
        return self
    
    def __exit__(self, *args):
        self.end = datetime.now()
        self.duration = (self.end - self.start).total_seconds()
        print(f"⏱️ {self.label}: {self.duration:.2f}s")
