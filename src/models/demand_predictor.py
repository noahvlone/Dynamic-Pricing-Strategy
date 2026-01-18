"""
Demand Predictor using XGBoost

Predicts product demand based on price and other features.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import joblib
from datetime import datetime

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb


class DemandPredictor:
    """
    XGBoost-based demand prediction model.
    
    Features used:
    - Price (current and relative to base)
    - Day of week
    - Month (seasonality)
    - Category (encoded)
    - Weekend flag
    - Competitor prices (if available)
    """
    
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        random_state: int = 42
    ):
        """
        Initialize the demand predictor.
        
        Args:
            n_estimators: Number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: Learning rate
            random_state: Random seed
        """
        self.params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "random_state": random_state
        }
        
        self.model: Optional[xgb.XGBRegressor] = None
        self.scaler = StandardScaler()
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.feature_columns: List[str] = []
        self.feature_importance_: Optional[pd.DataFrame] = None
        self.is_trained = False
    
    def _prepare_features(
        self,
        data: pd.DataFrame,
        catalog: pd.DataFrame = None,
        fit_encoders: bool = False
    ) -> pd.DataFrame:
        """
        Prepare features for training/prediction.
        
        Args:
            data: Sales data DataFrame
            catalog: Product catalog DataFrame
            fit_encoders: Whether to fit label encoders
            
        Returns:
            DataFrame with prepared features
        """
        df = data.copy()
        
        # Ensure date column is datetime
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
            df["day_of_week"] = df["date"].dt.dayofweek
            df["month"] = df["date"].dt.month
            df["day_of_month"] = df["date"].dt.day
            df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
            df["is_month_start"] = (df["day_of_month"] <= 5).astype(int)
            df["is_month_end"] = (df["day_of_month"] >= 25).astype(int)
        
        # Merge with catalog for additional features
        if catalog is not None and "product_id" in df.columns:
            catalog_cols = ["product_id", "base_price", "cost", "elasticity"]
            catalog_cols = [c for c in catalog_cols if c in catalog.columns]
            df = df.merge(
                catalog[catalog_cols],
                on="product_id",
                how="left",
                suffixes=("", "_catalog")
            )
            
            # Price relative to base
            if "base_price" in df.columns:
                df["price_ratio"] = df["price"] / df["base_price"]
                df["price_pct_change"] = (
                    (df["price"] - df["base_price"]) / df["base_price"] * 100
                )
        
        # Encode categorical columns
        categorical_cols = ["category", "product_id"]
        for col in categorical_cols:
            if col in df.columns:
                if fit_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    df[f"{col}_encoded"] = self.label_encoders[col].fit_transform(
                        df[col].astype(str)
                    )
                elif col in self.label_encoders:
                    # Handle unseen labels
                    df[f"{col}_encoded"] = df[col].apply(
                        lambda x: self._safe_transform(col, x)
                    )
                else:
                    df[f"{col}_encoded"] = 0
        
        return df
    
    def _safe_transform(self, col: str, value) -> int:
        """Safely transform a value, returning -1 for unseen labels."""
        try:
            return self.label_encoders[col].transform([str(value)])[0]
        except ValueError:
            return -1
    
    def _get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """Get list of feature columns to use."""
        potential_features = [
            "price", "price_ratio", "price_pct_change",
            "day_of_week", "month", "day_of_month",
            "is_weekend", "is_month_start", "is_month_end",
            "category_encoded", "product_id_encoded",
            "cost", "elasticity"
        ]
        return [col for col in potential_features if col in df.columns]
    
    def train(
        self,
        sales_data: pd.DataFrame,
        catalog: pd.DataFrame = None,
        target_col: str = "demand",
        test_size: float = 0.2,
        verbose: bool = True
    ) -> Dict[str, float]:
        """
        Train the demand prediction model.
        
        Args:
            sales_data: Training data
            catalog: Product catalog
            target_col: Target column name
            test_size: Proportion of data for testing
            verbose: Print training progress
            
        Returns:
            Dictionary with training metrics
        """
        if verbose:
            print("🔧 Preparing features...")
        
        # Prepare data
        df = self._prepare_features(sales_data, catalog, fit_encoders=True)
        
        # Get feature columns
        self.feature_columns = self._get_feature_columns(df)
        
        if verbose:
            print(f"   Using {len(self.feature_columns)} features")
        
        # Prepare X and y
        X = df[self.feature_columns].values
        y = df[target_col].values
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.params["random_state"]
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        if verbose:
            print("🚀 Training XGBoost model...")
        
        # Train model
        self.model = xgb.XGBRegressor(
            **self.params,
            verbosity=0
        )
        self.model.fit(
            X_train_scaled, y_train,
            eval_set=[(X_test_scaled, y_test)],
            verbose=False
        )
        
        # Evaluate
        y_pred_train = self.model.predict(X_train_scaled)
        y_pred_test = self.model.predict(X_test_scaled)
        
        metrics = {
            "train_rmse": np.sqrt(mean_squared_error(y_train, y_pred_train)),
            "test_rmse": np.sqrt(mean_squared_error(y_test, y_pred_test)),
            "train_mae": mean_absolute_error(y_train, y_pred_train),
            "test_mae": mean_absolute_error(y_test, y_pred_test),
            "train_r2": r2_score(y_train, y_pred_train),
            "test_r2": r2_score(y_test, y_pred_test)
        }
        
        # Feature importance
        self.feature_importance_ = pd.DataFrame({
            "feature": self.feature_columns,
            "importance": self.model.feature_importances_
        }).sort_values("importance", ascending=False)
        
        self.is_trained = True
        
        if verbose:
            print("✅ Training complete!")
            print(f"   Train RMSE: {metrics['train_rmse']:.2f}")
            print(f"   Test RMSE: {metrics['test_rmse']:.2f}")
            print(f"   Test R²: {metrics['test_r2']:.4f}")
        
        return metrics
    
    def predict(
        self,
        data: pd.DataFrame,
        catalog: pd.DataFrame = None
    ) -> np.ndarray:
        """
        Predict demand for new data.
        
        Args:
            data: Input data
            catalog: Product catalog
            
        Returns:
            Array of predicted demand values
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        df = self._prepare_features(data, catalog, fit_encoders=False)
        
        # Ensure all feature columns exist
        for col in self.feature_columns:
            if col not in df.columns:
                df[col] = 0
        
        X = df[self.feature_columns].values
        X_scaled = self.scaler.transform(X)
        
        predictions = self.model.predict(X_scaled)
        
        # Ensure non-negative predictions
        return np.maximum(predictions, 0)
    
    def predict_demand_at_price(
        self,
        product_id: str,
        prices: np.ndarray,
        base_data: pd.DataFrame,
        catalog: pd.DataFrame
    ) -> np.ndarray:
        """
        Predict demand at different price points for a product.
        
        Args:
            product_id: Product ID to predict for
            prices: Array of prices to evaluate
            base_data: Base data with product features
            catalog: Product catalog
            
        Returns:
            Array of predicted demands
        """
        # Get base features for this product
        product_data = base_data[
            base_data["product_id"] == product_id
        ].iloc[-1:].copy()
        
        if len(product_data) == 0:
            raise ValueError(f"Product {product_id} not found in data")
        
        predictions = []
        for price in prices:
            row = product_data.copy()
            row["price"] = price
            pred = self.predict(row, catalog)[0]
            predictions.append(pred)
        
        return np.array(predictions)
    
    def cross_validate(
        self,
        sales_data: pd.DataFrame,
        catalog: pd.DataFrame = None,
        cv: int = 5
    ) -> Dict[str, float]:
        """
        Perform cross-validation.
        
        Args:
            sales_data: Training data
            catalog: Product catalog
            cv: Number of folds
            
        Returns:
            Dictionary with CV metrics
        """
        df = self._prepare_features(sales_data, catalog, fit_encoders=True)
        
        self.feature_columns = self._get_feature_columns(df)
        X = df[self.feature_columns].values
        y = df["demand"].values
        
        X_scaled = self.scaler.fit_transform(X)
        
        model = xgb.XGBRegressor(**self.params, verbosity=0)
        
        # Cross-validation scores
        rmse_scores = cross_val_score(
            model, X_scaled, y,
            cv=cv,
            scoring="neg_root_mean_squared_error"
        )
        r2_scores = cross_val_score(
            model, X_scaled, y,
            cv=cv,
            scoring="r2"
        )
        
        return {
            "cv_rmse_mean": -rmse_scores.mean(),
            "cv_rmse_std": rmse_scores.std(),
            "cv_r2_mean": r2_scores.mean(),
            "cv_r2_std": r2_scores.std()
        }
    
    def save(self, filepath: str) -> None:
        """
        Save the model to disk.
        
        Args:
            filepath: Path to save the model
        """
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            "model": self.model,
            "scaler": self.scaler,
            "label_encoders": self.label_encoders,
            "feature_columns": self.feature_columns,
            "feature_importance": self.feature_importance_,
            "params": self.params,
            "is_trained": self.is_trained,
            "saved_at": datetime.now().isoformat()
        }
        
        joblib.dump(model_data, filepath)
        print(f"💾 Model saved to {filepath}")
    
    def load(self, filepath: str) -> None:
        """
        Load the model from disk.
        
        Args:
            filepath: Path to load the model from
        """
        model_data = joblib.load(filepath)
        
        self.model = model_data["model"]
        self.scaler = model_data["scaler"]
        self.label_encoders = model_data["label_encoders"]
        self.feature_columns = model_data["feature_columns"]
        self.feature_importance_ = model_data["feature_importance"]
        self.params = model_data["params"]
        self.is_trained = model_data["is_trained"]
        
        print(f"📂 Model loaded from {filepath}")
        print(f"   Saved at: {model_data.get('saved_at', 'Unknown')}")


if __name__ == "__main__":
    # Example usage
    from src.data import MockDataGenerator
    
    # Generate mock data
    generator = MockDataGenerator()
    data = generator.generate_complete_dataset(days_history=180)
    
    # Train model
    predictor = DemandPredictor()
    metrics = predictor.train(data["sales"], data["catalog"])
    
    print("\n📊 Feature Importance:")
    print(predictor.feature_importance_.head(10))
    
    # Predict for a sample
    sample = data["sales"].head(5)
    predictions = predictor.predict(sample, data["catalog"])
    print(f"\n🔮 Sample Predictions: {predictions}")
