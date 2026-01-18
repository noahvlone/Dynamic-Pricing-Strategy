# Dynamic Pricing Optimization Strategy

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.29+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

**AI-powered dynamic pricing solution using Reinforcement Learning to optimize product pricing in real-time**

</div>

## 🎯 Overview

This project implements a comprehensive dynamic pricing system that leverages:
- **Price Elasticity Analysis** to understand demand sensitivity
- **XGBoost** for demand prediction
- **Reinforcement Learning (PPO)** for optimal pricing decisions
- **Market Simulation** for strategy validation
- **Interactive Dashboard** for real-time optimization

## 📊 Features

- 🔍 **Real-time Data Collection** via Google Shopping API (SerpApi)
- 📈 **Price Elasticity Calculator** with statistical significance testing
- 🤖 **RL-based Pricing Agent** using Stable-Baselines3
- 🎮 **Market Simulator** for risk-free strategy testing
- 📱 **Modern Streamlit Dashboard** with Plotly visualizations

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
cd Dynamic-Pricing-Strategy

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### Configuration

1. Copy `.env.example` to `.env`
2. Add your SerpApi key to `.env`

### Run the Dashboard

```bash
streamlit run dashboard/streamlit_app.py
```

## 📁 Project Structure

```
Dynamic-Pricing-Strategy/
├── config/           # Configuration files
├── src/              # Source code
│   ├── data/         # Data acquisition modules
│   ├── analysis/     # Elasticity & EDA
│   ├── models/       # ML & RL models
│   ├── simulation/   # Market simulator
│   └── utils/        # Utility functions
├── dashboard/        # Streamlit application
├── notebooks/        # Jupyter notebooks
├── data/             # Data storage
└── models/           # Saved models
```

## 🎯 Product Categories

Currently optimized for:
- 📱 Electronics
- 👗 Fashion
- 🧴 Skincare
- 🪑 Furniture

## 📚 Documentation

See the `notebooks/` directory for detailed analysis and model training examples.

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.
