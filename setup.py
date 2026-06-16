"""
SupplyMind Setup
One-command installation for the AMD Hackathon project.
"""
from setuptools import setup, find_packages

setup(
    name="supplymind",
    version="1.0.0",
    description="Intelligent Supply Chain AI Agent System — AMD Hackathon",
    author="SupplyMind Team",
    python_requires=">=3.10",
    packages=find_packages(),
    install_requires=[
        "streamlit>=1.30.0",
        "plotly>=5.18.0",
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "scikit-learn>=1.3.0",
        "xgboost>=2.0.0",
        "networkx>=3.2",
        "chromadb>=0.4.22",
        "sentence-transformers>=2.2.2",
        "langchain>=0.1.0",
        "langchain-community>=0.0.20",
        "langchain-core>=0.1.0",
        "httpx>=0.26.0",
        "pydantic>=2.5.0",
        "loguru>=0.7.2",
        "psutil>=5.9.0",
        "joblib>=1.3.0",
        "tqdm>=4.66.0",
    ],
    extras_require={
        "gpu": [
            # Install manually with ROCm index:
            # pip install torch --index-url https://download.pytorch.org/whl/rocm6.0
            "torch>=2.1.0",
        ],
        "llm": [
            "transformers>=4.36.0",
            "accelerate>=0.25.0",
        ],
        "forecast": [
            "prophet>=1.1.4",
            "statsmodels>=0.14.0",
        ],
        "explain": [
            "shap>=0.44.0",
        ],
        "all": [
            "torch>=2.1.0",
            "transformers>=4.36.0",
            "accelerate>=0.25.0",
            "prophet>=1.1.4",
            "statsmodels>=0.14.0",
            "shap>=0.44.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "supplymind=ui.app:main",
            "supplymind-train=train_models:main",
            "supplymind-demo=demo:run_demo",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3.10",
        "License :: OSI Approved :: MIT License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
