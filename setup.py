from setuptools import setup, find_packages

setup(
    name="adaptser",
    version="0.2.1",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "torchaudio>=2.0.0",
        "transformers>=4.35.0",
        "numpy>=1.24.0",
        "scikit-learn>=1.3.0",
        "soundfile>=0.12.1",
        "librosa>=0.10.0",
        "lmdb>=1.4.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
    ],
)
