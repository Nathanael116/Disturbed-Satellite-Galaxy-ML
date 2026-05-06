# Exploring New Mass Metrics for Dynamically Disturbed Satellite Galaxies Using Machine Learning
Undergraduate Graduation Thesis Project  
School of Physics, Zhejiang University  

## Author
Ziming Liu  
Undergraduate Student (Class of 2022)  
School of Physics, Zhejiang University  

## Project Overview
This project serves as an undergraduate graduation thesis for the School of Physics at Zhejiang University, focusing on developing and validating novel mass metrics for dynamically disturbed satellite galaxies via machine learning methodologies. The core goal is to leverage computational pipelines and neural network models to identify robust mass indicators that characterize the dynamical perturbation of satellite galaxies, shedding light on their physical properties and evolutionary dynamics.  

## Project Structure
The project follows a modular design to separate data processing, model training, and core logic, ensuring reproducibility and readability:
```
├── scripts/
│   ├── processing.py       # Parallel processing of galaxy snapshot data
│   ├── train.py            # End-to-end model training pipeline (PyTorch)
├── src/
│   ├── config/             # Logging and global configuration utilities
│   ├── core/               # Core data packaging and snapshot handling
│   ├── model/              # Dataset definitions and neural network architecture
│   ├── training/           # Preprocessing, training loops, and seed management
├── outputs/                # Output directory (scaler, model checkpoints, logs)
├── .env                    # Environment variables (data paths, galaxy IDs)
└── README.md               # Project documentation
```

## Environment Setup
### Prerequisites
- Python 3.8+
- CUDA-enabled GPU (optional, for accelerated model training)
- Conda/Pip for package management

### Install Dependencies
Create a virtual environment and install required packages:
```bash
# Install PDM via pip
pip install pdm

# Install core dependencies
pdm init
pdm install
```
All required dependencies are declared in `pyproject.toml`. PDM will automatically create a virtual environment and install all dependencies, generating a `pdm.lock` file for reproducible environments.


## Data Preparation
1. Create a `.env` file in the project root to configure critical paths/parameters:
   ```env
   DATA_DIR=/path/to/galaxy_dataset  # Path to your galaxy snapshot data directory
   GALAXY_IDS=[1,2,3,...]            # List of target galaxy IDs (integer array)
   ```
2. Ensure galaxy snapshot data is organized in the `DATA_DIR` path, with files named in the format `snapshot_XXX` (consistent with `processing.py`).

## Running the Code
### Step 1: Process Snapshot Data
The `processing.py` script handles parallel processing of galaxy snapshot data (optimized for multi-core CPUs):
```bash
python scripts/processing.py
```
Key features:
- Multiprocessing (max 8 workers or CPU core count, whichever is smaller)
- Centralized logging (console + rotating file) for tracking snapshot processing
- Error handling for failed snapshot data extraction

### Step 2: Train the Machine Learning Model
The `train.py` script executes the full training pipeline for the `GalaxyDisturbedMassNet` model:
```bash
python scripts/train.py
```
Key steps executed:
- Reproducibility setup (fixed random seed = 48)
- 80/20 train/validation split of galaxy IDs
- Data preprocessing and scaling (scaler saved to `outputs/scaler.pkl`)
- Auto-detection of GPU/CPU for model training
- Training of the neural network with PyTorch DataLoader

## Core Dependencies
| Package           | Purpose                                |
| ----------------- | -------------------------------------- |
| `torch`           | Neural network implementation/training |
| `tqdm`            | Progress tracking for batch processing |
| `multiprocessing` | Parallel snapshot data processing      |
| `joblib`          | Serialization of data scaler           |
| `python-dotenv`   | Environment variable management        |
| `scikit-learn`    | Data preprocessing and scaling         |

## Notes
- This project is the undergraduate graduation thesis of Ziming Liu (Class of 2022), School of Physics, Zhejiang University.
- All experimental outputs (scaler, loss curves, logs) are saved to the `outputs/` directory.
- The random seed is fixed to 48 in `train.py` for reproducibility; modify the `SEED` variable to adjust.
- Logs for snapshot processing (success/failure) are managed via the global logging configuration in `processing.py`.

## Acknowledgements
This project is completed as part of the undergraduate graduation requirements for the School of Physics, Zhejiang University. Special thanks to the faculty and researchers of the School of Physics for their guidance and support.