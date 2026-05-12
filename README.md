# Packet Loss Event Classification with TL

This repository contains the code and figures focusing on the classification and analysis of network data (mobile and fiber data paths) using various Machine Learning and Deep Learning approaches.

## Project Structure

- **`codes/`**: Contains the Jupyter notebooks for data processing, model training, and evaluation.
  - `Main_Windowing_PCA.ipynb`: Tests several data preparation approaches (like changing window sizes) and applies Principal Component Analysis (PCA). It contains the training and evaluation of 6 different models on mobile and fiber data paths.
  - `ANN_Forest.ipynb`: Implements and trains Artificial Neural Network (ANN) and Random Forest Classifier models as alternatives to the LSTM models.
  - `Transfer_Learning.ipynb`: Reuses the best previously trained model to classify "reversed path data" leveraging Transfer Learning techniques.
- **`figures/`**: Contains all the generated plots and evaluation figures from the model experiments.
- **`Report.pdf`**: The comprehensive presentation file summarizing the methodology, experiments, and results.
- **`README.txt`**: A brief original directory guide.

## Methodology

The approach consists of the following key stages:
1. **Data Preprocessing & Windowing**: Handled temporal sequence data through windowing techniques and dimensionality reduction via PCA.
2. **Model Training**: 
   - Trained up to 6 different model variations to find the best configuration.
   - Evaluated LSTM layers against Dense (ANN) networks.
   - Set up baseline machine learning models like Random Forest.
3. **Transfer Learning**: Adapted the best-performing trained model to a new task (reversed path data) without starting from scratch.

## Setup & Installation

To run these notebooks, you will need a Python environment with the standard data science and deep learning libraries installed:
- Python 3.8+
- PyTorch or TensorFlow/Keras (depending on the environment used for LSTMs and ANNs)
- Scikit-Learn (for Random Forest and PCA)
- Pandas, NumPy, Matplotlib, and Seaborn.

*Note: The dataset zip file has been excluded from the repository.*