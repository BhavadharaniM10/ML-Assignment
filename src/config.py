import os

# Base Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "rideshare_kaggle.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

# Updated Feature Groups based on your sample
NUMERIC_FEATURES = ['distance', 'surge_multiplier', 'hour']
CATEGORICAL_FEATURES = ['cab_type', 'name', 'route']

# Target Variables
TARGET_REG = 'price'
TARGET_CLF = 'is_cancelled'

# Model Artifact Paths
REG_MODEL_PATH = os.path.join(MODEL_DIR, "Gradient_Boost.pkl")
CLF_MODEL_PATH = os.path.join(MODEL_DIR, "logistic_reg.pkl")
KMEANS_PATH = os.path.join(MODEL_DIR, "kmeans_model.pkl")
PCA_PATH = os.path.join(MODEL_DIR, "pca_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_CLUSTERS = 3