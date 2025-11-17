# --- config.py ---
# Este archivo contiene todas las variables de configuración del proyecto

# 1. Parámetros de Audio
SAMPLING_RATE = 8000     # Tasa de muestreo (Hz)
FRAME_SIZE = 1024        # Tamaño de la trama FFT (ej. 1024)
HOP_LENGTH = 512         # Solapamiento (ej. 512)
N_MFCC = 13              # Número de coeficientes MFCC a extraer

# 2. Parámetros del Modelo
N_FEATURES = 1 + 1 + 1 + N_MFCC  # Total: 16 (RMS, ZCR, Centroide, 13 MFCCs)
N_CLASSES = 5                    # Número de entornos a clasificar

# 3. Parámetros de Entrenamiento
BATCH_SIZE = 32
NUM_EPOCHS = 20
LEARNING_RATE = 0.01
TEST_SPLIT_SIZE = 0.15           # 15% para Test
VALIDATION_SPLIT_SIZE = 0.15     # 15% para Validación (del 85% restante)
RANDOM_SEED = 42                 # Semilla fija para que las divisiones sean siempre iguales

# 4. Rutas de Archivos
DATA_DIR = "./data"                     # Carpeta raíz con las subcarpetas de clases
FEATURES_FILE = "./features/processed_data.pt"  # Archivo donde se guardarán los features
MODEL_SAVE_PATH = "aec_best_model.pth"        # Nombre del modelo final guardado

# 5. Clases (en orden)
CLASSES_MAP = {
    1: "clase_1_silencio",
    2: "clase_2_trafico",
    3: "clase_3_evento",
    4: "clase_4_bar"
}