import librosa
import numpy as np
import pandas as pd
import os
import glob # Para buscar archivos
from tqdm import tqdm # Para una barra de progreso

# --- 1. Constantes y Rutas ---

# Rutas del proyecto
BASE_DIR = os.getcwd() # Directorio actual
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
MODEL_DIR = os.path.join(BASE_DIR, "model")

# Fichero donde guardaremos las características
FEATURES_FILE = os.path.join(PROCESSED_DATA_DIR, "features.csv")

# Parámetros del modelo y datos
SR_OBJETIVO = 22050      # Tasa de muestreo (Hz) a la que re-muestrearemos todo
[cite_start]DURACION_FRAGMENTO = 3   # Duración de cada muestra en segundos [cite: 46]

# Parámetros de extracción de características
[cite_start]VENTANA_MS = 40         # Duración de la ventana corta en milisegundos [cite: 59]
[cite_start]SOLAPAMIENTO = 0.5      # Solapamiento del 50% [cite: 59]
[cite_start]N_MFCCS = 13            # Número de coeficientes MFCC [cite: 14, 65]


# --- 2. Definición de Funciones ---

def extraer_caracteristicas(fragmento_audio, sr):
    """
    Extrae las 16 características de un fragmento de audio.
    
    Proceso:
    1. Divide el fragmento en ventanas cortas (ej: 40ms).
    2. [cite_start]Calcula las 4 características para cada ventana [cite: 60-65].
    3. [cite_start]Agrega las características calculando su media [cite: 67-68].
    
    Retorna:
    [cite_start]Un vector numpy de 16 características[cite: 14].
    """
    
    # 1. Parámetros para el análisis (ventanado)
    n_fft = int(sr * (VENTANA_MS / 1000))       # Tamaño de la ventana (ej: 40ms)
    hop_length = int(n_fft * (1 - SOLAPAMIENTO)) # Desplazamiento (ej: 20ms)
    
    # 2. Cálculo de características por ventana
    
    # Energía (RMS)
    rms = librosa.feature.rms(y=fragmento_audio, frame_length=n_fft, hop_length=hop_length)
    
    # Tasa de Cruce por Cero (ZCR)
    zcr = librosa.feature.zero_crossing_rate(y=fragmento_audio, frame_length=n_fft, hop_length=hop_length)
    
    # Centroide Espectral
    centroide = librosa.feature.spectral_centroid(y=fragmento_audio, sr=sr, n_fft=n_fft, hop_length=hop_length)
    
    # Coeficientes Cepstrales en Frecuencia Mel (MFCCs)
    mfccs = librosa.feature.mfcc(y=fragmento_audio, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mfcc=N_MFCCS)
    
    # 3. Agregación Estadística (Media)
    # Calculamos la media de todas las ventanas para obtener un solo valor por característica
    
    # Creamos una lista dinámica y la convertimos a array
    # [media(RMS), media(ZCR), media(Centroide), media(MFCC1...13)]
    caracteristicas_lista = [
        np.mean(rms),
        np.mean(zcr),
        np.mean(centroide)
    ]
    
    # Añadimos la media de cada uno de los 13 MFCCs
    caracteristicas_lista.extend(np.mean(mfccs, axis=1))
    
    # El vector final tiene 1 + 1 + 1 + 13 = 16 características
    return np.array(caracteristicas_lista)

# --- 3. Lógica Principal (aún por rellenar) ---

if __name__ == "__main__":
    print("Script iniciado.")
    # Aquí irá el resto del código:
    # 1. Procesar audios
    # 2. Entrenar modelo
    # 3. Evaluar
    print("Script finalizado (aún no hace nada).")