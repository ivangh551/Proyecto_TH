# --- preprocesado.py ---
import os
import librosa
import numpy as np
import torch
import config          # Importamos nuestras variables

# Intentar importar tqdm para barras de progreso; si no está disponible,
# crear un 'fallback' que simplemente devuelva el iterable (sin barra).
try:
    from tqdm import tqdm
except Exception:
    def tqdm(iterable, *args, **kwargs):
        return iterable

def extract_features(file_path):
    """
    Extrae un vector de 16 características de un archivo de audio.
    """
    try:
        # 1. Cargar audio
        y, sr = librosa.load(file_path, sr=config.SAMPLING_RATE, mono=True)
        
        # 2. Extraer características (agregadas por media)
        
        # RMS (Energía)
        rms = librosa.feature.rms(y=y, frame_length=config.FRAME_SIZE, hop_length=config.HOP_LENGTH)
        mean_rms = np.mean(rms)
        
        # ZCR (Tasa de Cruce por Cero)
        zcr = librosa.feature.zero_crossing_rate(y, frame_length=config.FRAME_SIZE, hop_length=config.HOP_LENGTH)
        mean_zcr = np.mean(zcr)
        
        # Centroide Espectral
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=config.FRAME_SIZE, hop_length=config.HOP_LENGTH)
        mean_centroid = np.mean(centroid)
        
        # MFCCs
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=config.N_MFCC, n_fft=config.FRAME_SIZE, hop_length=config.HOP_LENGTH)
        mean_mfccs = np.mean(mfccs, axis=1) # Media de cada coeficiente a lo largo del tiempo
        
        # 3. Concatenar todo en un vector
        # Usamos .flatten() por si acaso y float32 para PyTorch
        feature_vector = np.concatenate((
            np.array([mean_rms]),
            np.array([mean_zcr]),
            np.array([mean_centroid]),
            mean_mfccs
        )).astype(np.float32)
        
        return feature_vector

    except Exception as e:
        print(f"Error procesando {file_path}: {e}")
        return None

def process_dataset():
    """
    Recorre la carpeta 'data/', extrae features de cada .wav
    y los guarda junto con sus etiquetas en un archivo .pt
    """
    all_features = []
    all_labels = []
    
    print("Iniciando preprocesado de la base de datos...")
    
    # Invertir el mapa de clases para buscar la etiqueta (int) por el nombre (str)
    class_names = list(config.CLASSES_MAP.values())
    
    for class_name in class_names:
        class_label = [k for k, v in config.CLASSES_MAP.items() if v == class_name][0]
        class_dir = os.path.join(config.DATA_DIR, class_name)
        
        if not os.path.isdir(class_dir):
            print(f"Advertencia: No se encontró la carpeta {class_dir}")
            continue
            
        print(f"Procesando clase: {class_name} (Etiqueta: {class_label})")
        
        for file_name in tqdm(os.listdir(class_dir)):
            if file_name.endswith('.wav'):
                file_path = os.path.join(class_dir, file_name)
                features = extract_features(file_path)
                
                if features is not None and features.shape[0] == config.N_FEATURES:
                    all_features.append(features)
                    all_labels.append(class_label)
                else:
                    print(f"Saltando archivo {file_name}, no se pudieron extraer features correctos.")

    # Asegurarse de que la carpeta 'features/' exista
    os.makedirs(os.path.dirname(config.FEATURES_FILE), exist_ok=True)
    
    # Convertir listas a Tensors de PyTorch
    features_tensor = torch.tensor(all_features)
    labels_tensor = torch.tensor(all_labels, dtype=torch.long) # CrossEntropyLoss espera 'long'
    
    # Guardar los tensores en un archivo
    torch.save((features_tensor, labels_tensor), config.FEATURES_FILE)
    
    print("\nPreprocesado completado.")
    print(f"Total de muestras extraídas: {len(all_features)}")
    print(f"Forma del tensor de features: {features_tensor.shape}")
    print(f"Forma del tensor de etiquetas: {labels_tensor.shape}")
    print(f"Datos guardados en: {config.FEATURES_FILE}")


# --- Esto hace que el script se pueda ejecutar directamente ---
if __name__ == "__main__":
    process_dataset()