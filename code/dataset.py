# --- dataset.py ---
import torch
from torch.utils.data import Dataset
import config # Importamos nuestras variables

class AcousticDataset(Dataset):
    """
    Dataset de PyTorch que carga los features pre-procesados.
    """
    def __init__(self, features_file):
        """
        El constructor carga los datos desde el archivo .pt
        """
        try:
            self.features, self.labels = torch.load(features_file)
            print(f"Dataset cargado desde {features_file}")
        except FileNotFoundError:
            print(f"Error: No se encontró el archivo {features_file}.")
            print("Por favor, ejecuta primero 'preprocesado.py' para crearlo.")
            # Salir o crear tensores vacíos para evitar que el programa crashee
            self.features = torch.empty(0)
            self.labels = torch.empty(0)
        except Exception as e:
            print(f"Error cargando el dataset: {e}")
            self.features = torch.empty(0)
            self.labels = torch.empty(0)

    def __len__(self):
        """
        Devuelve el número total de muestras en el dataset.
        """
        return len(self.labels)

    def __getitem__(self, idx):
        """
        Devuelve una muestra (features y etiqueta) dado un índice.
        """
        # Obtenemos el vector de features y la etiqueta
        feature_vector = self.features[idx]
        label = self.labels[idx]
        
        return feature_vector, label

# --- Código de prueba (para ejecutar solo este archivo) ---
if __name__ == "__main__":
    # Esta prueba solo funcionará DESPUÉS de ejecutar preprocesado.py
    print("--- Probando AcousticDataset ---")
    dataset = AcousticDataset(config.FEATURES_FILE)
    
    if len(dataset) > 0:
        print(f"Dataset cargado con éxito. Número de muestras: {len(dataset)}")
        
        # Tomar la primera muestra para verla
        features, label = dataset[0]
        
        print("\nEjemplo de la primera muestra:")
        print(f"  Features: {features.shape} (Esperado: [{config.N_FEATURES}])")
        print(f"  Etiqueta: {label.item()} (Un número entre 0 y {config.N_CLASSES - 1})")
    else:
        print("Dataset vacío. Ejecuta 'preprocesado.py' primero.")