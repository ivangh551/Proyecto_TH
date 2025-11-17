# --- evaluacion.py ---
import torch
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

import config
from dataset import AcousticDataset
from model import AEC_MLP

def evaluate_model():
    """
    Carga el modelo entrenado y lo evalúa contra el Test Set.
    Genera la Matriz de Confusión y el Informe de Clasificación.
    """
    
    print("--- Iniciando Evaluación Final ---")
    
    # --- 1. Cargar Dataset Completo ---
    full_dataset = AcousticDataset(config.FEATURES_FILE)
    if len(full_dataset) == 0:
        print("Error: No hay datos. Ejecuta 'preprocesado.py' primero.")
        return

    # --- 2. Dividir en Train/Val/Test (CON SEMILLA FIJA) ---
    # Es crucial usar la misma semilla (seed) para asegurar que el test set
    # es el mismo que no se usó en el entrenamiento.
    
    # Primero separamos el Test set
    test_set_size = int(len(full_dataset) * config.TEST_SPLIT_SIZE)
    train_val_size = len(full_dataset) - test_set_size
    
    # Usamos un generador con semilla fija para la división
    generator = torch.Generator().manual_seed(config.RANDOM_SEED)
    
    # Dividimos
    train_val_dataset, test_dataset = random_split(
        full_dataset, 
        [train_val_size, test_set_size],
        generator=generator
    )

    # Creamos el DataLoader de Test
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False # No es necesario barajar en test
    )
    
    print(f"Usando {len(test_dataset)} muestras de Test.")

    # --- 3. Cargar el Modelo Entrenado ---
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = AEC_MLP().to(device)
    
    try:
        model.load_state_dict(torch.load(config.MODEL_SAVE_PATH))
    except FileNotFoundError:
        print(f"Error: No se encontró el modelo '{config.MODEL_SAVE_PATH}'.")
        print("Asegúrate de haber ejecutado 'entenamiento.py' primero.")
        return
        
    model.eval() # Poner el modelo en modo evaluación (desactiva dropout, etc.)

    # --- 4. Obtener Predicciones ---
    all_targets = []
    all_predictions = []

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            
            # Obtenemos la clase predicha (la de mayor probabilidad)
            pred = output.argmax(dim=1)
            
            # Guardamos las predicciones y las etiquetas reales
            all_predictions.extend(pred.cpu().numpy())
            all_targets.extend(target.cpu().numpy())

    # --- 5. Generar Métricas (Respuesta a Carmen) ---
    
    # Nombres de las clases para los informes
    class_names = list(config.CLASSES_MAP.values())

    # a) Informe de Clasificación (Precisión, Recall, F1)
    print("\n--- Informe de Clasificación (Fiabilidad por Clase) ---")
    report = classification_report(all_targets, all_predictions, target_names=class_names)
    print(report)

    # b) Matriz de Confusión
    print("\n--- Matriz de Confusión ---")
    cm = confusion_matrix(all_targets, all_predictions)
    print(cm)
    
    # c) Graficar la Matriz de Confusión
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicción del Modelo')
    plt.ylabel('Etiqueta Real')
    plt.title('Matriz de Confusión - Test Set')
    plt.savefig('matriz_confusion.png')
    print("\nMatriz de confusión guardada en 'matriz_confusion.png'")
    plt.show()


# --- Esto hace que el script se pueda ejecutar directamente ---
if __name__ == "__main__":
    evaluate_model()