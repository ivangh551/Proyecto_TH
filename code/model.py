# --- model.py ---
import torch
import torch.nn as nn
import torch.nn.functional as F
import config # Importamos nuestras variables

class AEC_MLP(nn.Module):
    def __init__(self):
        """
        Define la arquitectura del Perceptrón Multicapa (MLP).
        Capa de Entrada: config.N_FEATURES (16)
        Capa Oculta: 15 neuronas
        Capa de Salida: config.N_CLASSES (5)
        """
        super(AEC_MLP, self).__init__()
        
        # Capa 1: Conecta la entrada (16) con la capa oculta (15)
        self.fc1 = nn.Linear(config.N_FEATURES, 15)
        
        # Capa 2: Conecta la capa oculta (15) con la salida (5)
        self.fc2 = nn.Linear(15, config.N_CLASSES)

    def forward(self, x):
        """
        Define el paso "hacia adelante" de la red.
        """
        # x tiene forma [batch_size, 16]
        
        # 1. Pasa por la capa oculta y aplica activación ReLU
        x = F.relu(self.fc1(x))
        
        # 2. Pasa por la capa de salida
        x = self.fc2(x)
        
        # Salida final tiene forma [batch_size, 5]
        # No aplicamos Softmax aquí porque nn.CrossEntropyLoss() lo hace por nosotros.
        return x

# --- Código de prueba (para ejecutar solo este archivo) ---
if __name__ == "__main__":
    print("--- Probando la arquitectura del modelo ---")
    
    # Creamos una entrada falsa (batch de 4 muestras, 16 features cada una)
    dummy_input = torch.randn(4, config.N_FEATURES)
    print(f"Forma de la entrada: {dummy_input.shape}")
    
    # Creamos el modelo
    model = AEC_MLP()
    print("\nArquitectura del modelo:")
    print(model)
    
    # Hacemos una pasada "forward"
    output = model(dummy_input)
    
    print(f"\nForma de la salida: {output.shape} (Esperado: [4, {config.N_CLASSES}])")