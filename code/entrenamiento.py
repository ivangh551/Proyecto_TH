import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt

# --- Importar tus propios archivos ---
# Asegúrate de que estos nombres coincidan con tus archivos .py
from model import AEC_MLP
from dataset import AcousticDataset
import config

# --- 2. Configuración del dispositivo y parámetros ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Usando dispositivo: {device}")

# Parámetros de entrenamiento (puedes moverlos a config.py si quieres)
NUM_EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.01

# --- 3. Carga y división de datos ---
# Primero, asegúrate de haber ejecutado 'preprocess.py' una vez
# para crear el archivo 'features/processed_data.pt'

# Instanciamos el dataset completo
full_dataset = AcousticDataset(config.FEATURES_FILE)

# Dividimos en entrenamiento y validación (ej. 80% / 20%)
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

# Creamos los DataLoaders
train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)
val_loader = DataLoader(
    dataset=val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print(f"Datos cargados: {len(train_dataset)} muestras de entrenamiento, {len(val_dataset)} de validación.")

# --- 4. Inicializar Modelo, Pérdida y Optimizador ---
model = AEC_MLP().to(device)
criterion = nn.CrossEntropyLoss()  # Perfecto para clasificación multiclase
optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE)

# Listas para almacenar métricas
train_losses = []
train_accuracies = []
val_losses = []
val_accuracies = []

# --- 5. Bucle de Entrenamiento (copiado de tu ejemplo) ---

def train(epoch):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch_idx, (data, target) in enumerate(train_loader):
        # data tiene forma [32, 16] (batch_size, num_features)
        # target tiene forma [32]
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        output = model(data) # Salida de la red [32, 5]
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * len(data)
        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()
        total += len(data)
    
    avg_loss = total_loss / total
    avg_accuracy = 100. * correct / total
    train_losses.append(avg_loss)
    train_accuracies.append(avg_accuracy)
    
    print(f'Train Epoch: {epoch} \tLoss: {avg_loss:.4f}, Accuracy: {avg_accuracy:.2f}%')

# --- 6. Bucle de Validación (adaptado de tu 'test()') ---
def validate():
    model.eval()
    val_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            val_loss += criterion(output, target).item() * len(data)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    val_loss /= len(val_loader.dataset)
    accuracy = 100. * correct / len(val_loader.dataset)
    
    val_losses.append(val_loss)
    val_accuracies.append(accuracy)
    
    print(f'\nValidation set: Average loss: {val_loss:.4f}, '
          f'Accuracy: {correct}/{len(val_loader.dataset)} ({accuracy:.2f}%)\n')
    return accuracy

# --- 7. Ejecución del Entrenamiento ---
print("Iniciando entrenamiento...")
best_accuracy = 0
for epoch in range(1, NUM_EPOCHS + 1):
    train(epoch)
    accuracy = validate()
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        torch.save(model.state_dict(), 'aec_best_model.pth')
        print(f"Nuevo mejor modelo guardado en 'aec_best_model.pth' con {accuracy:.2f}% de precisión")

print(f"\nEntrenamiento completado. Mejor precisión de validación: {best_accuracy:.2f}%")

# --- 8. Graficar Curvas (copiado de tu ejemplo) ---
epochs = range(1, len(train_losses) + 1)
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(epochs, train_losses, 'b-', label='Train Loss')
plt.plot(epochs, val_losses, 'r-', label='Validation Loss')
plt.title('Training and Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(epochs, train_accuracies, 'b-', label='Train Accuracy')
plt.plot(epochs, val_accuracies, 'r-', label='Validation Accuracy')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('training_curves.png')
print("Curvas de entrenamiento guardadas en 'training_curves.png'")
# plt.show() # Descomenta si quieres que la gráfica aparezca al final