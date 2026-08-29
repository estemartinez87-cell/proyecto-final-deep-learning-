"""
Pipeline base de entrenamiento y validación - Checkpoint 1
Proyecto Final - Clasificador base con PyTorch

Dataset: Iris (clásico, multiclase) - sklearn.datasets
"""

import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# 1. Configuración del entorno / reproducibilidad
# ---------------------------------------------------------------------------
SEED = 42


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Detecta automáticamente el mejor dispositivo disponible: cuda > mps > cpu."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# 2. Arquitectura base (MLP simple)
# ---------------------------------------------------------------------------
class MLPClassifier(nn.Module):
    """Clasificador simple: Linear -> ReLU -> Linear (logits de salida)."""

    def __init__(self, input_size: int, hidden_size: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x):
        return self.net(x)  # devuelve logits; CrossEntropyLoss aplica softmax internamente


# ---------------------------------------------------------------------------
# 3. Carga y preparación de datos
# ---------------------------------------------------------------------------
def load_data(device: torch.device, test_size: float = 0.2):
    data = load_iris()
    X, y = data.data, data.target

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=SEED, stratify=y
    )

    # Escalado: fit solo con train, para no filtrar información del set de validación
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_train = torch.tensor(y_train, dtype=torch.long).to(device)
    X_val = torch.tensor(X_val, dtype=torch.float32).to(device)
    y_val = torch.tensor(y_val, dtype=torch.long).to(device)

    return X_train, y_train, X_val, y_val, data.target_names


# ---------------------------------------------------------------------------
# 4. Ciclo de entrenamiento y validación
# ---------------------------------------------------------------------------
def evaluate(model, criterion, X, y):
    """Calcula loss y accuracy en modo evaluación (sin autograd)."""
    model.eval()
    with torch.no_grad():
        logits = model(X)
        loss = criterion(logits, y)
        preds = torch.argmax(logits, dim=1)
        accuracy = (preds == y).float().mean().item()
    return loss.item(), accuracy


def train(model, criterion, optimizer, X_train, y_train, X_val, y_val, epochs=100):
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(epochs):
        # --- Fase de entrenamiento ---
        model.train()
        optimizer.zero_grad()               # 1. Zero grad
        logits = model(X_train)              # 2. Forward
        loss = criterion(logits, y_train)    # 3. Loss
        loss.backward()                      # 4. Backward (autograd)
        optimizer.step()                     # 5. Step

        # --- Fase de validación ---
        val_loss, val_acc = evaluate(model, criterion, X_val, y_val)

        history["train_loss"].append(loss.item())
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if epoch % 10 == 0 or epoch == epochs - 1:
            print(
                f"Epoch {epoch:3d} | "
                f"train_loss: {loss.item():.4f} | "
                f"val_loss: {val_loss:.4f} | "
                f"val_acc: {val_acc:.4f}"
            )

    return history


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------
def main():
    set_seed()
    device = get_device()
    print(f"PyTorch version: {torch.__version__}")
    print(f"Dispositivo detectado: {device}")

    X_train, y_train, X_val, y_val, class_names = load_data(device)

    input_size = X_train.shape[1]
    num_classes = len(class_names)

    model = MLPClassifier(input_size=input_size, hidden_size=16, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    history = train(model, criterion, optimizer, X_train, y_train, X_val, y_val, epochs=100)

    final_loss, final_acc = evaluate(model, criterion, X_val, y_val)
    print(f"\nResultado final -> val_loss: {final_loss:.4f} | val_accuracy: {final_acc:.4f}")

    return model, history


if __name__ == "__main__":
    main()
