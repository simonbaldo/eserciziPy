import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# 1. CLASSE DATASET (Organizzazione dati)
class MioDataset(Dataset):
    def __init__(self):
        # Creiamo dati fittizi: coppie di numeri (X) e la loro somma (Y)
        # Se la somma è > 1, il target è 1, altrimenti è 0
        self.dati = torch.randn(100, 2) # 100 righe, 2 colonne (torch.Tensor)
        self.target = (self.dati.sum(dim=1) > 0).float().view(-1, 1)

    def __len__(self):
        return len(self.dati)

    def __getitem__(self, idx):
        return self.dati[idx], self.target[idx]

# 2. CLASSE NN.MODULE (Struttura della Rete)
class PiccolaRete(nn.Module):
    def __init__(self):
        super(PiccolaRete, self).__init__()
        # Definiamo i livelli (strati)
        self.linear1 = nn.Linear(2, 4)  # 2 input, 4 neuroni nascosti
        self.relu = nn.ReLU()           # Funzione di attivazione
        self.linear2 = nn.Linear(4, 1)  # 4 neuroni, 1 output (la predizione)
        self.sigmoid = nn.Sigmoid()     # Per avere un output tra 0 e 1

    def forward(self, x):
        # Definiamo come i dati scorrono nella rete
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        x = self.sigmoid(x)
        return x

# --- PREPARAZIONE ---

print("Inizio programma")

# Istanza del Dataset e del DATALOADER
dataset = MioDataset()
dataloader = DataLoader(dataset, batch_size=10, shuffle=True)

print("Fine caricamento")

# Istanza del Modello
modello = PiccolaRete()

# Definizione dell'OPTIMIZER e della Funzione di Loss
optimizer = optim.SGD(modello.parameters(), lr=0.1)
criterio_errore = nn.BCELoss() # Binary Cross Entropy per classificazione 0/1

# --- CICLO DI ADDESTRAMENTO ---

print("Inizio Addestramento...")
for epoca in range(50): # Ripetiamo per 50 volte l'intero dataset
    for batch_dati, batch_target in dataloader:
        
        # 1. Reset dei gradienti
        optimizer.zero_grad()
        
        # 2. Forward pass (Predizione)
        output = modello(batch_dati)
        
        # 3. Calcolo dell'errore (Loss)
        loss = criterio_errore(output, batch_target)
        
        # 4. Backward pass (Calcolo dei gradienti con Autograd)
        loss.backward()
        
        # 5. Aggiornamento dei pesi (Step dell'Optimizer)
        optimizer.step()

    if (epoca + 1) % 10 == 0:
        print(f"Epoca [{epoca+1}/50], Errore: {loss.item():.4f}")

print("\nAddestramento completato!")
