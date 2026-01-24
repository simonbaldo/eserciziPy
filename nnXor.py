import torch
import torch.nn as nn
import torch.optim as optim

# 1. Dati dello XOR
X = torch.tensor([[0,0], [0,1], [1,0], [1,1]], dtype=torch.float32)
Y = torch.tensor([[0], [1], [1], [0]], dtype=torch.float32)

# 2. Definizione della struttura della rete
class PiccolaRete(nn.Module):
    def __init__(self):
        super(PiccolaRete, self).__init__()
        # Strato 1: 2 ingressi -> 4 neuroni nascosti
        self.strato_nascosto = nn.Linear(2, 4)
        # Funzione di attivazione (rende la rete "intelligente" e non lineare)
        self.relu = nn.ReLU()
        # Strato 2: 4 neuroni -> 1 uscita
        self.uscita = nn.Linear(4, 1)
        # Sigmoide per avere un risultato tra 0 e 1
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.strato_nascosto(x)
        x = self.relu(x)
        x = self.uscita(x)
        x = self.sigmoid(x)
        return x

modello = PiccolaRete()

# 3. Funzione di errore e Ottimizzatore
criterio = nn.BCELoss() # Binary Cross Entropy, ideale per 0 o 1
ottimizzatore = optim.Adam(modello.parameters(), lr=0.1)

# 4. Allenamento
print("Allenamento della rete neurale...")
for epoca in range(200):
    pred = modello(X)
    perdita = criterio(pred, Y)
    
    ottimizzatore.zero_grad()
    perdita.backward()
    ottimizzatore.step()
    
    if (epoca + 1) % 50 == 0:
        print(f"Epoca {epoca+1}, Errore: {perdita.item():.4f}")

# 5. Test
print("\n--- Test Risultati ---")
with torch.no_grad(): # Spegniamo il calcolo dei gradienti per il test
    test_risultati = modello(X)
    for i in range(len(X)):
        print(f"Input: {X[i].tolist()} -> Predizione: {test_risultati[i].item():.4f} (Target: {Y[i].item()})")

# Specifica il nome del file
PATH = "modello_xor.pth"

# Salva solo i parametri imparati (scelta consigliata)
torch.save(modello.state_dict(), PATH)
print(f"Modello salvato con successo in: {PATH}")        
