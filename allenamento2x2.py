import torch
import torch.nn as nn
import torch.optim as optim

# 1. Dati di addestramento (Input e Risultati attesi)
# Vogliamo che impari che y = x * 2
X = torch.tensor([[1.0], [2.0], [3.0], [4.0]], dtype=torch.float32)
Y = torch.tensor([[2.0], [4.0], [6.0], [8.0]], dtype=torch.float32)

# 2. Definiamo il Modello (1 neurone lineare)
# in_features=1 (un numero in ingresso), out_features=1 (un numero in uscita)
modello = nn.Linear(in_features=1, out_features=1)

# 3. Funzione di Errore e Ottimizzatore
# MSELoss calcola quanto il neurone sta sbagliando
criterio = nn.MSELoss()
# SGD è l'algoritmo che "corregge" il neurone basandosi sull'errore
ottimizzatore = optim.SGD(modello.parameters(), lr=0.01)

print("Inizio allenamento...")

# 4. Loop di addestramento
for epoca in range(500):
    # Predizione
    pred = modello(X)
    
    # Calcolo dell'errore
    perdita = criterio(pred, Y)
    
    # Correzione (Backpropagation)
    ottimizzatore.zero_grad() # Reset dei gradienti
    perdita.backward()        # Calcola come correggere
    ottimizzatore.step()      # Applica la correzione
    
    if (epoca + 1) % 100 == 0:
        print(f'Epoca [{epoca+1}/500], Errore: {perdita.item():.4f}')

# 5. Test finale
numero_test = torch.tensor([[10.0]])
risultato = modello(numero_test)
print(f"\n--- Test Finale ---")
print(f"Input: 10, Risultato predetto: {risultato.item():.2f} (Dovrebbe essere 20)")
