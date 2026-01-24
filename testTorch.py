import torch

# 1. Verifica se Torch vede la GPU (CUDA)
print(f"--- Verifica Hardware ---")
cuda_disponibile = torch.cuda.is_available()
device = "cuda" if cuda_disponibile else "cpu"
print(f"Versione di Torch: {torch.__version__}")
print(f"Supporto GPU (CUDA): {cuda_disponibile}")
print(f"Dispositivo in uso: {device}\n")

# 2. Creazione di Tensori (matrici)
# Creiamo due matrici 3x3 con numeri casuali
print(f"--- Operazioni sui Tensori ---")
x = torch.rand(3, 3).to(device)
y = torch.rand(3, 3).to(device)

print("Tensore X:")
print(x)

# 3. Eseguiamo una moltiplicazione tra matrici
# In Torch, l'operatore @ indica la moltiplicazione matriciale
risultato = torch.matmul(x, y)

print("\nRisultato della moltiplicazione (X * Y):")
print(risultato)

# 4. Una funzione di Autograd (il cuore di Torch)
# Creiamo un tensore e diciamo a Torch di tracciare i calcoli per il gradiente
z = torch.ones(2, 2, requires_grad=True)
prodotto = (z * 2).sum()
prodotto.backward() # Calcola il gradiente
print("\n--- Verifica Autograd (Gradienti) ---")
print(f"Gradiente di z: \n{z.grad}")
