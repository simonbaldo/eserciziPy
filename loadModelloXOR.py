import torch
import torch.nn as nn

# 1. Devi COPIARE la definizione della classe anche qui
# (Oppure importarla se fosse in un altro file .py)
class PiccolaRete(nn.Module):
    def __init__(self):
        super(PiccolaRete, self).__init__()
        self.strato_nascosto = nn.Linear(2, 4)
        self.relu = nn.ReLU()
        self.uscita = nn.Linear(4, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.strato_nascosto(x)
        x = self.relu(x)
        x = self.uscita(x)
        x = self.sigmoid(x)
        return x

# 2. Ora puoi creare l'oggetto e caricare i pesi
PATH = "modello_xor.pth"
modello_caricato = PiccolaRete()

try:
    modello_caricato.load_state_dict(torch.load(PATH))
    modello_caricato.eval()  # Imposta la modalità valutazione
    print("Modello caricato correttamente!")
    
    # 3. Facciamo una prova
    test_input = torch.tensor([[1.0, 0.0]])
    with torch.no_grad():
        pred = modello_caricato(test_input)
        print(f"Test Input [1,0] -> Risultato: {pred.item():.4f}")

except FileNotFoundError:
    print(f"Errore: Il file {PATH} non esiste. Devi prima eseguire lo script di addestramento!")
