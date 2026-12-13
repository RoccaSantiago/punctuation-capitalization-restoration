import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

CAPA_TIPO = {
            "LSTM" : nn.LSTM,
            "GRU"  : nn.GRU,
            "RNN"  : nn.RNN,
}

# Tres cabezas, una por tarea: ¿ (una sigmoide), , . ? (4 clases con "nada") y capitalizacion (4 clases)
N_INI = 1
N_FIN = 4
N_CAP = 4

class RNN(nn.Module):

    def __init__(self, pesos_bert, capas, dropout = 0, desfasaje = 0, bidireccional = False):
        super().__init__()

        self.emb = nn.Embedding.from_pretrained(pesos_bert, freeze = True)
        self.desfasaje = desfasaje
        self.capas = nn.ModuleList()

        entrada = pesos_bert.shape[1]

        for tipo, size in capas:
            capa = CAPA_TIPO[tipo](entrada, size, batch_first = True, bidirectional = bidireccional)
            self.capas.append(capa)

            if bidireccional:
                entrada = 2 * size
            else:
                entrada = size

        self.dropout = nn.Dropout(dropout)

        # las tres tareas comparten las capas recurrentes y se separan aca
        self.salida_ini = nn.Linear(entrada, N_INI)
        self.salida_fin = nn.Linear(entrada, N_FIN)
        self.salida_cap = nn.Linear(entrada, N_CAP)

    def forward(self, token_ids, largos):

        x = self.emb(token_ids)
        T = x.shape[1]
        B = x.shape[0]

        # posicion < largo, para todo el batch de una (con un loop eran B operaciones chiquitas en la GPU)
        posiciones = torch.arange(T, device=x.device).unsqueeze(0)
        mascara = posiciones < largos.to(x.device).unsqueeze(1)

        x = x * mascara.unsqueeze(-1)

        # desfasaje: se agregan d posiciones vacias al final y se descartan las d primeras salidas,
        # asi la salida del token t sale en t + d y la red ya vio d tokens de lo que viene
        d = self.desfasaje

        if d > 0:
            ceros = torch.zeros(B, d, 768, device = x.device, dtype = x.dtype) #768 es el tamaño de los embeddings
            x = torch.cat([x, ceros], dim=1) #Hermoso metodo que me comento Claudio para concatenar

        for capa in self.capas:
            p = pack_padded_sequence(x, (largos + d).cpu(), batch_first = True, enforce_sorted = False) # Claudio me dijo que se usa esto para comprimir pos padding
            h, _ = capa(p)
            x, _ = pad_packed_sequence(h, batch_first = True, total_length = T + d)
            x = self.dropout(x)

        x = x[:, d:, :]

        z_ini = self.salida_ini(x).squeeze(-1)
        z_fin = self.salida_fin(x)
        z_cap = self.salida_cap(x)

        return z_ini,z_fin,z_cap
