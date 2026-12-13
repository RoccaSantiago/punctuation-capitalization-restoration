import torch.nn as nn

# La loss es la suma de las tres tareas, cada una en los tokens donde se evalua:
#   ¿      -> BCE en el primer token de cada palabra
#   , . ?  -> CE en el ultimo token de cada palabra
#   cap    -> CE en todos los tokens

bce = nn.BCEWithLogitsLoss(reduction = "none") #Usamos mascara
ce = nn.CrossEntropyLoss(reduction = "none")

def promedio(l,m):
    m = m.float()
    return (l*m).sum() / m.sum()

def loss_tri(salida, batch):
    z_ini, z_fin, z_cap = salida

    l_ini = bce(z_ini, batch["y_ini"].float())
    l_fin = ce(z_fin.transpose(1,2), batch["y_fin"])
    l_cap = ce(z_cap.transpose(1,2), batch["y_cap"])

    return (promedio(l_ini, batch["mascara"] & batch["es_primero"])
         +  promedio(l_fin, batch["mascara"] & batch["es_ultimo"])
         +  promedio(l_cap, batch["mascara"]))

def calcular_loss(modelo, batch):
    salida = modelo(batch["token_ids"], batch["largos"])
    return loss_tri(salida, batch)
