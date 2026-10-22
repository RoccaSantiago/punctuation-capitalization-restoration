from tokenizador import *
from embedding import *

import config

def cargar_tokenizer():
    return BertTokenizer.from_pretrained(config.MODEL_NAME)
    
def cargar_embedder():
    model = BertModel.from_pretrained(config.MODEL_NAME)
    model.eval()
    return model

def main():
    tokenizer = cargar_tokenizer()
    embdder = cargar_embedder()
    
if __name__ == "__main__":
    main()