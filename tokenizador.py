from transformers import BertTokenizer
import argparse

def _argumentos_funcion():
    parser = argparse.ArgumentParser()
    parser.add_argument("--texto", type = str)
    args = parser.parse_args()
    return args
    
def tokenizar(tokenizer, texto):
    tokens = tokenizer.tokenize(texto)
    return tokens

def token_to_text(tokenizr, token):
    return tokenizer.decode(tokenizer.convert_tokens_to_ids(token))
    
def main():
    args = _argumentos_funcion()
    tokenizer = BertTokenizer.from_pretrained("bert-base-multilingual-cased")
    print(tokenizar(tokenizer,args.texto))
    return 0

if __name__ == "__main__":
    main()