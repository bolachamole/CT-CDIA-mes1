from nltk.util import ngrams
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Any
import torch

def tokeniza(texto):
    texto_sem_pontuacao = ' '.join([p for p in texto if p not in ['.',',','!','?','"']])
    return texto_sem_pontuacao.lower().split()

def jaccard(respostas):
    texto1 = respostas[0]
    a = set(tokeniza(texto1))
    c = a
    for i in range(1, len(respostas)):
        b = set(tokeniza(respostas[i]))
        a = a.intersection(b)
        c = c.union(b)
    if(len(c) != 0):
        return len(a) / len(c)
    return 0

def carrega_modelo(modelo="pierreguillou/gpt2-small-portuguese"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model : Any = AutoModelForCausalLM.from_pretrained(modelo)
    model = model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(modelo)
    tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer

def perplexity(respostas, model, tokenizer):
    texto = ' '.join(respostas)
    encodings = tokenizer(texto, return_tensors="pt").to(model.device)
    input_ids = encodings.input_ids
    seq_len = input_ids.size(1)
    max_len = model.config.n_positions
    stride = max_len // 2
    lls = []
    end_loc = 0
    for i in range(0, seq_len, stride):
        begin_loc = max(i + stride - max_len, 0)
        end_loc = min(i + stride, seq_len)
        trg_len = end_loc - i
        janela = input_ids[:, begin_loc:end_loc]
        target_ids = janela.clone()
        target_ids[:, :-trg_len] = -100
        with torch.no_grad():
            outputs = model(janela, labels=target_ids)
        lls.append(outputs.loss * trg_len)
    return (torch.stack(lls).sum() / end_loc).exp().item()

def self_bleu(respostas):
    score = []
    for i in range(len(respostas)):
        hipotese = tokeniza(respostas[i])
        referencias = []
        for j in range(len(respostas)):
            if (i != j): referencias.append(tokeniza(respostas[j]))
        chencherry = SmoothingFunction()
        if (referencias != []):
            score.append(sentence_bleu(referencias, hipotese, smoothing_function=chencherry.method1))
    if (len(score) != 0):
        return sum(score) / len(score)
    return 0

def distinct_n(respostas, n):
    texto = ' '.join(respostas)
    todos_ngramas = list(ngrams(tokeniza(texto), n))
    if (len(todos_ngramas) != 0): 
        ngramas_unicos = set(todos_ngramas)
        return len(ngramas_unicos) / len(todos_ngramas)
    return 0
