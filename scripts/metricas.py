from nltk.util import ngrams
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import re
import torch

def tokeniza(texto):
    return re.sub(r'[.,!?"]', ' ', texto).lower().split()

def jaccard(respostas):
    medias = []
    for resps in respostas:
        sets = [set(tokeniza(r)) for r in resps]
        if len(sets) < 2:
            continue
        scores = []
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                uniao = sets[i] | sets[j]
                scores.append(len(sets[i] & sets[j]) / len(uniao) if uniao else 0)
        medias.append(sum(scores) / len(scores))
    if not medias:
        return 0.0
    return sum(medias) / len(medias)

def perplexity(respostas, model, tokenizer):
    model.eval()
    texto = ' '.join(respostas)
    encodings = tokenizer(texto, return_tensors="pt").to(model.device)
    input_ids = encodings.input_ids
    seq_len = input_ids.size(1)
    max_len = getattr(model.config, "max_position_embeddings", 1024)
    max_len = min(max_len, 1024)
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
