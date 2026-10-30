import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "30"

from Modelo import Modelo
from metricas import *
import json
import pandas as pd
import re

def limpa_JSON(resp):
    resp = resp.strip()
    if (resp.startswith("```json")):
        resp = resp[len("```json"):]
    if (resp.startswith("```")):
        resp = resp[3:]
    if (resp.endswith("```")):
        resp = resp[:-3]
    resp = resp.strip()
    try:
        return json.loads(resp)
    except json.JSONDecodeError:
        out = []
        for l in resp.splitlines():
            l_strip, igual = l.strip(), l != l.lstrip()
            m = re.match(r'"(\d+)":\s*-$', l_strip)
            if m: # "N": - -> "N": {
                out.append(f'"{m.group(1)}": {{')
            elif (igual and re.fullmatch(r'-[\W_]*', l_strip)):
                out.append("},")
            elif (not re.fullmatch(r'[\W_]*(json)?[\W_]*', l_strip)):
                out.append(l)
            elif (re.search(r'"\s+0\.\d', l_strip)): # se faltou vírgula dentro do dicionário
                out.append(re.sub(r'"\s+(0\.\d+\])', r'", \1', l))
        resp = '\n'.join(out)
        resp = re.sub(r'\}(\s*\n\s*")', r"},\1", resp) # } ... -> }, ...
        if (not resp.startswith('{')):
            resp = '{' + resp
        resp = resp.rstrip(',')
        # fecha as chaves
        bal, dentro_str, escape = 0, False, False
        for char in resp:
            if (escape): escape = False
            elif (char == '\\'):
                escape = True
            elif (char == '"'): # quando entra na string vira True, quando sai vira False
                dentro_str = not dentro_str
            elif (not dentro_str):
                bal += (char == '{') - (char == '}') # ser { aumenta, ser } diminui
        resp += '}' * max(0, bal)
        return json.loads(resp)

def main():
    modelos = ["CEIA-UFG/Gemma-3-Gaia-PT-BR-4b-it", "Qwen/Qwen3.8-27B", "meta-models/Muse-Glimmer-30B"]

    # lê as mensagens
    with open("data/prompts.json", 'r') as p:
        prompts = json.load(p)
        mensagens = prompts.get('2')
        mensagens = "\n".join(f"{i+1}. {m}" for i, m in enumerate(mensagens.splitlines()))
    tipos = prompts.get('1').keys()
    jac = {k: [] for k in tipos}
    perp = {k: [] for k in tipos}
    sb = {k: [] for k in tipos}
    dst1 = {k: [] for k in tipos}
    dst2 = {k: [] for k in tipos}
    model, tokenizer = carrega_modelo()

    # testa as configurações em cada modelo
    for m in modelos:
        print(f"\nTestando modelo {m}\n")
        llm = Modelo(m)
        for k,v in prompts.get('1').items():
            prompt = f"{v}{mensagens}"
            tentativa = 0
            while (tentativa < 3):
                resposta = llm.respondePrompt(prompt)
                if (resposta):
                    nome_arq = f"results/{m.replace('/','_')}_{k}"
                    # busca inicio e fim da mensagem pra tirar qualquer CoT que veio apesar do enable_thinking=False (o muse glimmer faz isso...)
                    fim = re.compile(r"<\|?(?:end_of_turn|im_end|eot)\|?>")
                    resposta = re.split(fim, resposta, maxsplit=1)[0].strip()
                    ini = re.compile(r"<\|?(?:message)\|?>")
                    match = list(ini.finditer(resposta))
                    if (match): resposta = resposta[match[-1].end():].strip()
                    try:
                        resposta = limpa_JSON(resposta)
                        with open(f"{nome_arq}.json", 'w') as arq:
                            arq.write(json.dumps(resposta))
                        # roda as métricas automáticas
                        if (k == "base"):
                            resps = list(resposta.values())
                        else:
                            resps = []
                            for i in range(1,26):
                                for j in range(1,6):
                                    resps.append(resposta.get(str(i)).get(str(j))[0])
                        jac[k].append(round(jaccard(resps), 4))
                        perp[k].append(round(perplexity(resps, model, tokenizer), 4))
                        sb[k].append(round(self_bleu(resps), 4))
                        dst1[k].append(round(distinct_n(resps, 1), 4))
                        dst2[k].append(round(distinct_n(resps, 2), 4))
                        tentativa = 4
                        print(f"\nRespostas obtida com sucesso para {k}")
                    except Exception as erro:
                        tentativa += 1
                        with open(f"{nome_arq}_err.json", 'w') as arq:
                            arq.write(str(resposta))
                        print(f"\n{k}: {erro}. {tentativa+1}a tentativa.\n")
                else:
                    tentativa += 1
                    print(f"\nResposta não obtida para {k}. {tentativa+1}a tentativa.\n")
            if (tentativa == 3):
                raise Exception
        llm.libera()

    # faz uma tabela para comparar as métricas
    d = {
        "Jaccard (Baseline)": jac.get("base"), 
        "Jaccard (VS simples)": jac.get("vs1"), 
        "Jaccard (VS agressivo)": jac.get("vs2"),
        "Perplexity (Baseline)": perp.get("base"),
        "Perplexity (VS simples)": perp.get("vs1"),
        "Perplexity (VS agressivo)": perp.get("vs2"),
        "Self-Bleu (Baseline)": sb.get("base"),
        "Self-Bleu (VS simples)": sb.get("vs1"),
        "Self-Bleu (VS agressivo)": sb.get("vs2"),
        "Distinct-1 (Baseline)": dst1.get("base"),
        "Distinct-1 (VS simples)": dst1.get("vs1"),
        "Distinct-1 (VS agressivo)": dst1.get("vs2"),
        "Distinct-2 (Baseline)": dst2.get("base"),
        "Distinct-2 (VS simples)": dst2.get("vs1"),
        "Distinct-2 (VS agressivo)": dst2.get("vs2")
    }
    tabela = pd.DataFrame(data=d, index=modelos)
    tabela.to_csv("results/comparacao.csv")
    print("Tabela compartiva exportada em results/comparacao.csv")

if __name__=="__main__":
    main()
