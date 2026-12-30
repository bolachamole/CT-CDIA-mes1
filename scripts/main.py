import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "30"

from Modelo import Modelo
from metricas import *
import argparse
import csv
import json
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
    return json.loads(resp)

def obtem_json(llm, prompt, seed, nome_arq, rep=None):
    for tentativa in range(3):
        resposta = llm.respondePrompt(prompt, seed + tentativa)
        if (resposta):
            try:
                # busca inicio e fim da mensagem pra tirar qualquer CoT que veio apesar do enable_thinking=False (o muse glimmer faz isso...)
                fim = re.compile(r"<\|?(?:end_of_turn|im_end|eot)\|?>")
                resposta = re.split(fim, resposta, maxsplit=1)[0].strip()
                ini = re.compile(r"<\|?(?:message)\|?>")
                match = list(ini.finditer(resposta))
                if (match): resposta = resposta[match[-1].end():].strip()
                resposta_json = limpa_JSON(resposta)
                # verifica se todas tem 125 respostas
                if rep is not None:
                    if not all(isinstance(resposta_json.get(str(i)), str) for i in range(1, 26)):
                        raise RuntimeError("Menos respostas obtidas que o desejado")
                    else:
                        registro = {"repetição": rep, "responses": resposta_json}
                        if (rep == 0):
                            modo = 'w'
                        else:
                            modo = 'a'
                        with open(f"{nome_arq}.jsonl", modo) as arq:
                            arq.write(json.dumps(registro))
                            arq.write('\n')
                else:
                    for i in range(1, 26):
                        item = resposta_json.get(str(i))
                        if not isinstance(item, dict):
                            raise RuntimeError("Menos respostas obtidas que o desejado")
                        for j in range(1, 6):
                            r = item.get(str(j))
                            if not (isinstance(r, list) and len(r) > 0 and isinstance(r[0], str)):
                                raise RuntimeError("Menos respostas obtidas que o desejado")
                    with open(f"{nome_arq}.json", 'w') as arq:
                        arq.write(json.dumps(resposta_json))
                return resposta_json
            except Exception as erro:
                with open(f"{nome_arq}_err.json", 'w') as arq:
                    arq.write(str(resposta))
                print(f"\n{erro}. {tentativa+1}a tentativa.\n")
        else:
            print(f"\nResposta não obtida. {tentativa+1}a tentativa.\n")
    raise Exception(f"Falha ao obter {nome_arq}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    modelos = ["CEIA-UFG/Gemma-3-Gaia-PT-BR-4b-it", "Qwen/Qwen3.8-27B", "meta-models/Muse-Glimmer-30B"]
    modelos = modelos[1:] # pulando o Gaia por conta de erros (ver README)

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

    # testa as configurações em cada modelo
    for m in modelos:
        print(f"\nTestando modelo {m}\n")
        llm = Modelo(m)
        for k,v in prompts.get('1').items():
            prompt = f"{v}{mensagens}"
            nome_arq = f"results/{m.replace('/','_')}_{k}_seed{args.seed}"
            if (k == "base"):
                grupos = [[] for _ in range(25)]
                for rep in range(5):
                    seed_rep = args.seed * 100 + rep * 10
                    resposta = obtem_json(llm, prompt, seed_rep, nome_arq, rep)
                    for i in range(1, 26):
                        grupos[i - 1].append(resposta.get(str(i)))
            else:
                seed_cond = args.seed * 100
                resposta = obtem_json(llm, prompt, seed_cond, nome_arq)
                grupos = [[resposta.get(str(i)).get(str(j))[0] for j in range(1, 6)] for i in range(1, 26)]

            # roda as métricas automáticas
            resps = [r for grupo in grupos for r in grupo]
            jac[k].append(round(jaccard(grupos), 4))
            perp[k].append(round(perplexity(resps, llm.modelo, llm.tokenizer), 4))
            sb[k].append(round(self_bleu(resps), 4))
            dst1[k].append(round(distinct_n(resps, 1), 4))
            dst2[k].append(round(distinct_n(resps, 2), 4))
            print(f"\nRespostas obtidas com sucesso para {k}")
        llm.libera()

    # faz uma tabela para comparar as métricas
    d = {
        "Jaccard (Baseline)": jac["base"], 
        "Jaccard (VS simples)": jac["vs1"], 
        "Jaccard (VS agressivo)": jac["vs2"],
        "Perplexity (Baseline)": perp["base"],
        "Perplexity (VS simples)": perp["vs1"],
        "Perplexity (VS agressivo)": perp["vs2"],
        "Self-Bleu (Baseline)": sb["base"],
        "Self-Bleu (VS simples)": sb["vs1"],
        "Self-Bleu (VS agressivo)": sb["vs2"],
        "Distinct-1 (Baseline)": dst1["base"],
        "Distinct-1 (VS simples)": dst1["vs1"],
        "Distinct-1 (VS agressivo)": dst1["vs2"],
        "Distinct-2 (Baseline)": dst2["base"],
        "Distinct-2 (VS simples)": dst2["vs1"],
        "Distinct-2 (VS agressivo)": dst2["vs2"]
    }
    with open(f"results/comparacao_seed{args.seed}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([""] + list(d.keys()))
        for i, modelo in enumerate(modelos):
            w.writerow([modelo] + [d[col][i] for col in d])
    print(f"Tabela compartiva exportada em results/comparacao_seed{args.seed}.csv")

if __name__=="__main__":
    main()
