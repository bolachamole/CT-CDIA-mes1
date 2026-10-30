from huggingface_hub import snapshot_download
from transformers import AutoModelForMultimodalLM, AutoTokenizer
from typing import Any
import gc
import torch

class Modelo:
    def __init__(self, nome_modelo):
        try:
            snapshot_download(nome_modelo, local_files_only=True)
        except Exception:
            snapshot_download(nome_modelo, max_workers=4)
        self.tokenizer = AutoTokenizer.from_pretrained(nome_modelo)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        modelo: Any = AutoModelForMultimodalLM.from_pretrained(nome_modelo, dtype="bfloat16")
        self.modelo = modelo.to(device)

    def respondePrompt(self, prompt):
        try:
            conversa = [{"role": "user", "content": prompt}]
            if (self.tokenizer.chat_template):
                input = self.tokenizer.apply_chat_template(
                    conversa,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                    enable_thinking=False,
                    reasoning_strength="low"
                )
            else:
                input = self.tokenizer(prompt, return_tensors="pt")
            with torch.inference_mode():
                resposta = self.modelo.generate(
                    **{k: v.to(self.modelo.device) for k, v in input.items()},
                    temperature=0.5,
                    max_new_tokens=4096,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
                )
            return self.tokenizer.decode(resposta[0][input["input_ids"].shape[1]:], skip_special_tokens=False).strip()
        except Exception as erro:
            print(erro)
        return None

    def libera(self):
        self.modelo = None
        self.tokenizer = None
        if (torch.cuda.is_available()):
            torch.cuda.empty_cache()
        gc.collect()
