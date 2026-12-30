# Instruções de execução
### Instale as dependências
```pip install -r requirements.txt```

Se estiver num ambiente Jupyter Notebook/Kaggle, rode
```%pip install -r requirements.txt```

### Executando o pipeline
Após concluir o passos anterior, deve-se executar o programa principal:

```python3 scripts/main.py```

Se estiver num ambiente Jupyter Notebook/Kaggle, rode
```%run scripts/main.py```

O parâmetro --seed (valor padrão 42) pode ser utilizado para alterar a distribuição base utilizada para obter as respostas.

Os resultados serão encontrados na pasta results.
