# rag-from-scratch-python

Implementação de um pipeline Retrieval-Augmented Generation (RAG) construído do zero em Python, utilizando apenas `numpy` e `requests`, sem frameworks de alto nível. O projeto executa chunking com sobreposição, geração de embeddings via Ollama (com fallback vetorial sintético determinístico), busca semântica por similaridade de cosseno e geração controlada com guardrails anti-alucinação.

## Estrutura do Projeto

```text
rag-from-scratch-python/
├── .venv/
├── .gitignore
├── rag_lab.py
├── requirements.txt
└── README.md
```

## Requisitos

- Python 3.10 ou superior
- Ollama instalado localmente (opcional; caso não esteja ativo, o script utiliza fallback sintético para embeddings e respostas simuladas)

Modelos recomendados no Ollama:

```bash
ollama pull all-minilm
ollama pull llama3.2:1b
```

## Instalação e Configuração

1. Clone o repositório:

```bash
git clone [https://github.com/LucasCimino-prog/rag-from-scratch-python.git](https://github.com/LucasCimino-prog/rag-from-scratch-python.git)
cd rag-from-scratch-python
```

2. Crie e ative o ambiente virtual:

```bash
python -m venv .venv
```

No Windows (Git Bash):

```bash
source .venv/Scripts/activate
```

No Linux/macOS:

```bash
source .venv/bin/activate
```

3. Instale as dependências:

```bash
pip install -r requirements.txt
```

## Execução

Com o ambiente virtual ativo, execute o script principal:

```bash
python rag_lab.py
```

Para executar também os experimentos comparativos (RAG OFF vs RAG ON e sensibilidade ao tamanho do chunk), descomente a chamada `executar_desafios()` no bloco `if __name__ == "__main__":` em `rag_lab.py`.

## Fluxo do Pipeline

1. **Chunking:** Divide o corpus corporativo em blocos de caracteres com janela de sobreposição (`overlap`) para preservar o contexto nas fronteiras dos trechos.
2. **Embeddings:** Converte cada chunk e a consulta do usuário em vetores numéricos via endpoint local do Ollama (`/api/embeddings`) ou via gerador vetorial sintético normalizado.
3. **Retrieval:** Calcula a similaridade de cosseno entre o vetor da consulta e os vetores dos chunks, selecionando os `top_k` trechos mais relevantes.
4. **Generation:** Injeta os trechos recuperados em um prompt com restrição estrita ao contexto fornecido e envia ao modelo de linguagem (`/api/generate`) com temperatura `0.0`.