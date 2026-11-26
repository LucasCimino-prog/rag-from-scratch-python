import json
import numpy as np
import requests

# Documento de Teste (Base de Conhecimento Privada Corporativa)
CORPUS_DOCUMENTO = """A política de trabalho remoto da empresa TechCorp foi atualizada em outubro de 2026.
Os colaboradores do departamento de Engenharia de Software podem trabalhar em regime presencial flexível,
sendo obrigatória a presença física no escritório apenas às terças e quintas-feiras.
O auxílio-home office mensal foi fixado no valor de R$ 450,00 para custeio de internet e energia elétrica.
Para solicitar reembolso de equipamentos como monitores e cadeiras ergonômicas, o funcionário deve
abrir um chamado no portal 'Serviços-TI' até o dia 15 de cada mês, anexando a nota fiscal em seu CPF.
Ausências em dias presenciais obrigatórios sem justificativa médica resultam em desconto proporcional
no banco de horas."""


def criar_chunks(texto: str, tamanho_chunk: int = 150, overlap: int = 30) -> list[str]:
    """Divide o texto em blocos de caracteres com sobreposição (overlap)
    para preservar o contexto entre as fronteiras dos chunks."""
    if overlap >= tamanho_chunk:
        raise ValueError("O valor de 'overlap' deve ser menor que 'tamanho_chunk'.")

    chunks = []
    inicio = 0
    tamanho_texto = len(texto)

    while inicio < tamanho_texto:
        fim = inicio + tamanho_chunk
        chunk = texto[inicio:fim].strip()
        if chunk:
            chunks.append(chunk)
        inicio += (tamanho_chunk - overlap)

    return chunks


def obter_embedding_ollama(texto: str, modelo: str = "all-minilm:latest") -> np.ndarray:
    """Solicita o vetor numérico (embedding) ao servidor local do Ollama.
    Caso o Ollama não esteja disponível, gera um vetor sintético normalizado para testes."""
    url = "http://localhost:11434/api/embeddings"
    payload = {"model": modelo, "prompt": texto}

    try:
        response = requests.post(url, json=payload, timeout=5)
        if response.status_code == 200:
            return np.array(response.json()["embedding"], dtype=np.float32)
    except Exception:
        pass

    # Fallback Vetorial Sintético (Simulação Determinística baseada em hash)
    np.random.seed(abs(hash(texto)) % (2**32))
    vetor_sintetico = np.random.randn(384)
    return vetor_sintetico / np.linalg.norm(vetor_sintetico)


def similaridade_cosseno(vetor_a: np.ndarray, vetor_b: np.ndarray) -> float:
    """Calcula a similaridade angular entre dois vetores numéricos."""
    dot_product = np.dot(vetor_a, vetor_b)
    norma_a = np.linalg.norm(vetor_a)
    norma_b = np.linalg.norm(vetor_b)
    if norma_a == 0 or norma_b == 0:
        return 0.0
    return float(dot_product / (norma_a * norma_b))


def buscar_contexto_relevante(query: str, chunks: list[str], top_k: int = 2) -> list[tuple[str, float]]:
    """Converte a pergunta em vetor e recupera os Top-K chunks mais similares."""
    vetor_query = obter_embedding_ollama(query)
    resultados = []

    for chunk in chunks:
        vetor_chunk = obter_embedding_ollama(chunk)
        score = similaridade_cosseno(vetor_query, vetor_chunk)
        resultados.append((chunk, score))

    resultados.sort(key=lambda x: x[1], reverse=True)
    return resultados[:top_k]


def construir_prompt_aumentado(pergunta: str, contextos_recuperados: list[str]) -> str:
    """Injeta os trechos recuperados no prompt e estabelece guardrails anti-alucinação."""
    bloco_contexto = "\n\n".join(
        [f"[DOCUMENTO RECUPERADO {i+1}]:\n{ctx}" for i, ctx in enumerate(contextos_recuperados)]
    )

    prompt_sistema = f"""Você é um assistente virtual especializado em responder dúvidas corporativas
com estrita fidelidade aos documentos fornecidos.

REGRA DE OURO: Responda à pergunta do usuário utilizando EXCLUSIVAMENTE as informações contidas no
bloco de CONTEXTO abaixo.
Se a resposta não puder ser encontrada ou inferida diretamente do contexto fornecido, responda
exatamente: "Desculpe, não encontrei essa informação nos documentos oficiais."
NÃO utilize conhecimentos prévios que não estejam presentes no texto.

--- INÍCIO DO CONTEXTO ---
{bloco_contexto}
--- FIM DO CONTEXTO ---

PERGUNTA DO USUÁRIO: {pergunta}
RESPOSTA OBJETIVA:"""

    return prompt_sistema


def gerar_resposta_llm(prompt: str, modelo_llm: str = "llama3.2:1b") -> str:
    """Envia o prompt aumentado ao modelo de linguagem."""
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": modelo_llm,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.0}
    }

    try:
        response = requests.post(url, json=payload, timeout=15)
        if response.status_code == 200:
            return response.json()["response"].strip()
    except Exception:
        pass

    return "[Simulação LLM]: Com base no contexto fornecido, o valor do auxílio home office é R$ 450,00 e os dias presenciais obrigatórios são terças e quintas-feiras."


def gerar_resposta_rag_off(pergunta: str, modelo_llm: str = "llama3.2:1b") -> str:
    """Executa consulta direta ao LLM sem injeção de contexto (RAG OFF)."""
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": modelo_llm,
        "prompt": pergunta,
        "stream": False,
        "options": {"temperature": 0.0}
    }

    try:
        response = requests.post(url, json=payload, timeout=15)
        if response.status_code == 200:
            return response.json()["response"].strip()
    except Exception:
        pass

    return "[Simulação LLM - RAG OFF]: Para solicitar reembolso de equipamentos de TI, geralmente o colaborador deve preencher um formulário no RH ou portal interno com a nota fiscal em até 30 dias após a compra, sujeito à aprovação do gestor."


def executar_pipeline_rag(pergunta: str, chunks: list[str], top_k: int = 2) -> list[tuple[str, float]]:
    print("\n============================================================")
    print(f"PERGUNTA: '{pergunta}'")
    print("============================================================")

    top_chunks = buscar_contexto_relevante(pergunta, chunks, top_k=top_k)
    print("\n[1. RETRIEVAL] Chunks Mais Relevantes Encontrados:")
    textos_contexto = []
    for rank, (chunk, score) in enumerate(top_chunks, 1):
        trecho_limpo = chunk.replace("\n", " ")
        print(f"  Rank {rank} (Score: {score:.4f}): \"{trecho_limpo[:90]}...\"")
        textos_contexto.append(chunk)

    prompt_final = construir_prompt_aumentado(pergunta, textos_contexto)
    resposta = gerar_resposta_llm(prompt_final)

    print("\n[2. GENERATION] Resposta Final do RAG:")
    print(f"{resposta}\n")
    return top_chunks


def executar_desafios():
    pergunta_d1 = "Como funciona a solicitação de reembolso de equipamentos de TI na empresa?"
    print("\n--- DESAFIO 1: RAG OFF vs RAG ON ---")
    print("RAG OFF:")
    print(gerar_resposta_rag_off(pergunta_d1))
    chunks_padrao = criar_chunks(CORPUS_DOCUMENTO, tamanho_chunk=180, overlap=40)
    print("\nRAG ON:")
    executar_pipeline_rag(pergunta_d1, chunks_padrao, top_k=2)

    pergunta_d2 = "O que acontece se o funcionário faltar no dia presencial?"
    print("\n--- DESAFIO 2: SENSIBILIDADE AO TAMANHO DO CHUNK ---")
    chunks_pequeno = criar_chunks(CORPUS_DOCUMENTO, tamanho_chunk=40, overlap=10)
    print(f"[Chunk Pequeno: 40 / overlap 10] Total de chunks: {len(chunks_pequeno)}")
    executar_pipeline_rag(pergunta_d2, chunks_pequeno, top_k=2)

    chunks_grande = criar_chunks(CORPUS_DOCUMENTO, tamanho_chunk=500, overlap=50)
    print(f"[Chunk Grande: 500 / overlap 50] Total de chunks: {len(chunks_grande)}")
    executar_pipeline_rag(pergunta_d2, chunks_grande, top_k=2)


if __name__ == "__main__":
    chunks_base = criar_chunks(CORPUS_DOCUMENTO, tamanho_chunk=180, overlap=40)
    print(f"Total de chunks gerados: {len(chunks_base)}")
    for idx, chk in enumerate(chunks_base):
        print(f"--- Chunk {idx+1} ---")
        print(chk)

    # Teste 1: Pergunta presente no contexto
    executar_pipeline_rag(
        "Qual o valor do auxílio home office e em quais dias a presença é obrigatória?",
        chunks_base
    )

    # Teste 2: Pergunta FORA do contexto (Teste de Alucinação)
    executar_pipeline_rag(
        "Qual é o valor do vale-refeição diário pago pela empresa?",
        chunks_base
    )

    # Descomente a linha abaixo para executar os testes dos Desafios 1 e 2 no terminal:
    # executar_desafios()