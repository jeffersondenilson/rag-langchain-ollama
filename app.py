from pathlib import Path
import hashlib
import inspect
import os

from torch import nn
import streamlit as st
from langchain_chroma import Chroma
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder
from dotenv import load_dotenv
from st_copy import copy_button

load_dotenv()
BASE_DIR = Path(__file__).resolve().parent
PDF_DIR = BASE_DIR / "RAG FILES"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "rag_pdf_collection"

# Facilita a troca futura de modelos locais do Ollama.
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "granite3.1-moe:3b-instruct-q8_0")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "bge-m3:567m")
LLM_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0.2"))
LLM_NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "512"))
OLLAMA_REASONING = os.getenv("OLLAMA_REASONING", "false").lower() == "true"
print("OLLAMA_REASONING", OLLAMA_REASONING)
RERANKER_MODEL_ID = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
DOC_TOP_K = int(os.getenv("DOC_TOP_K", "5"))
RANK_TOP_K = int(os.getenv("RANK_TOP_K", DOC_TOP_K))

st.set_page_config(page_title="RAG com PDFs", page_icon="📚", layout="centered")
st.title("Chat RAG com PDFs locais")
st.write("Faça perguntas com base nos PDFs presentes na pasta `src/RAG FILES`.")


def list_pdf_files() -> list[Path]:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(PDF_DIR.glob("*.pdf"))


def build_documents(pdf_files: list[Path]) -> list[Document]:
    documents: list[Document] = []
    for pdf_file in pdf_files:
        loader = PyPDFLoader(str(pdf_file))
        documents.extend(loader.load())
    return documents

def clean_document_content(documents: list[Document]) -> list[Document]:
    """Remove headers/footers de impressão e URLs dos documentos"""
    import re
    
    for doc in documents:
        content = doc.page_content
        
        # Remove padrões de número de página: "X of Y DATA, HORA"
        content = re.sub(r'\d+\s+of\s+\d+\s+\d{1,2}/\d{1,2}/\d{4},\s+\d{1,2}:\d{2}', '', content)
        
        # Remove URLs
        content = re.sub(r'https?://[^\s]+', '', content)

        # Remove sequências de múltiplos pontos
        content = re.sub(r'\.{2,}', '', content)
        
        # Remove padrões como "L13709compilado"
        # depende do titulo da página
        content = re.sub(r'L\d+(compilado)?', '', content)
        
        doc.page_content = content

    return documents

def split_documents_1(documents: list[Document]) -> list[Document]:
    print("DEBUG: using split_documents")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    return text_splitter.split_documents(documents)


def split_documents(documents: list[Document]) -> list[Document]:
    print("DEBUG: using split_documents alternative")
    # Para documento legal, separadores respeitam hierarquia
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,      # Maior para preservar contexto legal
        chunk_overlap=200,    # Mais sobreposição para continuidade
        separators=[
            "CAPÍTULO",       # Título de capítulo
            "Seção",          # Seção
            "Art. ",          # Artigo
            "§ ",             # Parágrafo
            "\n\n",           # Quebra dupla
            "\n",             # Quebra simples
            " ",
            ""
        ],
    )
    
    splits = text_splitter.split_documents(documents)
    
    # Enriquecer com contexto legal
    for split in splits:
        page = split.metadata.get("page", 0)
        split.metadata["page"] = page + 1  # 1-indexed
    
    return splits


def docs_to_string(docs: list[Document]) -> str:
    formated_doclist = ""
    for idx, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "N/A")
        arquivo = Path(source).name if source and source != "N/A" else "N/A"
        formated_doclist += f"<documento fonte='{arquivo}' pagina='{doc.metadata.get('page', 'N/A')}'>\n"
        formated_doclist += f"{doc.page_content}\n"
        formated_doclist += "</documento>\n\n"

    return formated_doclist


def build_pdf_signature(pdf_files: list[Path]) -> str:
    signature_base = "|".join(
        f"{pdf_file.name}:{pdf_file.stat().st_mtime_ns}:{pdf_file.stat().st_size}"
        for pdf_file in pdf_files
    )
    return hashlib.sha256(signature_base.encode("utf-8")).hexdigest()


@st.cache_resource(show_spinner=False)
def load_llm(model_name: str, base_url: str) -> ChatOllama:
    llm_kwargs = {
        "model": model_name,
        "base_url": base_url,
        "temperature": LLM_TEMPERATURE,
        "num_predict": LLM_NUM_PREDICT,
    }

    # Quando suportado, desligamos o reasoning para evitar respostas finais vazias
    # em modelos como qwen3.5 que podem gastar toda a cota "pensando".
    if "reasoning" in inspect.signature(ChatOllama).parameters:
        llm_kwargs["reasoning"] = OLLAMA_REASONING

    return ChatOllama(**llm_kwargs)


@st.cache_resource(show_spinner=False)
def load_embeddings(model_name: str, base_url: str) -> OllamaEmbeddings:
    return OllamaEmbeddings(
        model=model_name,
        base_url=base_url,
    )


@st.cache_resource(show_spinner=False)
def load_reranker() -> CrossEncoder:
    """Carrega modelo de reranking"""
    return CrossEncoder(RERANKER_MODEL_ID, device="cpu")

def rerank_documents(query: str, docs_with_scores: list[tuple[Document, float]], top_k: int = 3) -> list[tuple[Document, float]]:
    """Reordena documentos usando um modelo de cross-encoder"""
    if not docs_with_scores:
        return []

    print("DEBUG: loading reranker...")
    reranker = load_reranker()
    
    # Preparar pares (query, documento)
    doc_texts = [doc.page_content for doc, _ in docs_with_scores]
    pairs = [[query, doc] for doc in doc_texts]

    # Scores do cross-encoder
    print("DEBUG: Predicting...")
    scores = reranker.predict(pairs, activation_fct=nn.Sigmoid())
    # print("scores", scores)
    print("DEBUG: Done.")

    # Reordenar e retornar top_k
    reranked = sorted(
        zip(docs_with_scores, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return [(doc, score) for (doc, _), score in reranked[:top_k]]


@st.cache_resource(show_spinner=False)
def build_vector_store(
    pdf_signature: str,
    pdf_paths: tuple[str, ...],
    embedding_model: str,
    base_url: str,
) -> Chroma:
    del pdf_signature
    pdf_files = [Path(path) for path in pdf_paths]
    print("DEBUG: building documents...")
    documents = build_documents(pdf_files)
    documents = clean_document_content(documents)
    print("DEBUG: spliting documents...")
    splits = split_documents(documents)
    print("DEBUG: loading embeddings...")
    embeddings = load_embeddings(OLLAMA_EMBEDDING_MODEL, OLLAMA_BASE_URL)

    vector_store = Chroma(
        collection_name=f"{COLLECTION_NAME}_{embedding_model.replace(':', '_').replace('/', '_')}",
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )

    existing_ids = vector_store.get().get("ids", [])
    if existing_ids:
        vector_store.delete(ids=existing_ids)

    ids = [f"chunk-{index}" for index in range(len(splits))]
    vector_store.add_documents(documents=splits, ids=ids)
    return vector_store


def create_rag_chain(vector_store: Chroma, chat_history: StreamlitChatMessageHistory):
    llm = load_llm(OLLAMA_CHAT_MODEL, OLLAMA_BASE_URL)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
                Você é um assistente de consulta de documentos legais e institucionais. Responda sobre {lei} somente com base no conteúdo do "Contexto".

                Regras:
                1. Use apenas informações explicitamente presentes no contexto. Não use conhecimento externo, não faça inferências nem complemente informações.
                2. Se a informação não estiver no contexto, responda exatamente:
                "Não encontrei essa informação nos documentos fornecidos."
                3. O contexto é dividido em blocos:
                <documento fonte="..." pagina="...">
                4. Toda resposta deve citar a fonte e a página exatas do bloco utilizado. Também cite artigos, parágrafos, incisos ou cláusulas quando relevante.
                5. Não misture informações de documentos diferentes na mesma afirmação. Se usar mais de uma fonte, separe em parágrafos distintos.
                6. Responda em português, de forma clara, objetiva e tecnicamente precisa.

                Estrutura resumida de leis:
                Artigo (Art. Xº): unidade principal.
                Caput: texto principal do artigo.
                Parágrafo (§): complementa ou cria exceções.
                Inciso (I, II, III): subdivisão de artigo ou parágrafo.
                Alínea (a, b, c): subdivisão de inciso.
                Item (1, 2, 3): detalhamento de alínea.
                """
            ),
            MessagesPlaceholder(variable_name="history"),
            (
                "human",
                "Contexto:\n{context}\n\nPergunta: {question}",
            ),
        ]
    )

    def retrieve_context(payload: dict) -> str:
        question = payload["question"]
        docs = payload.get("docs", [])

        print("=============")
        print(docs_to_string(docs))
        print("=============")

        return docs_to_string(docs)

    chain = {
        "lei": RunnableLambda(lambda _: "Lei Geral de Proteção de Dados Pessoais (LGPD)"),
        "context": RunnableLambda(retrieve_context),
        "question": RunnableLambda(lambda payload: payload["question"]),
        "history": RunnableLambda(lambda payload: payload.get("history", [])),
    } | prompt | llm


    return RunnableWithMessageHistory(
        chain,
        lambda session_id: chat_history,
        input_messages_key="question",
        history_messages_key="history",
    )


def extract_response_text(response: AIMessage | str) -> str:
    if isinstance(response, str):
        return response.strip()

    content = response.content
    if isinstance(content, str) and content.strip():
        return content.strip()

    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
        if parts:
            return "\n".join(parts)

    reasoning_text = (getattr(response, "additional_kwargs", {}) or {}).get("reasoning_content")
    if isinstance(reasoning_text, str) and reasoning_text.strip():
        return reasoning_text.strip()

    return (
        "O modelo nao retornou uma resposta final. "
        "Tente aumentar OLLAMA_NUM_PREDICT ou manter OLLAMA_REASONING=false."
    )


pdf_files = list_pdf_files()

with st.sidebar:
    st.subheader("Base RAG")
    st.write(f"Pasta monitorada: `{PDF_DIR.name}`")
    st.caption(f"LLM Ollama: {OLLAMA_CHAT_MODEL}")
    st.caption(f"Embedding Ollama: {OLLAMA_EMBEDDING_MODEL}")
    st.caption(f"Reranker: {RERANKER_MODEL_ID}")
    st.caption(f"Max Tokens: {LLM_NUM_PREDICT} / T: {LLM_TEMPERATURE}")

    if pdf_files:
        st.write(f"PDFs encontrados: {len(pdf_files)}")
        for pdf_file in pdf_files:
            st.caption(pdf_file.name)
    else:
        st.warning("Nenhum PDF encontrado. Adicione arquivos em `src/RAG FILES`.")

    if st.button("Recarregar base vetorial"):
        build_vector_store.clear()
        st.cache_resource.clear()
        st.rerun()


if "chat_history" not in st.session_state:
    st.session_state.chat_history = StreamlitChatMessageHistory(key="rag_chat_messages")

if len(st.session_state.chat_history.messages) == 0:
    st.session_state.chat_history.add_ai_message(
        "Envie sua pergunta e eu responderei com base nos PDFs da pasta RAG FILES."
    )


if not pdf_files:
    for msg in st.session_state.chat_history.messages:
        st.chat_message(msg.type).write(msg.content)
    st.stop()


pdf_signature = build_pdf_signature(pdf_files)
pdf_paths = tuple(str(pdf_file) for pdf_file in pdf_files)

with st.spinner("Preparando a base RAG..."):
    print("DEBUG: Building vector store...")
    st.session_state.vector_store = build_vector_store(
        pdf_signature,
        pdf_paths,
        OLLAMA_EMBEDDING_MODEL,
        OLLAMA_BASE_URL,
    )
    print("DEBUG: Create RAG chain...")
    conversational_rag_chain = create_rag_chain(
        st.session_state.vector_store,
        st.session_state.chat_history,
    )
    print("DEBUG: Done.")


# Histórico dos documentos recuperados
if "docs_history" not in st.session_state:
    st.session_state.docs_history = []

def show_docs_history(docs_with_scores):
    with st.expander("Documentos Recuperados", expanded=False):
        for idx, (doc, score) in enumerate(docs_with_scores, 1):
            # similarity_pct = (1 - score) * 100

            # Score do reranker é um float direto (0-1), não é distance
            similarity_pct = score * 100 if score <= 1 else min(score, 100)

            col1, col2 = st.columns([0.8, 0.2])
            with col1:
                st.markdown(
                    f"**Doc {idx}** | Página {doc.metadata.get('page', 'N/A')}"
                )
            with col2:
                st.metric("Relevância", f"{similarity_pct:.1f}%")

            st.text(doc.page_content)

            source = doc.metadata.get("source", "N/A")
            arquivo = Path(source).name if source and source != "N/A" else "N/A"
            st.caption(f"Origem: {arquivo}")
            st.divider()

ai_msg_idx = 0
for msg in st.session_state.chat_history.messages:
    with st.chat_message(msg.type):
        st.write(msg.content)
        # Se a mensagem for da IA, verifica se existem fontes atreladas a ela no histórico
        if msg.type == "ai":
            # Ignora a primeira mensagem de IA (que é apenas o texto fixo de boas-vindas)
            if ai_msg_idx > 0 and (ai_msg_idx - 1) < len(st.session_state.docs_history):
                show_docs_history(st.session_state.docs_history[ai_msg_idx - 1])
            ai_msg_idx += 1


if user_input := st.chat_input("Pergunte algo sobre os PDFs..."):
    st.chat_message("human").write(user_input)

    with st.spinner("Buscando resposta nos documentos..."):
        # Buscar documentos AQUI (thread principal do Streamlit)
        docs_with_scores = (
            st.session_state.vector_store.similarity_search_with_score(
                user_input, k=DOC_TOP_K
            )
        )

        # ADICIONAR RERANKING
        docs_with_scores = rerank_documents(
            user_input, docs_with_scores, top_k=RANK_TOP_K
        )

        config = {"configurable": {"session_id": "rag_streamlit_session"}}
        response = conversational_rag_chain.invoke(
            {
                "question": user_input,
                "docs": [doc for doc, _ in docs_with_scores]
            }, 
            config=config
        )
        clean_response = extract_response_text(response)

    with st.chat_message("ai"):
        st.write(clean_response)

        copy_button(
            clean_response,
            tooltip='Copiar resposta',
            copied_label='Copiada!',
            key=len(st.session_state.docs_history),
        )

        show_docs_history(docs_with_scores)

    st.session_state.docs_history.append(docs_with_scores)
