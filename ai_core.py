import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# Charger la clé API
load_dotenv()


# 🧠 1. Le Cerveau (DeepSeek)
def get_brain():
    return ChatOpenAI(
        model="deepseek-chat",
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url=os.getenv("DEEPSEEK_BASE_URL"),
        temperature=0.7
    )


# 🔢 2. Le Traducteur de texte en nombres (Embeddings)
def get_embeddings():
    return OpenAIEmbeddings(
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url=os.getenv("DEEPSEEK_BASE_URL")
    )


# 📄 3. Créer la mémoire à partir d'un texte (RAG)
def create_memory_from_text(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_text(text)
    docs = [Document(page_content=chunk) for chunk in chunks]
    embeddings = get_embeddings()
    vector_store = FAISS.from_documents(docs, embeddings)
    return vector_store


# 🗣️ 4. La fonction ULTIME : Chat avec ou sans fichier + Historique
def chat_with_ai(messages_history, question, vector_store=None):
    brain = get_brain()

    # Le personnage de l'IA
    system_prompt = "Tu es Nexus AI, une IA ultra-avancée créée par un génie de 13 ans. Tu es experte en code, en recherche et en analyse. Tu réponds de manière claire, précise et tu utilises du Markdown pour le code."

    messages = [SystemMessage(content=system_prompt)]

    # Ajouter l'historique de la conversation
    for msg in messages_history:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        else:
            messages.append(AIMessage(content=msg["content"]))

    # Ajouter la question actuelle
    if vector_store:
        # Si un fichier est uploadé, on cherche le contexte
        retriever = vector_store.as_retriever()
        docs = retriever.invoke(question)
        context = "\n\n".join([doc.page_content for doc in docs])

        final_question = f"""CONTEXTE DU FICHIER FOURNI:
{context}

MA QUESTION: {question}

Réponds en utilisant le contexte si c'est pertinent, sinon utilise tes connaissances générales."""
        messages.append(HumanMessage(content=final_question))
    else:
        # Sinon, juste la question
        messages.append(HumanMessage(content=question))

    # Envoyer à DeepSeek
    response = brain.invoke(messages)
    return response.content