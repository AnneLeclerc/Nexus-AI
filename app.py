import streamlit as st
from ai_core import create_memory_from_text, chat_with_ai

# 🎨 Configuration de la page
st.set_page_config(page_title="Nexus AI", page_icon="🚀", layout="wide")

# Titre
st.title("🚀 Nexus AI - L'Assistant Ultime")
st.markdown("### Discute librement ou importe un fichier pour l'analyser !")

# 💾 Initialisation de la session
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "messages" not in st.session_state:
    st.session_state.messages = []

# 📂 Barre latérale (Optionnelle maintenant !)
with st.sidebar:
    st.header("📂 Importer un fichier (Optionnel)")
    st.markdown("L'IA lira ce fichier en plus de ses connaissances.")

    uploaded_file = st.file_uploader(
        "Choisis un fichier",
        type=['txt', 'py', 'md', 'csv', 'pdf']
    )

    if uploaded_file is not None:
        file_content = uploaded_file.read().decode("utf-8")

        with st.spinner("🧠 L'IA mémorise ton fichier..."):
            st.session_state.vector_store = create_memory_from_text(file_content)

        st.success(f"✅ '{uploaded_file.name}' est dans la mémoire !")

    st.divider()

    if st.button("🗑️ Nouvelle conversation"):
        st.session_state.messages = []
        st.session_state.vector_store = None
        st.rerun()

# 💬 Affichage de l'historique du chat
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ⌨️ Input utilisateur
if prompt := st.chat_input("Pose-moi n'importe quelle question..."):
    # Afficher la question
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Réponse de l'IA
    with st.chat_message("assistant"):
        with st.spinner("🤔 Nexus AI réfléchit..."):
            try:
                # Appel à l'IA (avec ou sans fichier, elle gère toute seule !)
                response = chat_with_ai(
                    st.session_state.messages,
                    prompt,
                    st.session_state.vector_store
                )

                st.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})
            except Exception as e:
                st.error(f"❌ Erreur : {e}")