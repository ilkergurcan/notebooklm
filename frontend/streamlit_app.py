"""
Streamlit Frontend — NotebookLM benzeri 3 panelli arayüz.
Tamamen lokal çalışır, CDN veya dış kaynak KULLANILMAZ.
Sol: Kaynaklar + Otomatik Üretim | Orta: Sohbet | Sağ: Notlar
"""

import requests
import streamlit as st

# --- Sayfa Ayarları ---
st.set_page_config(
    page_title="NotebookLM — Doküman Asistanı",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# API base URL
API_URL = "http://localhost:8000/api"

# --- Lokal CSS (CDN yok) ---
st.markdown("""
<style>
    /* Ana layout */
    .main .block-container { padding-top: 1rem; max-width: 100%; }
    .stChatMessage { padding: 0.5rem; }

    /* Referans badge */
    .citation-badge {
        display: inline-block;
        background: #e3f2fd;
        color: #1565c0;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.8rem;
        margin: 2px;
        cursor: pointer;
    }

    /* Kaynak kartı */
    .source-card {
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 8px 12px;
        margin: 4px 0;
        background: #fafafa;
    }

    /* Üretim butonları */
    .generate-btn {
        width: 100%;
        margin: 4px 0;
    }
</style>
""", unsafe_allow_html=True)


# --- API İstemci Fonksiyonları ---

def api_get(path: str) -> dict | None:
    """API GET isteği gönder."""
    try:
        resp = requests.get(f"{API_URL}{path}", timeout=30)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        st.error(f"API hatası: {e}")
        return None


def api_post(path: str, json_data: dict | None = None, files: dict | None = None) -> dict | None:
    """API POST isteği gönder."""
    try:
        resp = requests.post(f"{API_URL}{path}", json=json_data, files=files, timeout=120)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.HTTPError as e:
        detail = ""
        try:
            detail = e.response.json().get("detail", "")
        except Exception:
            pass
        st.error(f"API hatası: {detail or e}")
        return None
    except Exception as e:
        st.error(f"Bağlantı hatası: {e}")
        return None


def api_delete(path: str) -> bool:
    """API DELETE isteği gönder."""
    try:
        resp = requests.delete(f"{API_URL}{path}", timeout=30)
        return resp.status_code in (200, 204)
    except Exception as e:
        st.error(f"API hatası: {e}")
        return False


def api_put(path: str, json_data: dict) -> dict | None:
    """API PUT isteği gönder."""
    try:
        resp = requests.put(f"{API_URL}{path}", json=json_data, timeout=30)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        st.error(f"API hatası: {e}")
        return None


def api_patch(path: str) -> dict | None:
    """API PATCH isteği gönder."""
    try:
        resp = requests.patch(f"{API_URL}{path}", timeout=30)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        st.error(f"API hatası: {e}")
        return None


# --- Session State Başlatma ---

if "current_notebook" not in st.session_state:
    st.session_state.current_notebook = None
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []


# --- Sidebar: Notebook Yönetimi ---

with st.sidebar:
    st.title("📚 NotebookLM")
    st.caption("RAG Tabanlı Doküman Asistanı")
    st.divider()

    # Notebook oluşturma
    with st.expander("➕ Yeni Notebook", expanded=False):
        nb_name = st.text_input("Notebook adı", key="new_nb_name")
        if st.button("Oluştur", key="create_nb", use_container_width=True):
            if nb_name:
                result = api_post("/notebooks", {"name": nb_name})
                if result:
                    st.session_state.current_notebook = result
                    st.session_state.chat_messages = []
                    st.rerun()

    # Notebook listesi
    st.subheader("Notebook'lar")
    notebooks_data = api_get("/notebooks")
    if notebooks_data and notebooks_data.get("notebooks"):
        for nb in notebooks_data["notebooks"]:
            col1, col2 = st.columns([4, 1])
            with col1:
                if st.button(
                    f"📓 {nb['name']}",
                    key=f"nb_{nb['id']}",
                    use_container_width=True,
                ):
                    st.session_state.current_notebook = nb
                    st.session_state.chat_messages = []
                    st.rerun()
            with col2:
                if st.button("🗑", key=f"del_nb_{nb['id']}"):
                    if api_delete(f"/notebooks/{nb['id']}"):
                        if (
                            st.session_state.current_notebook
                            and st.session_state.current_notebook["id"] == nb["id"]
                        ):
                            st.session_state.current_notebook = None
                            st.session_state.chat_messages = []
                        st.rerun()
    else:
        st.info("Henüz notebook yok. Yeni bir tane oluşturun.")


# --- Ana İçerik ---

if st.session_state.current_notebook is None:
    st.markdown("## 📚 NotebookLM — Doküman Asistanı")
    st.markdown("Sol panelden bir notebook seçin veya yeni oluşturun.")
    st.stop()

nb = st.session_state.current_notebook
nb_id = nb["id"]

st.markdown(f"### 📓 {nb['name']}")

# 3 sütunlu layout: Kaynaklar | Sohbet | Notlar
col_sources, col_chat, col_notes = st.columns([1, 2, 1])


# --- Sol Sütun: Kaynaklar + Otomatik Üretim ---

with col_sources:
    st.subheader("📁 Kaynaklar")

    # Dosya yükleme
    uploaded_file = st.file_uploader(
        "Dosya yükle",
        type=["pdf", "docx", "pptx", "txt", "md", "csv", "html"],
        key=f"upload_{nb_id}",
    )
    if uploaded_file and st.button("Yükle", key="upload_btn", use_container_width=True):
        with st.spinner("Dosya işleniyor..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
            result = api_post(f"/notebooks/{nb_id}/sources", files=files)
            if result:
                st.success(f"Yüklendi: {result['filename']} ({result['chunk_count']} chunk)")
                st.rerun()

    # Kaynak listesi
    sources_data = api_get(f"/notebooks/{nb_id}/sources")
    if sources_data and sources_data.get("sources"):
        for src in sources_data["sources"]:
            col_a, col_b, col_c = st.columns([3, 1, 1])
            with col_a:
                icon = "✅" if src["is_enabled"] else "⬜"
                st.markdown(f"{icon} **{src['filename']}**")
                st.caption(f"{src['chunk_count']} chunk | {src['file_size'] // 1024} KB")
            with col_b:
                if st.button("🔄", key=f"toggle_{src['id']}", help="RAG toggle"):
                    api_patch(f"/notebooks/{nb_id}/sources/{src['id']}/toggle")
                    st.rerun()
            with col_c:
                if st.button("🗑", key=f"del_src_{src['id']}", help="Sil"):
                    api_delete(f"/notebooks/{nb_id}/sources/{src['id']}")
                    st.rerun()
    else:
        st.info("Henüz kaynak yok.")

    # Otomatik üretim
    st.divider()
    st.subheader("⚡ Otomatik Üretim")

    gen_types = {
        "summary": "📝 Özet",
        "faq": "❓ SSS (FAQ)",
        "briefing": "📋 Brifing",
        "study_guide": "📖 Çalışma Rehberi",
        "timeline": "📅 Zaman Çizelgesi",
        "toc": "📑 İçindekiler",
    }

    for gen_type, label in gen_types.items():
        if st.button(label, key=f"gen_{gen_type}", use_container_width=True):
            with st.spinner(f"{label} üretiliyor..."):
                result = api_post(
                    f"/notebooks/{nb_id}/generate/{gen_type}",
                    json_data={"source_ids": None},
                )
                if result:
                    # Sonucu not olarak kaydetme seçeneği ile göster
                    st.session_state[f"gen_result_{gen_type}"] = result

    # Üretim sonuçlarını göster
    for gen_type in gen_types:
        key = f"gen_result_{gen_type}"
        if key in st.session_state:
            result = st.session_state[key]
            with st.expander(f"📄 {result['title']}", expanded=True):
                st.markdown(result["content"])
                if st.button("💾 Not olarak kaydet", key=f"save_gen_{gen_type}"):
                    note_result = api_post(
                        f"/notebooks/{nb_id}/notes",
                        {
                            "title": result["title"],
                            "content": result["content"],
                            "is_ai_generated": True,
                            "included_in_rag": False,
                        },
                    )
                    if note_result:
                        st.success("Not kaydedildi!")
                        del st.session_state[key]
                        st.rerun()


# --- Orta Sütun: Sohbet ---

with col_chat:
    st.subheader("💬 Sohbet")

    # Sohbet geçmişini yükle (ilk açılışta)
    if not st.session_state.chat_messages:
        history = api_get(f"/notebooks/{nb_id}/chat/history")
        if history and history.get("messages"):
            st.session_state.chat_messages = [
                {"role": msg["role"], "content": msg["content"], "citations": msg.get("citations")}
                for msg in history["messages"]
            ]

    # Mesajları göster
    chat_container = st.container(height=500)
    with chat_container:
        for msg in st.session_state.chat_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                # Referansları göster
                if msg.get("citations"):
                    with st.expander("📎 Referanslar", expanded=False):
                        for cit in msg["citations"]:
                            page_info = f", sayfa {cit['page_number']}" if cit.get("page_number") else ""
                            st.caption(
                                f"[{cit.get('ref_num', '?')}] {cit.get('source_name', '')}{page_info}"
                            )

    # Soru girişi
    user_input = st.chat_input("Sorunuzu yazın...", key=f"chat_input_{nb_id}")
    if user_input:
        # Kullanıcı mesajını ekle
        st.session_state.chat_messages.append({"role": "user", "content": user_input})

        # API'ye gönder
        with st.spinner("Yanıt üretiliyor..."):
            result = api_post(
                f"/notebooks/{nb_id}/chat",
                {"message": user_input},
            )
            if result:
                # Yanıtı ekle
                st.session_state.chat_messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "citations": result.get("citations", []),
                })

                # Önerilen soruları göster
                if result.get("suggested_questions"):
                    st.session_state["suggested_questions"] = result["suggested_questions"]

                st.rerun()

    # Önerilen sorular
    if "suggested_questions" in st.session_state:
        st.markdown("**Önerilen sorular:**")
        for q in st.session_state["suggested_questions"]:
            if st.button(f"💡 {q}", key=f"sq_{hash(q)}"):
                st.session_state.chat_messages.append({"role": "user", "content": q})
                with st.spinner("Yanıt üretiliyor..."):
                    result = api_post(
                        f"/notebooks/{nb_id}/chat",
                        {"message": q},
                    )
                    if result:
                        st.session_state.chat_messages.append({
                            "role": "assistant",
                            "content": result["answer"],
                            "citations": result.get("citations", []),
                        })
                        st.session_state["suggested_questions"] = result.get(
                            "suggested_questions", []
                        )
                        st.rerun()


# --- Sağ Sütun: Notlar ---

with col_notes:
    st.subheader("📝 Notlar")

    # Yeni not oluşturma
    with st.expander("➕ Yeni Not", expanded=False):
        note_title = st.text_input("Başlık", key="new_note_title")
        note_content = st.text_area("İçerik", key="new_note_content", height=100)
        note_rag = st.checkbox("RAG kapsamına dahil et", key="new_note_rag")
        if st.button("Kaydet", key="save_note", use_container_width=True):
            if note_title and note_content:
                result = api_post(
                    f"/notebooks/{nb_id}/notes",
                    {
                        "title": note_title,
                        "content": note_content,
                        "is_ai_generated": False,
                        "included_in_rag": note_rag,
                    },
                )
                if result:
                    st.success("Not kaydedildi!")
                    st.rerun()

    # Not listesi
    notes_data = api_get(f"/notebooks/{nb_id}/notes")
    if notes_data and notes_data.get("notes"):
        # Birleştirme seçimi
        merge_selection = []

        for note in notes_data["notes"]:
            with st.expander(
                f"{'🤖' if note['is_ai_generated'] else '📝'} {note['title']}",
                expanded=False,
            ):
                st.markdown(note["content"][:500])
                if len(note["content"]) > 500:
                    st.caption("... (devamı var)")

                rag_label = "RAG'dan çıkar" if note["included_in_rag"] else "RAG'a dahil et"
                col_n1, col_n2 = st.columns(2)
                with col_n1:
                    if st.button(rag_label, key=f"rag_note_{note['id']}"):
                        api_put(
                            f"/notebooks/{nb_id}/notes/{note['id']}",
                            {"included_in_rag": not note["included_in_rag"]},
                        )
                        st.rerun()
                with col_n2:
                    if st.button("🗑 Sil", key=f"del_note_{note['id']}"):
                        api_delete(f"/notebooks/{nb_id}/notes/{note['id']}")
                        st.rerun()

                # Birleştirme için seçim
                if st.checkbox("Birleştir", key=f"merge_{note['id']}"):
                    merge_selection.append(note["id"])

        # Birleştirme butonu
        if len(merge_selection) >= 2:
            merge_title = st.text_input("Birleştirilmiş not başlığı", key="merge_title")
            if st.button("Notları Birleştir", key="merge_btn", use_container_width=True):
                if merge_title:
                    result = api_post(
                        f"/notebooks/{nb_id}/notes/merge",
                        {"note_ids": merge_selection, "new_title": merge_title},
                    )
                    if result:
                        st.success("Notlar birleştirildi!")
                        st.rerun()
    else:
        st.info("Henüz not yok.")
