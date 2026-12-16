import sys
import os
import re 
import asyncio
import streamlit as st
import requests
from bs4 import BeautifulSoup
from sklearn.model_selection import train_test_split
from Helper_CSV.prepare_csv import prepare_pkd_data
from DataBase.rag_database import build_rag_database, retrieve_context
from conf import CHROMA_PATH, RAG_FILE,t
from urllib.parse import urlparse

sys.path.append(os.path.abspath(".."))
from Summary.TextHelper.text_help import analyze_single_text

MAX_LEN_DESC = 800
MAX_SIZE_BYTE = 200000


# Configure the Streamlit page layout, title, and icon.
st.set_page_config(
    page_title="PKD Classifier - RAG",
    page_icon="📊",
    layout="wide"
)

#Cut text
def truncate_text(text: str, max_len: int = MAX_LEN_DESC ) -> str:
    if not text:
        return ""

    text = str(text).strip()
    if len(text) <= max_len:
        return text

    truncated_text = text[:max_len]
    last_space =  truncated_text .rfind(" ")

    if last_space > int(max_len * 0.8):
        truncated_text = truncated_text[:last_space]
    return truncated_text.strip() + " [ucięto]"


# Sidebar configuration and language settings.
st.sidebar.header("⚙️ Settings / Ustawienia")

# Select the interface language.
lang = st.sidebar.selectbox("Language / Język", ["PL", "EN"], index=0)

# Is Valid url
def is_valid_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)
    except Exception:
        return False

# Scrap form url
def scrape_and_clean_url(url: str) -> str:
    if not is_valid_url(url):
        raise ValueError("Niepoprawny adres URL.")

    header = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/122 Safari/537.36"
        )
    }

    with requests.get(
        url,
        headers=header,
        timeout=(5, 15),
        stream=True,
        allow_redirects=True,
    ) as response:
        response.raise_for_status()

        content_type = response.headers.get("Content-Type", "").lower()
        if content_type and "html" not in content_type:
            raise ValueError("Adres nie prowadzi do dokumentu HTML.")

        fragmenty = []
        pobrano = 0

        for fragment in response.iter_content(chunk_size=8192):
            if not fragment:
                continue

            pobrano += len(fragment)
            if pobrano > MAX_SIZE_BYTE:
                break
            fragmenty.append(fragment)

        kodowanie = response.encoding or "utf-8"
        html_content = b"".join(fragmenty).decode(kodowanie, errors="ignore")

    try:
        soup = BeautifulSoup(html_content, "lxml")
    except Exception:
        soup = BeautifulSoup(html_content, "html.parser")

    for element in soup(["script","style","header","footer","nav","aside","noscript","svg","form"]):
        element.decompose()

    text = soup.get_text(separator=" ")
    text = re.sub(r"\s+", " ", text).strip()

    return truncate_text(text)


# Format a 4-digit PKD code by inserting a dot after the first two digits (e.g., 2363 to 23.63).
def format_pkd_code(code):
  code = code.strip()
  if len(code) == 4:
    return f"{code[:2]}.{code[2:]}"
  return code

# Configure model parameters in the sidebar.
embedding_model = st.sidebar.selectbox(
    "EMBEDDING_MODEL_NAME",
    [
        "intfloat/multilingual-e5-large",
        "sdadas/polish-roberta-base-v2",
        "sdadas/mmlw-e5-base"
    ],
    index=0
)

reranker_model = st.sidebar.selectbox(
    "RERANKER_MODEL_NAME",
    [
        "BAAI/bge-reranker-v2-gemma"
    ],
    index=0
)

retriever_k = st.sidebar.slider(
    "RETRIEVER_K",
    min_value=1,
    max_value=20,
    value=10
)

# Cache the RAG database and training data initialization.
@st.cache_resource
def load_rag_system(file_path, chroma_path):
    data = prepare_pkd_data(file_path)

    if data is not None:
        df_train, _ = train_test_split(data, test_size=0.2, random_state=42, stratify=data["kod_pkd"])
        rag_col = build_rag_database(df_train, chroma_path)
        return rag_col
    return None

# Load the RAG database while displaying a localized spinner message.
with st.spinner(t[lang]["spinner_init"]):
    rag_collection = load_rag_system(RAG_FILE, CHROMA_PATH)
   

# Main application interface header.
st.title(t[lang]["title"])
st.write(t[lang]["description"])

# Initialize session state for the text input field.
if "scraped_text" not in st.session_state:
    st.session_state["scraped_text"] = "Firma zajmuje się produkcją gumy do aut"

# URL input and content fetching section.
col1, col2 = st.columns([3, 1])
with col1:
    url_input = st.text_input(t[lang]["url_label"], placeholder=t[lang]["url_placeholder"])

with col2:
    st.write("") 
    st.write("") 
    fetch_button = st.button(t[lang]["fetch_btn"])

# Handle scraping and cleaning text content from the provided URL.
if fetch_button:
    if url_input:
        try:
            headers = {"User-Agent": "Mozilla/5.0"}
            response = requests.get(url_input, headers=headers, timeout=10)
            if response.status_code == 200:           
                st.session_state["scraped_text"] = scrape_and_clean_url(url_input) #Truncate the cleaned text to MAX_DLUGOSC_OPISU characters.
                st.success(t[lang]["success_fetch"])
            else:
                st.error(f"{t[lang]['err_http']} {response.status_code}")
        except Exception as e:
            st.error(f"{t[lang]['err_fetch']} {e}")
    else:
        st.warning(t[lang]["warn_url"])

# Text area bound to the current session state.
txt_input = st.text_area(t[lang]["txt_label"], value=st.session_state["scraped_text"], height=150)

# Classification trigger button.
if st.button(t[lang]["class_btn"], type="primary"):
    if rag_collection is None:
        st.error(t[lang]["err_db"])

    elif not txt_input.strip():
        st.warning(t[lang]["warn_empty"])
    else:
        try:
            with st.spinner(t[lang]["spinner_class"]):

                # Step 1: Analyze the company description using an external API.
                st.write("### Analiza działalności firmy")
                company_summary = analyze_single_text(
                    str(txt_input)
                )

                if company_summary in ("No Description", "No results"):
                    st.warning("Nie udało się wygenerować profilu firmy.")
                    st.stop()

                st.success("Analiza zakończona.")

                st.write("### Profil działalności")
                st.write(company_summary)

                # Step 2: Retrieve relevant context from the RAG collection.
                results = retrieve_context(
                    str(company_summary),
                    rag_collection,
                    top_k=retriever_k
                )

                # Step 3: Process and format the retrieved PKD codes.
                if not results:
                    st.warning(t[lang]["warn_no_results"])

                else:
                    if isinstance(results, str):
                        elementy = results.split("|")
                    else:
                        elementy = results

                    raw_pkd_codes = [
                        str(e).replace("Kod PKD:", "").strip()
                        for e in elementy
                    ]

                    pkd_codes = [
                        format_pkd_code(k)
                        for k in raw_pkd_codes
                        if k
                    ]

                    # Display the main and secondary PKD classification results.
                    st.subheader(t[lang]["info_code"])
                    if pkd_codes:
                        st.markdown(
                            t[lang]["info_main_code"] + ": " +
                            f"<span style='font-size:36px;"
                            f"font-weight:bold;color:#00FF00;'>"
                            f"{pkd_codes[0]}</span>",
                            unsafe_allow_html=True
                        )
                        st.write("---")
                        st.write(
                            t[lang]["info_code_left"]
                        )
                        st.write(", ".join(pkd_codes[1:]))
                    else:
                        st.warning("Nie znaleziono kodów PKD.")

        except requests.RequestException as e:
            st.error(f"Błąd komunikacji z API: {e}")

        except ValueError as e:
            st.error(f"Błąd odpowiedzi modelu: {e}")

        except Exception as e:
            st.error(
                f"Wystąpił nieoczekiwany błąd: "
                f"{type(e).__name__}: {e}"
            )
