COLLECTION_NAME = "pkd_database" # Name of collection
EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-large" ## Tested models intfloat/multilingual-e5-large || sdadas/polish-roberta-base-v2 || sdadas/mmlw-e5-base
RERANKER_MODEL_NAME = "BAAI/bge-reranker-v2-gemma" ##"BAAI/bge-reranker-v2-gemma"  Reranked LLM model for multilangual
RETRIEVER_K = 10 # How many records we return from retriever 
RERANKER_K = 3 # How many records return from reranked function

RAG_FILE = "../Dane/ALL_DATA.csv" # ./source/pkd.csv | ../Dane/ALL_DATA_20.04.2026.csv 
CHROMA_PATH = "./database/chroma_pkd_pl_train_set"

CLIENT_BASE_URL = "your-api"
API_KEY = "your-api-key"
CLASSIFICATION_MODEL = "your-model-for-classifications"


# Dictonary lang
t = {
    "PL": {
        "sidebar_config": "⚙️ Konfiguracja modelu",
        "title": "🔍 System Klasyfikacji PKD z użyciem RAG",
        "description": "Wprowadź adres URL strony internetowej, aby pobrać treść, lub wpisz opis firmy bezpośrednio w pole tekstowe.",
        "url_label": "URL strony internetowej",
        "url_placeholder": "https://przyklad.pl",
        "fetch_btn": "Pobierz treść z HTML",
        "txt_label": "Tekst do klasyfikacji (TXT)",
        "class_btn": "Klasyfikuj",
        "spinner_init": "Inicjalizowanie bazy wektorowej RAG... Proszę czekać.",
        "spinner_class": "Trwa wyszukiwanie kontekstu i klasyfikacja...",
        "success_fetch": "Pomyślnie pobrano i przycięto treść do 400 znaków!",
        "err_http": "Błąd HTTP:",
        "err_fetch": "Nie udało się pobrać strony:",
        "warn_url": "Najpierw wpisz adres URL.",
        "err_db": "Błąd: Baza wektorowa nie została poprawnie zainicjalizowana.",
        "warn_empty": "Tekst do klasyfikacji nie może być pusty.",
        "results_header": "Wyniki klasyfikacji (Kontekst RAG):",
        "info_results": "Znaleziono pasujące wpisy (Top K = {k}, Model: {model}):",
        "warn_no_results": "Brak wyników dla podanego zapytania.",
        "info_code": "Wyniki analizy kodów PKD",
        "info_code_left": "Inni kandydaci",
        "info_main_code": " Pierwszy kod PKD",
    },
    "EN": {
        "sidebar_config": "⚙️ Model Configuration",
        "title": "🔍 PKD Classification System using RAG",
        "description": "Enter a website URL to fetch content, or type the company description directly into the text field.",
        "url_label": "Website URL",
        "url_placeholder": "https://example.com",
        "fetch_btn": "Fetch HTML content",
        "txt_label": "Text for classification (description)",
        "class_btn": "Classify",
        "spinner_init": "Initializing RAG vector database... Please wait.",
        "spinner_class": "Searching for context and classifying...",
        "success_fetch": "Successfully fetched and truncated content to 400 characters!",
        "err_http": "HTTP Error:",
        "err_fetch": "Failed to fetch website:",
        "warn_url": "Please enter a URL first.",
        "err_db": "Error: Vector database was not initialized properly.",
        "warn_empty": "Classification text cannot be empty.",
        "results_header": "Classification Results (RAG Context):",
        "info_results": "Found matching entries (Top K = {k}, Model: {model}):",
        "warn_no_results": "No results found for the given query.",
        "info_code": "Predict PKD",
        "info_code_left": "Other candidates",
        "info_main_code": "First code PKD",
    }
}