import os
import pandas as pd 
import chromadb
import hashlib
from chromadb import Collection
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from tqdm import tqdm
from sentence_transformers import CrossEncoder
from conf import RERANKER_MODEL_NAME, EMBEDDING_MODEL_NAME, COLLECTION_NAME, RERANKER_K, RETRIEVER_K


"""
This module implements the retrieval component of a Retrieval-Augmented Generation (RAG)
system for PKD business activity classification. It manages a persistent ChromaDB vector
database, generates embeddings for business activity descriptions, retrieves relevant
records based on semantic similarity, and reranks the retrieved results using a Cross-Encoder
model to provide the most relevant context for PKD classification.
"""

reranker = CrossEncoder(RERANKER_MODEL_NAME,  model_kwargs={"cache_dir": "./model/"})

def load_or_create_database(database_path: str):
    """
    Checks whether the database directory exists. If it does not exist,
    creates a new directory for the database.

    Returns:
        1 if the database directory already exists, otherwise 0.
    """

    if os.path.exists(database_path):
        print("Read from exits database")
        return 1
    elif not os.path.exists(database_path):
        print("Not find exits database, create new database")
        os.makedirs(database_path)
        return 0
    

def build_rag_database(df: pd.DataFrame, database_path: str) ->Collection:
    """
    Creates or loads a persistent ChromaDB vector database and populates it
    with business activity descriptions and their corresponding PKD codes.
    Generates embeddings for each description and stores them along with
    metadata to enable semantic search.
    """
    client = chromadb.PersistentClient(path=database_path)
    if load_or_create_database(database_path) == 0:
        embedding_func = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL_NAME, model_kwargs={"cache_dir": "./model/"})
        
        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=embedding_func
        )
    else:
        collection = client.get_collection(name=COLLECTION_NAME)

    if collection.count() >0:
        return collection

    if collection.count() == 0:
        print("Build database")
        batch_size = 32
        for i in tqdm(range(0, len(df), batch_size), desc="ChromaDB"):
            batch = df.iloc[i:i + batch_size].copy()
            
            batch = batch.dropna(subset=['opis', 'kod_pkd']).reset_index(drop=True)
            batch = batch[batch['opis'].str.strip() != ''].reset_index(drop=True)

            if len(batch) == 0:
                continue
            batch['opis'] = (
                batch['opis']
                    .str.lower()
                    .str.strip()
                    .str.replace(r"\s+", " ", regex=True)
                    
                )
            batch['kod_pkd'] = batch['kod_pkd'].astype(str)
            
            documents = ["passage: " + doc for doc in batch['opis'].tolist()]
            metadatas = batch[['kod_pkd']].to_dict('records')
            ids = [
                    f"{kod}_{hashlib.md5(opis.encode()).hexdigest()}"
                    for kod, opis in zip(batch['kod_pkd'], batch['opis'])
                ]
            
            try:
                collection.add(
                    documents=documents,
                    metadatas=metadatas,
                    ids=ids
                )
            except Exception as e:
                print(f"\nBatch Error {i//batch_size + 1} (indeksy {i}–{i+batch_size-1})")
                print(f"   Number of documents: {len(documents)}")
                print(f"   number of meta : {len(metadatas)}")
                print(f"   ID:         {len(ids)}")
                print(f"   Text error: {e}")

                batch.to_csv(f"./Errors/chromadb_error_batch_{i}.csv", index=False)
                
                continue
        print(f"Save {collection.count()} records")
    return collection

def retrieve_context(query: str, collection: Collection, top_k: int) -> str:
    """
    Retrieves business activity descriptions relevant to the given query
    using semantic search, then reranks the results with a Cross-Encoder
    model to select the most relevant PKD codes and return them as context.
    """
    
    reranker_k = top_k or RERANKER_K
    query_prefixed = "query: " + query

    results = collection.query(
        query_texts=[query_prefixed],
        n_results=RETRIEVER_K,
        include=["documents", "metadatas"]
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]

    if not docs:
        return "Brak pasujących rekordów w bazie PKD."

    clean_docs = [
        doc.replace("passage: ", "")
        for doc in docs
    ]

    pairs = [[query, doc] for doc in clean_docs]
    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(clean_docs, metas, scores),
        key=lambda x: x[2],
        reverse=True
    )[:reranker_k]

    parts = []

    for doc, meta, score in ranked:
        parts.append(
            f"Kod PKD: {meta['kod_pkd']}\n"
            f"Opis działalności: {doc}\n"
            f"Wynik rerankera: {float(score):.4f}"
        )

    return "\n\n".join(parts)