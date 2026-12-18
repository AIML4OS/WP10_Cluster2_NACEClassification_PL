import pandas as pd
import time
import datetime
from Helper_CSV.prepare_csv import prepare_pkd_data
from DataBase.rag_database import build_rag_database,retrieve_context
from conf import CHROMA_PATH,RAG_FILE
from sklearn.model_selection import train_test_split
from API.llm_client import client_ask

"""
This module runs the PKD classification pipeline using a Retrieval-Augmented
Generation (RAG) approach. It loads and preprocesses PKD data, splits it into
training and testing datasets, builds the vector database, retrieves relevant
business activity descriptions, and uses an LLM to predict PKD codes.
It also evaluates predictions on a sample of test data and saves the results
to a CSV file while measuring the execution time.
"""


start_perf = time.perf_counter()
start_timestamp = datetime.datetime.now()

def return_RAG_predict(text):
    """
    Predicts the most appropriate PKD code for a given business activity.
    Retrieves relevant context from the RAG vector database and sends the
    business description together with the retrieved context to the LLM
    classification API.
    """
    
    query = str(text)
    context = retrieve_context(query, rag_collection, top_k=3)

    return client_ask(
        description=query,
        context=context,
    )
    
if __name__ == "__main__":
    print(f"Start APP: {start_timestamp.strftime('%H:%M:%S.%f')[:-3]}")
    data = prepare_pkd_data(RAG_FILE)
    if data is not None:
        df_train, df_test = train_test_split(data, test_size=0.2, stratify=data["kod_pkd"])
        rag_collection = build_rag_database(df_train, CHROMA_PATH)
        print("Read data collection")
        print("New data prepare ... ")
        sample_df = df_test.sample(10).copy()
        sample_df['predict_PKD'] = sample_df['opis'].apply(return_RAG_predict)
        sample_df = sample_df.reset_index(drop=True)
        sample_df.to_csv("./Output/predict_PKD_100_ALL_DATA_RAG_new.csv", sep="#")
        print("End process")
    else:
        print("!! Problem with vectorise database !! ")

    end_perf = time.perf_counter()
    end_timestamp = datetime.datetime.now()

    total_work_time = end_perf - start_perf

print(f"End appliacation: {end_timestamp.strftime('%H:%M:%S.%f')[:-3]}")
print(f"Total time: {total_work_time / 60:.4f} miute")