import os
import requests
from conf import CLIENT_BASE_URL, API_KEY, CLASSIFICATION_MODEL

"""
This module handles business activity classification according to PKD codes
using a Large Language Model (LLM). It prepares classification prompts,
sends requests to the configured API, and processes the model's response
to identify the most suitable PKD code based on the provided business
description and candidate codes.
"""

def create_prompt(description: str, context: str)->str:
    """
    Creates a classification prompt containing the business activity description
    and candidate PKD codes. Instructs the LLM to select the most suitable code
    and return the result with a justification and confidence level.
    """

    prompt = f"""
                    Jesteś ekspertem klasyfikującym działalność gospodarczą według kodów PKD.
                    Opis analizowanej działalności:
                    {description}
                    Kandydaci znalezieni w bazie:
                    {context}
    
                    Wybierz kod najlepiej odpowiadający rzeczywistej działalności.
                    Traktuj kandydatów jako propozycje, a nie pewne odpowiedzi.
                    Nie twórz kodów spoza listy kandydatów.
    
                    Zwróć wynik w formacie:
                    KOD: [kod PKD]
                    UZASADNIENIE: [krótkie uzasadnienie]
                    PEWNOŚĆ: [niska, średnia lub wysoka]
    
                    Jeżeli żaden kandydat nie pasuje, napisz:
                    KOD: BRAK DOPASOWANIA"""

                    # English Version
                    # You are an expert in classifying business activities according to PKD (Polish Classification of Activities) codes. 
                    # Description of the business activity being analyzed:
                    # {description}
                    # Candidates found in the database:
                    # {context}

                    # Select the code that best corresponds to the actual business activity. 
                    # Treat the candidates as suggestions, not definitive answers. 
                    # Do not create codes that are not on the list of candidates. 

                    # Provide the result in the following format:
                    # CODE: [PKD code]
                    # JUSTIFICATION: [brief justification]
                    # CONFIDENCE: [low, medium, or high]

                    # If no candidate fits, write:
                    # CODE: NO MATCH
    return prompt

def client_ask(description: str, context: str) -> str:
    """
    Sends a classification prompt to the configured LLM API and returns
    the model's response containing the selected PKD code, justification,
    and confidence level.
    """

    prompt = create_prompt(description, context)

    response = requests.post(
        f"{CLIENT_BASE_URL}/api/chat/completions",
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": CLASSIFICATION_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "stream": False,
            "temperature": 0,
            
        },
        verify=False
    )

    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]