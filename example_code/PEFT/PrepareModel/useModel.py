from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, DataCollatorWithPadding
from conf import MAX_LEN,MODEL_PATH


"""
This module initializes a pretrained sequence classification model and its
tokenizer using the Hugging Face Transformers library. It also provides
a tokenization function to preprocess text data before passing it to the model.
"""

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
trainer = Trainer(model=model,data_collator=DataCollatorWithPadding(tokenizer))


def tokenize(batch):
    """
    Tokenizes input text data using the pretrained tokenizer.
    Applies truncation to limit the sequence length and prepares the data
    for model processing.
    """
    
    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=MAX_LEN,
        padding=False
    )