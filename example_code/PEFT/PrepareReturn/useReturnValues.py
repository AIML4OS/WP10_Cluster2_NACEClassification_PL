import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import top_k_accuracy_score
from PrepareModel.useModel import trainer


"""
This module handles model predictions and evaluates classification performance.
It uses the Hugging Face Trainer to generate predictions, determines the most
probable class labels, and calculates Top-3, Top-5, and Top-10 accuracy metrics
to assess the model's classification performance.
"""

def return_trainer_pred(test_dataset):
    """
    Runs the trained model on the test dataset using the Hugging Face Trainer
    and returns the prediction output.
    """
    return trainer.predict(test_dataset)

def return_pred(test_dataset):
    """
    Generates predictions for the test dataset, selects the most probable
    class for each sample, and retrieves the true labels.

    Returns:
        Predicted labels, true labels, and the complete prediction output.
    """

    pred_output = return_trainer_pred(test_dataset)
    y_pred = np.argmax(pred_output.predictions, axis=-1)
    y_true = pred_output.label_ids

    return y_pred, y_true,pred_output

def return_top_results(test_dataset, NUM_LABELS):
    """
    Evaluates model performance using Top-K accuracy metrics.
    Converts model logits into probabilities and calculates Top-3,
    Top-5, and Top-10 accuracy scores.

    Returns:
        Tuple containing Top-3, Top-5, and Top-10 accuracy scores.
    """
    
    y_pred, y_true, pred_output = return_pred(test_dataset)

    pred_output = pred_output

    probs = torch.softmax(torch.tensor(pred_output.predictions),dim=-1).numpy()

    top3 = top_k_accuracy_score( y_true,probs,k=3,labels=np.arange(NUM_LABELS))
    top5 = top_k_accuracy_score(y_true,probs,k=5,labels=np.arange(NUM_LABELS))
    top10 = top_k_accuracy_score(y_true,probs,k=10,labels=np.arange(NUM_LABELS))
    return top3,top5,top10