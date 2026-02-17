"""
Confusion Matrix Visualization
================================
Plots a beautiful confusion matrix for the model predictions.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import pickle

def plot_confusion_matrix(y_true, y_pred, labels=['Not Taken', 'Taken'], 
                         title='Confusion Matrix', save_path='confusion_matrix.png'):
    """
    Plot and save a confusion matrix.
    
    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    labels : list
        Class labels for display
    title : str
        Plot title
    save_path : str
        Path to save the plot
    """
    # Calculate confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Confusion matrix with counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels,
                cbar_kws={'label': 'Count'}, ax=ax1)
    ax1.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
    ax1.set_ylabel('True Label', fontsize=12, fontweight='bold')
    ax1.set_title(f'{title}\n(Counts)', fontsize=14, fontweight='bold')
    
    # Add percentage annotations
    total = cm.sum()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            percentage = cm[i, j] / total * 100
            ax1.text(j + 0.5, i + 0.7, f'({percentage:.1f}%)', 
                    ha='center', va='center', fontsize=10, color='gray')
    
    # Plot 2: Normalized confusion matrix (percentages)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Greens',
                xticklabels=labels, yticklabels=labels,
                cbar_kws={'label': 'Percentage'}, ax=ax2)
    ax2.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
    ax2.set_ylabel('True Label', fontsize=12, fontweight='bold')
    ax2.set_title(f'{title}\n(Normalized by True Label)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved confusion matrix to '{save_path}'")
    plt.show()
    
    # Print detailed metrics
    print("\n" + "=" * 60)
    print("CONFUSION MATRIX BREAKDOWN")
    print("=" * 60)
    print(f"\nTrue Negatives (TN):  {cm[0,0]:4d} - Correctly predicted 'Not Taken'")
    print(f"False Positives (FP): {cm[0,1]:4d} - Incorrectly predicted 'Taken'")
    print(f"False Negatives (FN): {cm[1,0]:4d} - Incorrectly predicted 'Not Taken'")
    print(f"True Positives (TP):  {cm[1,1]:4d} - Correctly predicted 'Taken'")
    
    # Calculate metrics
    accuracy = (cm[0,0] + cm[1,1]) / cm.sum()
    precision = cm[1,1] / (cm[1,1] + cm[0,1]) if (cm[1,1] + cm[0,1]) > 0 else 0
    recall = cm[1,1] / (cm[1,1] + cm[1,0]) if (cm[1,1] + cm[1,0]) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"\n{'Metric':<20} {'Value':<10}")
    print("-" * 30)
    print(f"{'Accuracy':<20} {accuracy:.4f}")
    print(f"{'Precision':<20} {precision:.4f}")
    print(f"{'Recall':<20} {recall:.4f}")
    print(f"{'F1-Score':<20} {f1:.4f}")
    print("=" * 60)

def plot_all_confusion_matrices():
    """Plot confusion matrices for train, validation, and test sets."""
    
    print("=" * 80)
    print("CONFUSION MATRIX VISUALIZATION")
    print("=" * 80)
    
    # Load model and preprocessors
    print("\n[1] Loading model and preprocessors...")
    with open('best_model.pkl', 'rb') as f:
        model = pickle.load(f)
    
    with open('label_encoders.pkl', 'rb') as f:
        label_encoders = pickle.load(f)
    
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    
    with open('model_metadata.pkl', 'rb') as f:
        metadata = pickle.load(f)
    
    print(f"  ✓ Loaded {metadata['model_name']}")
    
    # Function to preprocess data
    def preprocess(df):
        X = df.drop('ProdTaken', axis=1)
        y = df['ProdTaken']
        
        # Encode categorical
        for col in metadata['categorical_cols']:
            X[col] = label_encoders[col].transform(X[col])
        
        # Scale numerical
        X[metadata['numerical_cols']] = scaler.transform(X[metadata['numerical_cols']])
        
        return X, y
    
    # Plot for each dataset
    datasets = [
        ('train.csv', 'Training Set', 'confusion_matrix_train.png'),
        ('val.csv', 'Validation Set', 'confusion_matrix_val.png'),
        ('test.csv', 'Test Set', 'confusion_matrix_test.png')
    ]
    
    for data_file, title, save_path in datasets:
        print(f"\n[2] Processing {title}...")
        
        # Load data
        df = pd.read_csv(data_file)
        X, y_true = preprocess(df)
        
        # Predict
        y_pred = model.predict(X)
        
        # Plot
        print(f"\n{title.upper()}")
        print("-" * 80)
        plot_confusion_matrix(y_true, y_pred, 
                            labels=['Not Taken', 'Taken'],
                            title=f'{title} - {metadata["model_name"]}',
                            save_path=save_path)
    
    print("\n" + "=" * 80)
    print("✓ All confusion matrices generated!")
    print("=" * 80)
    print("\nGenerated files:")
    print("  - confusion_matrix_train.png")
    print("  - confusion_matrix_val.png")
    print("  - confusion_matrix_test.png")

if __name__ == "__main__":
    plot_all_confusion_matrices()
