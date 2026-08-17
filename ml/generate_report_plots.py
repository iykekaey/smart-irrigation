import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

def main():
    print("Loading data and model...")
    # Setup paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, '../dataset/irrigation_dataset.csv')
    model_path = os.path.join(base_dir, 'irrigation_model.pkl')
    output_dir = os.path.join(base_dir, 'plots')
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load data
    df = pd.read_csv(data_path)
    X = df.drop('Irrigation_Action', axis=1)
    y = df['Irrigation_Action']
    
    # Load model
    model = joblib.load(model_path)
    
    # We'll just evaluate on a 20% test split to generate realistic plots
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    
    # 1. Confusion Matrix
    print("Generating Confusion Matrix...")
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No', 'Light', 'Heavy'], 
                yticklabels=['No', 'Light', 'Heavy'])
    plt.title('Confusion Matrix: Predicted vs Actual Irrigation')
    plt.xlabel('Predicted Action')
    plt.ylabel('Actual Action')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'), dpi=300)
    plt.close()
    
    # 2. Confidence Distribution
    print("Generating Confidence Distribution Plot...")
    confidences = np.max(y_proba, axis=1) * 100
    plt.figure(figsize=(10, 5))
    sns.histplot(confidences, bins=20, kde=True, color='teal')
    plt.axvline(np.mean(confidences), color='red', linestyle='dashed', linewidth=2, label=f'Mean: {np.mean(confidences):.1f}%')
    plt.title('Model Prediction Confidence Distribution')
    plt.xlabel('Confidence Score (%)')
    plt.ylabel('Frequency')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confidence_distribution.png'), dpi=300)
    plt.close()
    
    # 3. Feature Importance (extracting from RandomForest within the VotingClassifier pipeline)
    print("Generating Feature Importance...")
    try:
       
        rf_model = model.named_steps['classifier'].estimators_[0] # Assuming RF is first
        
        # Get feature names from column transformer
        preprocessor = model.named_steps['preprocessor']
        
        cat_features = preprocessor.transformers_[1][1].get_feature_names_out()
        num_features = preprocessor.transformers_[0][2]
        all_features = list(num_features) + list(cat_features)
        
        importances = rf_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        plt.figure(figsize=(10, 6))
        plt.title('Random Forest Feature Importance')
        plt.bar(range(len(importances)), importances[indices], align='center', color='coral')
        plt.xticks(range(len(importances)), [all_features[i] for i in indices], rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'feature_importance.png'), dpi=300)
        plt.close()
    except Exception as e:
        print(f"Skipping feature importance (could not extract from pipeline): {e}")

    print(f"Done! Graphs saved in {output_dir}")

if __name__ == '__main__':
    main()
