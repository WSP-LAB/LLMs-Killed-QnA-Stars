import pandas as pd
import numpy as np
from sklearn.metrics import roc_curve, auc
import pickle
import os
import argparse
import warnings
warnings.filterwarnings('ignore')

class StackingInference:
    def __init__(self, model_path='./stacking_lr_model.pkl'):
        self.model_path = model_path
        self.meta_lr = None

        # Testing data scores
        self.test_dt_scores_orig = None
        self.test_rm_scores_orig = None
        self.test_tf_scores_orig = None
        self.test_labels = None

    def load_model(self):
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found at {self.model_path}")

        with open(self.model_path, 'rb') as f:
            self.meta_lr = pickle.load(f)

        print(f"Model loaded from: {self.model_path}")
        print(f"Coefficients: {self.meta_lr.coef_}")

    def load_testing_scores(self):
        # Load DT scores
        dt_test_df = pd.read_csv('./result/DT_score_final.csv')
        self.test_labels = dt_test_df['true_label'].values
        dt_predictions = dt_test_df['predicted_label'].values
        dt_confidences = dt_test_df['prediction_score'].values

        self.test_dt_scores_orig = np.zeros(len(dt_predictions))
        for i in range(len(dt_predictions)):
            if dt_predictions[i] == 1:
                self.test_dt_scores_orig[i] = dt_confidences[i]
            else:
                self.test_dt_scores_orig[i] = 1 - dt_confidences[i]

        # Load RM scores
        with open('./result/RM_score_final.txt', 'r') as f:
            lines = f.readlines()

        self.test_rm_scores_orig = np.zeros(10000)
        line_idx = 1
        sample_idx = 0

        while line_idx < len(lines) and sample_idx < 10000:
            line = lines[line_idx].strip()
            if '[Original' in line:
                score = float(line.split('Score: ')[1])
                self.test_rm_scores_orig[sample_idx] = score
                sample_idx += 1
                line_idx += 1

                if line_idx < len(lines):
                    sampled_line = lines[line_idx].strip()
                    if '[Sampled' in sampled_line:
                        sampled_score = float(sampled_line.split('Score: ')[1])
                        self.test_rm_scores_orig[sample_idx] = sampled_score
                        sample_idx += 1
            line_idx += 1

        # Load TF scores
        with open('./result/TF_score_final.txt', 'r') as f:
            lines = f.readlines()

        self.test_tf_scores_orig = np.zeros(10000)
        line_idx = 1
        sample_idx = 0

        while line_idx < len(lines) and sample_idx < 10000:
            line = lines[line_idx].strip()
            if '[Original' in line:
                score = float(line.split('Score: ')[1])
                self.test_tf_scores_orig[sample_idx] = score
                sample_idx += 1
            elif '[Sampled' in line:
                score = float(line.split('Score: ')[1])
                self.test_tf_scores_orig[sample_idx] = score
                sample_idx += 1
            line_idx += 1


    def predict(self):
        # Prepare test features
        X_test = np.column_stack([
            self.test_dt_scores_orig,
            self.test_rm_scores_orig,
            self.test_tf_scores_orig
        ])

        # Get predictions from meta-model
        predictions = self.meta_lr.predict_proba(X_test)[:, 1]

        return predictions

    def calculate_auc(self, predictions):
        fpr, tpr, _ = roc_curve(self.test_labels, predictions)
        auc_score = auc(fpr, tpr)

        print(f"\nAUC Score: {auc_score:.4f}")
        print(f"\nTest samples: {len(self.test_labels)}")
        print(f"Human samples: {np.sum(self.test_labels == 0)}")
        print(f"AI samples: {np.sum(self.test_labels == 1)}")

        return auc_score

    def save_results(self, predictions, threshold=0.913, output_path='./stacking_inference_results.csv'):
        # Create DataFrame with all relevant information
        results_df = pd.DataFrame({
            'sample_id': range(len(predictions)),
            'true_label': self.test_labels,
            'dt_score': self.test_dt_scores_orig,
            'rm_score': self.test_rm_scores_orig,
            'tf_score': self.test_tf_scores_orig,
            'stacking_prediction': predictions,
            'predicted_label': (predictions > threshold).astype(int)
        })

        # Save to CSV
        results_df.to_csv(output_path, index=False)

        print(f"Results saved to: {output_path}")

        return output_path

    def run(self, threshold=0.913, output_path='./stacking_inference_results.csv'):
        self.load_model()
        self.load_testing_scores()
        predictions = self.predict()
        auc_score = self.calculate_auc(predictions)
        output_path = self.save_results(predictions, threshold=threshold, output_path=output_path)

        return predictions, auc_score, output_path


def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--threshold', type=float, default=0.913)
    parser.add_argument('--model-path', type=str, default='./stacking_lr_model.pkl')
    parser.add_argument('--output', type=str, default='./stacking_inference_results.csv')
    args = parser.parse_args()

    # Initialize inference
    inferencer = StackingInference(model_path=args.model_path)

    # Run inference and print AUC
    predictions, auc_score, output_path = inferencer.run(threshold=args.threshold, output_path=args.output)

    print(f"\nThreshold used: {args.threshold}")
    print(f"Final AUC: {auc_score:.4f}")
    print(f"Results file: {output_path}")

if __name__ == "__main__":
    main()
