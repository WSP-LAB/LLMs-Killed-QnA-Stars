import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

class DeployStackingLR:
    def __init__(self):
        # Training data (from result_for_meta) - original scores for stacking
        self.train_dt_scores_orig = None
        self.train_rm_scores_orig = None
        self.train_tf_scores_orig = None
        self.train_labels = None

        # Testing data (from result) - original scores for stacking
        self.test_dt_scores_orig = None
        self.test_rm_scores_orig = None
        self.test_tf_scores_orig = None
        self.test_labels = None

        # Normalized scores for voting methods
        self.train_dt_scores = None
        self.train_rm_scores = None
        self.train_tf_scores = None
        self.test_dt_scores = None
        self.test_rm_scores = None
        self.test_tf_scores = None

        # Trained meta-model (Logistic Regression only)
        self.meta_lr = None

        self.scaler_train = MinMaxScaler()
        self.scaler_test = MinMaxScaler()

    def load_training_scores(self):
        print("Loading training scores from result_for_meta...")

        # Load DT training scores (CSV format)
        dt_train_df = pd.read_csv('./result_for_meta/for_meta_train_DT.csv')

        self.train_labels = dt_train_df['true_label'].values
        self.train_dt_scores_orig = dt_train_df['prediction_score'].values

        # Load RM training scores (CSV format)
        rm_train_df = pd.read_csv('./result_for_meta/for_meta_train_RM.csv')

        # Convert labels from Human/AI to 0/1
        rm_labels = []
        for label in rm_train_df['label']:
            if label == 'Human':
                rm_labels.append(0)
            else:
                rm_labels.append(1)

        self.train_rm_scores_orig = rm_train_df['prediction'].values

        # Load TF training scores (text format)
        with open('./result_for_meta/for_meta_train_TF.txt', 'r') as f:
            lines = f.readlines()

        # Parse TF training scores
        tf_scores = []
        line_idx = 1  # Skip header

        while line_idx < len(lines):
            line = lines[line_idx].strip()
            if '[Sample' in line and 'Score:' in line:
                score = float(line.split('Score: ')[1].split(',')[0])
                tf_scores.append(score)
            line_idx += 1

        self.train_tf_scores_orig = np.array(tf_scores)

        print(f"Training data loaded:")
        print(f"  DT scores: {len(self.train_dt_scores_orig)}")
        print(f"  RM scores: {len(self.train_rm_scores_orig)}")
        print(f"  TF scores: {len(self.train_tf_scores_orig)}")
        print(f"  Labels: {len(self.train_labels)}")

        min_length = min(len(self.train_dt_scores_orig), len(self.train_rm_scores_orig),
                        len(self.train_tf_scores_orig), len(self.train_labels))

        self.train_dt_scores_orig = self.train_dt_scores_orig[:min_length]
        self.train_rm_scores_orig = self.train_rm_scores_orig[:min_length]
        self.train_tf_scores_orig = self.train_tf_scores_orig[:min_length]
        self.train_labels = self.train_labels[:min_length]

    def load_testing_scores(self):
        print("Loading testing scores from result...")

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


    def sigmoid_normalize(self, scores):
        return 1 / (1 + np.exp(-scores))

    def normalize_scores(self):
        print("Creating normalized scores for voting methods...")

        # Create normalized versions for voting methods
        self.train_dt_scores = np.clip(self.train_dt_scores_orig, 0, 1)
        # Apply sigmoid normalization to RM scores
        self.train_rm_scores = self.sigmoid_normalize(self.train_rm_scores_orig)
        self.train_tf_scores = np.clip(self.train_tf_scores_orig, 0, 1)

        # Normalize testing scores - apply sigmoid to RM scores
        self.test_dt_scores = np.clip(self.test_dt_scores_orig, 0, 1)
        self.test_rm_scores = self.sigmoid_normalize(self.test_rm_scores_orig)
        self.test_tf_scores = np.clip(self.test_tf_scores_orig, 0, 1)

    def train_meta_model(self):
        print("Training Logistic Regression meta-model...")

        X_train = np.column_stack([self.train_dt_scores_orig, self.train_rm_scores_orig, self.train_tf_scores_orig])

        self.meta_lr = LogisticRegression(random_state=42, max_iter=1000)
        self.meta_lr.fit(X_train, self.train_labels)

        print("Logistic Regression meta-model training completed!")
        print(f"Model coefficients: {self.meta_lr.coef_}")
        print(f"Model intercept: {self.meta_lr.intercept_}")

    def save_model(self, model_path='./stacking_lr_model.pkl'):
        if self.meta_lr is None:
            print("Error: No trained model to save. Train the model first.")
            return False

        try:
            with open(model_path, 'wb') as f:
                pickle.dump(self.meta_lr, f)
            print(f"Meta-model saved to: {model_path}")
            print(f"Model size: {os.path.getsize(model_path) / 1024:.2f} KB")
            return True
        except Exception as e:
            print(f"Error saving model: {e}")
            return False

    def load_model(self, model_path='./stacking_lr_model.pkl'):
        if not os.path.exists(model_path):
            print(f"Error: Model file not found at {model_path}")
            return False

        try:
            with open(model_path, 'rb') as f:
                self.meta_lr = pickle.load(f)
            print(f"Meta-model loaded from: {model_path}")
            print(f"Model coefficients: {self.meta_lr.coef_}")
            print(f"Model intercept: {self.meta_lr.intercept_}")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False

    def predict_with_meta_model(self):

        # Prepare test features
        X_test = np.column_stack([self.test_dt_scores_orig, self.test_rm_scores_orig, self.test_tf_scores_orig])

        # Get predictions from meta-model
        lr_predictions = self.meta_lr.predict_proba(X_test)[:, 1]

        return lr_predictions

    def auc_weighted_voting(self):
        # Normalized weights according to AUC
        auc_weights = [0.3182, 0.3442, 0.3376]

        weighted_scores = (auc_weights[0] * self.test_dt_scores +
                          auc_weights[1] * self.test_rm_scores +
                          auc_weights[2] * self.test_tf_scores)

        return weighted_scores

    def hard_voting(self, threshold=0.5):
        dt_pred = (self.test_dt_scores > threshold).astype(int)
        rm_pred = (self.test_rm_scores > threshold).astype(int)
        tf_pred = (self.test_tf_scores > threshold).astype(int)

        # Majority vote
        votes = dt_pred + rm_pred + tf_pred
        ensemble_pred = (votes >= 2).astype(int)

        return ensemble_pred

    def calculate_metrics(self, predictions, threshold=0.5):
        if len(predictions.shape) > 1 or predictions.dtype == float:
            pred_binary = (predictions > threshold).astype(int)
        else:
            pred_binary = predictions

        tn, fp, fn, tp = confusion_matrix(self.test_labels, pred_binary).ravel()

        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        return {
            'fpr': fpr, 'fnr': fnr, 'accuracy': accuracy,
            'precision': precision, 'recall': recall, 'f1': f1,
            'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn
        }

    def find_threshold_lines(self, fprs, fnrs, thresholds):
        fprs = np.array(fprs)
        fnrs = np.array(fnrs)

        # Find threshold where FPR < 0.01
        fpr_low_indices = np.where(fprs < 0.01)[0]
        if len(fpr_low_indices) > 0:
            fpr_low_idx = fpr_low_indices[0]
            fpr_low_info = {'threshold': thresholds[fpr_low_idx], 'fpr': fprs[fpr_low_idx], 'fnr': fnrs[fpr_low_idx], 'found': True}
        else:
            fpr_low_idx = np.argmin(fprs)
            fpr_low_info = {'threshold': thresholds[fpr_low_idx], 'fpr': fprs[fpr_low_idx], 'fnr': fnrs[fpr_low_idx], 'found': False}

        # Find threshold where FNR < 0.01
        fnr_low_indices = np.where(fnrs < 0.01)[0]
        if len(fnr_low_indices) > 0:
            fnr_low_idx = fnr_low_indices[-1]
            fnr_low_info = {'threshold': thresholds[fnr_low_idx], 'fpr': fprs[fnr_low_idx], 'fnr': fnrs[fnr_low_idx], 'found': True}
        else:
            fnr_low_idx = np.argmin(fnrs)
            fnr_low_info = {'threshold': thresholds[fnr_low_idx], 'fpr': fprs[fnr_low_idx], 'fnr': fnrs[fnr_low_idx], 'found': False}

        # Find optimal threshold
        optimal_idx = np.argmin(fprs + fnrs)
        optimal_info = {'threshold': thresholds[optimal_idx], 'fpr': fprs[optimal_idx], 'fnr': fnrs[optimal_idx], 'found': True}

        return {'fpr_low': fpr_low_info, 'fnr_low': fnr_low_info, 'optimal': optimal_info}

    def generate_analysis(self):
        # Get meta-model predictions
        lr_predictions = self.predict_with_meta_model()

        test_methods = {
            'DeTeCtive': self.test_dt_scores,
            'ReMoDetect': self.test_rm_scores,
            'Text-Fluoroscopy': self.test_tf_scores
        }

        for name, scores in test_methods.items():
            fpr, tpr, _ = roc_curve(self.test_labels, scores)
            method_auc = auc(fpr, tpr)

        # Ensemble method AUC analysis
        print(f"\n{'ENSEMBLE METHOD AUC SCORES (TEST DATA)'}")
        print("-" * 40)

        ensemble_scores = {
            'AUC-Weighted': self.auc_weighted_voting(),
            'Stacking-LR': lr_predictions
        }

        for name, scores in ensemble_scores.items():
            fpr, tpr, _ = roc_curve(self.test_labels, scores)
            method_auc = auc(fpr, tpr)
            print(f"{name:<20} AUC: {method_auc:.4f}")

        eval_methods = {
            'Hard Voting': self.hard_voting(0.5),
            'AUC-Weighted': (self.auc_weighted_voting() > 0.5).astype(int),
            'Stacking-LR': (lr_predictions > 0.5).astype(int)
        }

        for name, pred in eval_methods.items():
            metrics = self.calculate_metrics(pred)
            print(f"{name:<20} | {metrics['fpr']:<6.4f} | {metrics['fnr']:<6.4f} | "
                  f"{metrics['f1']:<6.4f} | {metrics['accuracy']:<6.4f}")

        return test_methods, ensemble_scores

    def generate_unified_plots(self):
        # Get meta-model predictions
        lr_predictions = self.predict_with_meta_model()

        print("\nGenerating threshold analysis...")

        thresholds = np.round(np.linspace(0, 1, 1001), 3)

        ensemble_methods_thresh = {
            'Hard Voting': 'hard_voting',
            'AUC-Weighted\n(DT:0.3142, RM:0.3462, TF:0.3396)': 'auc_weighted',
            'Stacking-LR\n(Trained Meta-Model)': 'stacking_lr'
        }

        num_methods = len(ensemble_methods_thresh)
        cols = min(3, num_methods)
        rows = (num_methods + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(6*cols, 6*rows))
        fig.suptitle('DEPLOY STACKING LR Threshold Analysis\nTrained on result_for_meta, Tested on result\n(10K test samples: 5K Human + 5K AI)',
                     fontsize=16, fontweight='bold')

        if num_methods == 1:
            axes = [axes]
        elif rows == 1:
            axes = axes
        else:
            axes = axes.flatten()

        for idx, (method_name, method_type) in enumerate(ensemble_methods_thresh.items()):
            ax = axes[idx]
            fprs, fnrs = [], []

            for thresh in thresholds:
                if method_type == 'hard_voting':
                    pred = self.hard_voting(thresh)
                elif method_type == 'auc_weighted':
                    pred = (self.auc_weighted_voting() > thresh).astype(int)
                elif method_type == 'stacking_lr':
                    pred = (lr_predictions > thresh).astype(int)
                else:
                    continue

                metrics = self.calculate_metrics(pred)
                fprs.append(metrics['fpr'])
                fnrs.append(metrics['fnr'])

            # Plot curves
            ax.plot(thresholds, fprs, label='FPR', color='red', linewidth=3, marker='o', markersize=2)
            ax.plot(thresholds, fnrs, label='FNR', color='blue', linewidth=3, marker='s', markersize=2)

            # Add threshold lines
            threshold_info = self.find_threshold_lines(fprs, fnrs, thresholds)
            colors_thresh = ['purple', 'orange']
            styles_thresh = ['--', '-.']
            keys = ['fpr_low', 'fnr_low']

            for i, key in enumerate(keys):
                info = threshold_info[key]
                ax.axvline(x=info['threshold'], color=colors_thresh[i], linestyle=styles_thresh[i],
                          linewidth=2.5, alpha=0.9)

            y_positions = [0.8, 0.6, 0.4]
            for i, key in enumerate(keys):
                info = threshold_info[key]

                if key == 'fpr_low':
                    label_text = "FPR < 0.01" if info['found'] else "Min FPR"
                elif key == 'fnr_low':
                    label_text = "FNR < 0.01" if info['found'] else "Min FNR"
                else:
                    label_text = "Optimal"

                annotation_text = f"{label_text}\nt={info['threshold']:.4f}\nFPR={info['fpr']:.4f}\nFNR={info['fnr']:.4f}"
                x_pos = info['threshold'] + 0.05 if info['threshold'] < 0.7 else info['threshold'] - 0.25

                ax.annotate(annotation_text,
                           xy=(info['threshold'], y_positions[i]),
                           xytext=(x_pos, y_positions[i]),
                           arrowprops=dict(arrowstyle='->', color=colors_thresh[i], lw=1.5),
                           fontsize=9, color=colors_thresh[i],
                           bbox=dict(boxstyle="round,pad=0.2", facecolor=colors_thresh[i], alpha=0.1))

            ax.set_xlabel('Threshold', fontsize=12, fontweight='bold')
            ax.set_ylabel('Rate', fontsize=12, fontweight='bold')
            ax.set_title(method_name, fontsize=12, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)

        for idx in range(len(ensemble_methods_thresh), len(axes)):
            axes[idx].set_visible(False)

        plt.tight_layout()
        plt.savefig('./deploy_stacking_lr_threshold_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

    def generate_predictions_csv(self):
        # Get meta-model predictions
        lr_predictions = self.predict_with_meta_model()

        data = {
            'test_id': range(len(self.test_labels)),
            'true_label': self.test_labels,
            'hard_voting_score': None,
            'auc_weighted_score': self.auc_weighted_voting(),
            'stacking_lr_score': lr_predictions
        }

        dt_votes = (self.test_dt_scores > 0.5).astype(int)
        rm_votes = (self.test_rm_scores > 0.5).astype(int)
        tf_votes = (self.test_tf_scores > 0.5).astype(int)
        vote_counts = dt_votes + rm_votes + tf_votes
        data['hard_voting_score'] = vote_counts / 3.0

        # Create DataFrame and save to CSV
        df = pd.DataFrame(data)
        csv_path = './deploy_stacking_lr_predictions.csv'
        df.to_csv(csv_path, index=False)

        # Display basic statistics
        print(f"\nBasic statistics:")
        print(f"Hard Voting - Mean: {df['hard_voting_score'].mean():.4f}, Std: {df['hard_voting_score'].std():.4f}")
        print(f"AUC-Weighted - Mean: {df['auc_weighted_score'].mean():.4f}, Std: {df['auc_weighted_score'].std():.4f}")
        print(f"Stacking-LR - Mean: {df['stacking_lr_score'].mean():.4f}, Std: {df['stacking_lr_score'].std():.4f}")

        return csv_path

    def generate_threshold_analysis_csv(self):
        lr_predictions = self.predict_with_meta_model()

        thresholds = np.round(np.linspace(0, 1, 1001), 3)

        ensemble_methods_thresh = {
            'Hard_Voting': 'hard_voting',
            'AUC_Weighted': 'auc_weighted',
            'Stacking_LR': 'stacking_lr'
        }

        all_data = []

        for method_name, method_type in ensemble_methods_thresh.items():
            print(f"  Computing threshold analysis for {method_name}...")

            for thresh in thresholds:
                if method_type == 'hard_voting':
                    pred = self.hard_voting(thresh)
                elif method_type == 'auc_weighted':
                    pred = (self.auc_weighted_voting() > thresh).astype(int)
                elif method_type == 'stacking_lr':
                    pred = (lr_predictions > thresh).astype(int)
                else:
                    continue

                metrics = self.calculate_metrics(pred)

                tpr = metrics['recall']
                tnr = 1 - metrics['fpr']

                all_data.append({
                    'Method': method_name,
                    'Threshold': thresh,
                    'FPR': metrics['fpr'],
                    'FNR': metrics['fnr'],
                    'TPR': tpr,
                    'TNR': tnr,
                    'Accuracy': metrics['accuracy'],
                    'Precision': metrics['precision'],
                    'Recall': metrics['recall'],
                    'F1': metrics['f1']
                })

        # Create DataFrame and save to CSV
        df = pd.DataFrame(all_data)
        csv_path = './deploy_stacking_lr_threshold_analysis.csv'
        df.to_csv(csv_path, index=False)

        # Create simplified CSV with just (X, FNR, FPR) for each method
        for method_name in ensemble_methods_thresh.keys():
            method_data = df[df['Method'] == method_name][['Threshold', 'FNR', 'FPR']].copy()
            method_data.columns = ['X', 'FNR', 'FPR']

            simplified_csv_path = f'./deploy_stacking_lr_threshold_analysis_{method_name}.csv'
            method_data.to_csv(simplified_csv_path, index=False)
            print(f"Simplified threshold data for {method_name} saved to: {simplified_csv_path}")

        return csv_path

def main():
    analyzer = DeployStackingLR()

    analyzer.load_training_scores()
    analyzer.load_testing_scores()
    analyzer.normalize_scores()

    # Train meta-model
    analyzer.train_meta_model()

    # Save trained model
    print("\nSaving trained model...")
    analyzer.save_model('./stacking_lr_model.pkl')

    # Generate comprehensive analysis
    test_methods, ensemble_scores = analyzer.generate_analysis()

    # Generate plots
    analyzer.generate_unified_plots()

    # Generate predictions CSV
    csv_path = analyzer.generate_predictions_csv()

    # Generate threshold analysis CSV
    threshold_csv_path = analyzer.generate_threshold_analysis_csv()

if __name__ == "__main__":
    main()
