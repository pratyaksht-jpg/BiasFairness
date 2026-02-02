import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from importlib import import_module
from models.basenet import BaseNet
from models.utils import standard_train, standard_val, standard_test
from utils.evaluation import calculate_metrics


class CEbUTAI(BaseNet):
    """
    Confidence and Entropy-based Uncertainty-aware Test-time Adaptation for Imbalanced datasets
    
    This framework operates during inference (testing) phase without requiring model retraining.
    It uses predictive entropy and confidence scores to correct predictions for imbalanced datasets.
    """
    
    def __init__(self, opt, wandb):
        super(CEbUTAI, self).__init__(opt, wandb)
        self.set_network(opt)
        self.set_optimizer(opt)
        
        # CEbUTAI specific parameters from opt
        self.entropy_threshold_percentile = opt.get('entropy_threshold_percentile', 75.0)
        self.confidence_threshold = opt.get('confidence_threshold', 0.8)
        self.correction_strength = opt.get('correction_strength', 0.1)
        
        # These will be set during training
        self.entropy_threshold = None
        self.confidence_scores_cache = []
        
        # CEbUTAI specific parameters
        self.tau_unc = None  # Uncertainty threshold
        self.tau_conf = None  # Confidence threshold
        self.majority_class = None  # Will be determined from training data
        self.is_binary = (opt['num_classes'] == 2 or opt['output_dim'] == 1)
        
    def set_network(self, opt):
        """Define the network - same as baseline"""
        
        if self.is_3d:
            mod = import_module("models.basemodels_3d")
            cusModel = getattr(mod, self.backbone)
            self.network = cusModel(n_classes=self.output_dim, pretrained=self.pretrained).to(self.device)
        elif self.is_tabular:
            mod = import_module("models.basemodels_mlp")
            cusModel = getattr(mod, self.backbone)
            self.network = cusModel(n_classes=self.output_dim, in_features=self.in_features, hidden_features=1024).to(self.device)
        else:
            mod = import_module("models.basemodels")
            cusModel = getattr(mod, self.backbone)
            self.network = cusModel(n_classes=self.output_dim, pretrained=self.pretrained).to(self.device)
    
    def _train(self, loader):
        """Train the model for one epoch - same as baseline"""
        self.network.train()
        auc, train_loss = standard_train(self.opt, self.network, self.optimizer, loader, self._criterion, self.wandb)
        
        print('Training epoch {}: AUC:{}'.format(self.epoch, auc))
        print('Training epoch {}: loss:{}'.format(self.epoch, train_loss))
        
        self.epoch += 1
    
    def calculate_predictive_entropy(self, probabilities):
        """
        Calculate predictive entropy for uncertainty measurement
        
        Args:
            probabilities: softmax probabilities from the model
            
        Returns:
            entropy: predictive entropy value
        """
        # Add small epsilon to avoid log(0)
        eps = 1e-8
        probabilities = torch.clamp(probabilities, eps, 1.0)
        
        # Calculate entropy: H = -sum(p_i * log(p_i))
        entropy = -torch.sum(probabilities * torch.log(probabilities), dim=-1)
        return entropy
    
    def calculate_confidence_score(self, probabilities):
        """
        Calculate confidence score as maximum probability
        
        Args:
            probabilities: softmax probabilities from the model
            
        Returns:
            confidence: maximum probability value
        """
        confidence, _ = torch.max(probabilities, dim=-1)
        return confidence
    
    def determine_majority_class(self, loader):
        """
        Determine the majority class from training data
        
        Args:
            loader: training data loader
            
        Returns:
            majority_class: index of the majority class
        """
        class_counts = {}
        
        for batch_idx, (data, target, sensitive, index) in enumerate(loader):
            if self.is_binary:
                # For binary classification, convert to class indices
                target_classes = (target > 0.5).long().squeeze()
            else:
                target_classes = target.long()
            
            for class_idx in target_classes:
                class_idx = class_idx.item()
                class_counts[class_idx] = class_counts.get(class_idx, 0) + 1
        
        # Find majority class
        majority_class = max(class_counts, key=class_counts.get)
        print(f"Determined majority class: {majority_class} with {class_counts[majority_class]} samples")
        print(f"Class distribution: {class_counts}")
        
        return majority_class
    
    def establish_thresholds(self, val_loader):
        """
        Establish uncertainty and confidence thresholds using validation data
        Following the reference code logic for threshold establishment
        
        Args:
            val_loader: validation data loader
        """
        self.network.eval()
        
        # Determine majority class from training data
        self.majority_class = self.determine_majority_class(self.train_loader)
        
        # Lists to store predictions and labels following reference pattern
        y_true = []
        y_pred = []
        prob = []
        label = []
        label1 = []  # Correctly predicted as class 1
        label0 = []  # Correctly predicted as class 0
        gt0 = []     # Ground truth class 0 samples
        
        print("Establishing CEbUTAI thresholds using reference logic...")
        
        with torch.no_grad():
            for batch_idx, (data, target, sensitive, index) in enumerate(val_loader):
                data = data.to(self.device)
                target = target.to(self.device)
                
                # Get model predictions
                output = self.network(data)
                
                # Handle case where network returns tuple (output, additional_info)
                if isinstance(output, tuple):
                    output = output[0]  # Take only the main output tensor
                
                if self.is_binary:
                    # For binary classification
                    probabilities = torch.sigmoid(output)
                    # Create two-class probability distribution
                    probs_2class = torch.cat([1 - probabilities, probabilities], dim=-1)
                    pred = (probabilities > 0.5).long().squeeze()
                else:
                    # For multi-class classification
                    probs_2class = F.softmax(output, dim=-1)
                    pred = torch.argmax(probs_2class, dim=1)
                    probabilities = probs_2class
                
                # Process each sample in the batch following reference logic
                for i in range(len(pred)):
                    # Extract sample information (using index as filename equivalent)
                    sample_id = f"sample_{index[i].item()}"
                    gt_label = target[i].item() if self.is_binary else target[i].long().item()
                    pred_label = pred[i].item()
                    
                    # Store ground truth label (equivalent to extracting from filename)
                    label.append(gt_label)
                    
                    # Create probability list for this sample
                    sample_probs = []
                    for j in range(2 if self.is_binary else probabilities.shape[-1]):
                        sample_probs.append(probs_2class[i, j].item())
                    
                    # Store sample data: [sample_id, probabilities]
                    temp = [sample_id, sample_probs]
                    
                    # Categorize samples following reference logic
                    sample_idx = i + (len(pred) * batch_idx)
                    
                    if label[sample_idx] == 0:  # Ground truth is class 0
                        gt0.append(temp)
                        if pred_label == 0:  # Correctly predicted as class 0
                            label0.append(temp)
                    elif label[sample_idx] == 1:  # Ground truth is class 1
                        if pred_label == 1:  # Correctly predicted as class 1
                            label1.append(temp)
                    
                    # Store predictions for overall metrics
                    y_true.append(gt_label)
                    y_pred.append(pred_label)
        
        # Calculate entropy following reference logic
        def entropy(L):
            templist = []
            for i in range(len(L)):
                e = 0
                for j in range(len(L[i][1])):
                    prob_val = float(L[i][1][j])
                    if prob_val > 0:  # Avoid log(0)
                        e += prob_val * np.log(prob_val)
                e = -float(e)
                templist.append([L[i][0], e])
            return templist
        
        # Calculate uncertainty following reference logic
        def unc(L):
            templist = []
            for i in range(len(L)):
                uncert = L[i][1] / np.log(0.5)
                u = -1 * uncert * 100
                templist.append([L[i][0], u])
            return templist
        
        # Calculate confidence following reference logic  
        def con(L):
            templist = []
            for i in range(len(L)):
                max_prob = max(L[i][1]) * 100
                templist.append([L[i][0], max_prob])
            return templist
        
        if len(label0) == 0:
            print("Warning: No correctly predicted class 0 samples found!")
            self.tau_unc = 0.5
            self.tau_conf = 50.0
        else:
            # Calculate entropy, uncertainty and confidence for correctly predicted class 0 samples
            label0_entropy = entropy(label0)
            label0_unc = unc(label0_entropy)  
            label0_con = con(label0)
            
            # Calculate average uncertainty and confidence following reference logic
            sumunc = 0
            count = 0
            for i in range(len(label0_unc)):
                sumunc += label0_unc[i][1]
                count += 1
            
            avgunc = sumunc / count if count > 0 else 0.5
            
            sumcon = 0
            count = 0
            for i in range(len(label0_con)):
                sumcon += label0_con[i][1]
                count += 1
                
            avgcon = sumcon / count if count > 0 else 50.0
            
            # Set thresholds based on averages (following reference approach)
            self.tau_unc = avgunc / 100.0  # Convert back to 0-1 range
            self.tau_conf = avgcon / 100.0  # Convert back to 0-1 range
            
            print(f"Avg unc: {avgunc}")
            print(f"Avg con: {avgcon}")
        
        print(f"CEbUTAI Thresholds established:")
        print(f"  Uncertainty threshold (τ_unc): {self.tau_unc:.4f}")
        print(f"  Confidence threshold (τ_conf): {self.tau_conf:.4f}")
        print(f"  Majority class: {self.majority_class}")
        print(f"  Total samples processed: {len(y_true)}")
        print(f"  Correctly predicted class 0 samples: {len(label0)}")
        print(f"  Correctly predicted class 1 samples: {len(label1)}")
        print(f"  Ground truth class 0 samples: {len(gt0)}")
    
    def cebutai_correction(self, output, apply_correction=True):
        """
        Apply CEbUTAI correction during inference
        
        Args:
            output: raw model output
            apply_correction: whether to apply the correction
            
        Returns:
            corrected_output: output after CEbUTAI correction
            correction_mask: boolean mask indicating which samples were corrected
        """
        if not apply_correction or self.tau_unc is None or self.tau_conf is None:
            return output, torch.zeros(output.shape[0], dtype=torch.bool)
        
        with torch.no_grad():
            if self.is_binary:
                # For binary classification
                probs = torch.sigmoid(output)
                probs_2class = torch.cat([1 - probs, probs], dim=-1)
                predicted_classes = (probs > 0.5).long().squeeze()
            else:
                # For multi-class classification
                probs_2class = F.softmax(output, dim=-1)
                _, predicted_classes = torch.max(probs_2class, 1)
            
            # Calculate uncertainty and confidence
            uncertainty = self.calculate_predictive_entropy(probs_2class)
            confidence = self.calculate_confidence_score(probs_2class)
            
            # Identify samples that need correction
            # Conditions: predicted as majority class, high uncertainty, low confidence
            majority_predictions = (predicted_classes == self.majority_class)
            high_uncertainty = (uncertainty > self.tau_unc)
            low_confidence = (confidence < self.tau_conf)
            
            correction_mask = majority_predictions & high_uncertainty & low_confidence
            
            corrected_output = output.clone()
            
            if correction_mask.sum() > 0:
                if self.is_binary:
                    # For binary: flip the prediction with bounded correction
                    correction_strength = self.correction_strength
                    original_probs = torch.sigmoid(corrected_output[correction_mask])
                    
                    # Debug: Print original values
                    print(f"CEbUTAI correction - original probs range: [{original_probs.min():.6f}, {original_probs.max():.6f}]")
                    
                    # Apply correction: move toward opposite class
                    corrected_probs = original_probs * (1 - correction_strength) + (1 - original_probs) * correction_strength
                    
                    # Ensure values are strictly within very safe bounds
                    corrected_probs = torch.clamp(corrected_probs, 0.02, 0.98)  # Even more conservative
                    
                    # Convert back to logits with maximum safety
                    corrected_logits = torch.logit(corrected_probs)
                    corrected_logits = torch.clamp(corrected_logits, -4.0, 4.0)  # More conservative logit bounds
                    
                    # Verify the logits produce valid probabilities
                    verify_probs = torch.sigmoid(corrected_logits)
                    if torch.any(verify_probs <= 0) or torch.any(verify_probs >= 1):
                        print("ERROR: Corrected logits still produce invalid probabilities!")
                        # Emergency fallback: use very mild correction
                        corrected_logits = corrected_output[correction_mask] * 0.9  # Just scale down slightly
                        corrected_logits = torch.clamp(corrected_logits, -3.0, 3.0)
                    
                    corrected_output[correction_mask] = corrected_logits
                    
                    # Debug: Print corrected values
                    final_probs = torch.sigmoid(corrected_output[correction_mask])
                    print(f"CEbUTAI correction - final probs range: [{final_probs.min():.6f}, {final_probs.max():.6f}]")
                else:
                    # For multi-class: assign to second highest probability class
                    _, second_highest_indices = torch.topk(probs_2class[correction_mask], 2, dim=-1)
                    second_highest_class = second_highest_indices[:, 1]
                    
                    # Create one-hot encoding for second highest class
                    corrected_probs = torch.zeros_like(probs_2class[correction_mask])
                    corrected_probs.scatter_(1, second_highest_class.unsqueeze(1), 1.0)
                    
                    # Convert back to logits
                    corrected_probs = torch.clamp(corrected_probs, 1e-8, 1.0)
                    corrected_output[correction_mask] = torch.log(corrected_probs + 1e-8)
        
        return corrected_output, correction_mask
    
    def _test(self, loader, apply_cebutai=True):
        """
        Test the model with CEbUTAI correction
        
        Args:
            loader: test data loader
            apply_cebutai: whether to apply CEbUTAI correction
        """
        self.network.eval()
        
        # Establish thresholds if not already done
        if self.tau_unc is None or self.tau_conf is None:
            self.establish_thresholds(self.val_loader)
        
        all_outputs = []
        all_targets = []
        all_sensitives = []
        all_indices = []
        all_corrections = []
        
        total_corrections = 0
        total_samples = 0
        
        print(f"Testing with CEbUTAI correction: {'Enabled' if apply_cebutai else 'Disabled'}")
        
        with torch.no_grad():
            for batch_idx, (data, target, sensitive, index) in enumerate(loader):
                data = data.to(self.device)
                target = target.to(self.device)
                
                # Get model predictions
                output = self.network(data)
                
                # Handle case where network returns tuple (output, additional_info)
                if isinstance(output, tuple):
                    output = output[0]  # Take only the main output tensor
                
                # Apply CEbUTAI correction
                corrected_output, correction_mask = self.cebutai_correction(output, apply_correction=apply_cebutai)
                
                # Comprehensive safety validation after correction
                corrected_output = torch.clamp(corrected_output, -4.0, 4.0)  # Conservative logit bounds
                
                # Verify probabilities are valid
                corrected_probs_check = torch.sigmoid(corrected_output)
                
                # Check for any invalid values
                invalid_mask = (corrected_probs_check <= 0) | (corrected_probs_check >= 1) | torch.isnan(corrected_probs_check) | torch.isinf(corrected_probs_check)
                if torch.any(invalid_mask):
                    print(f"CRITICAL: Invalid probabilities in batch {batch_idx}: {invalid_mask.sum().item()} samples")
                    print(f"  Invalid logits range: [{corrected_output[invalid_mask].min().item():.6f}, {corrected_output[invalid_mask].max().item():.6f}]")
                    print(f"  Invalid probs range: [{corrected_probs_check[invalid_mask].min().item():.6f}, {corrected_probs_check[invalid_mask].max().item():.6f}]")
                    
                    # Emergency correction: replace invalid values with original output (no correction)
                    corrected_output[invalid_mask] = output[invalid_mask]
                    corrected_output = torch.clamp(corrected_output, -3.0, 3.0)  # Final safety clamp
                
                # Track corrections
                corrections_in_batch = correction_mask.sum().item()
                total_corrections += corrections_in_batch
                total_samples += data.shape[0]
                
                all_outputs.append(corrected_output.cpu())
                all_targets.append(target.cpu())
                all_sensitives.append(sensitive.cpu())
                all_indices.append(index.cpu())
                all_corrections.extend(correction_mask.cpu().numpy())
        
        # Concatenate all results
        tol_output = torch.cat(all_outputs, dim=0)
        tol_target = torch.cat(all_targets, dim=0)
        tol_sensitive = torch.cat(all_sensitives, dim=0)
        tol_index = torch.cat(all_indices, dim=0)
        
        correction_rate = total_corrections / total_samples if total_samples > 0 else 0
        print(f"CEbUTAI correction applied to {total_corrections}/{total_samples} samples ({correction_rate:.2%})")
        
        # Convert tensors to numpy arrays and ensure proper shapes
        output_np = tol_output.cpu().numpy()
        target_np = tol_target.cpu().numpy()
        sensitive_np = tol_sensitive.cpu().numpy()
        index_np = tol_index.cpu().numpy()
        
        # CRITICAL: Convert logits to probabilities for evaluation
        # The evaluation functions expect probabilities, not logits
        output_probs = 1 / (1 + np.exp(-output_np))  # Manual sigmoid to avoid torch dependency
        
        # Ensure arrays are 1D by squeezing extra dimensions
        if output_probs.ndim > 1:
            output_probs = output_probs.squeeze()
        if target_np.ndim > 1:
            target_np = target_np.squeeze()
        if sensitive_np.ndim > 1:
            sensitive_np = sensitive_np.squeeze()
        if index_np.ndim > 1:
            index_np = index_np.squeeze()
        
        # Final safety check: verify all values are valid before passing to calculate_metrics
        print(f"Final validation before calculate_metrics:")
        print(f"  Logit range: [{output_np.min():.6f}, {output_np.max():.6f}]")
        print(f"  Probability range: [{output_probs.min():.6f}, {output_probs.max():.6f}]")
        print(f"  Target range: [{target_np.min():.6f}, {target_np.max():.6f}]")
        
        # Find and fix any problematic probability values
        invalid_mask = (output_probs <= 0) | (output_probs >= 1) | np.isnan(output_probs) | np.isinf(output_probs)
        if np.any(invalid_mask):
            print(f"  WARNING: Found {invalid_mask.sum()} invalid probability values!")
            print(f"  Invalid probabilities: {output_probs[invalid_mask]}")
            
            # Force correction: clamp probabilities to safe range
            output_probs = np.clip(output_probs, 0.001, 0.999)  # Very conservative bounds
            print(f"  After correction - Probability range: [{output_probs.min():.6f}, {output_probs.max():.6f}]")
        
        # Calculate metrics using probabilities
        log_dict, t_predictions, pred_df = calculate_metrics(
            output_probs, target_np, sensitive_np, index_np, self.sens_classes
        )
        
        # Add CEbUTAI specific metrics
        log_dict['CEbUTAI_correction_rate'] = correction_rate
        log_dict['CEbUTAI_total_corrections'] = total_corrections
        log_dict['CEbUTAI_tau_unc'] = self.tau_unc if self.tau_unc is not None else 0
        log_dict['CEbUTAI_tau_conf'] = self.tau_conf if self.tau_conf is not None else 0
        
        # Add correction information to predictions dataframe
        pred_df['cebutai_corrected'] = all_corrections
        
        # Add prefix for test results
        from utils import basics
        log_dict = basics.add_dict_prefix(log_dict, 'Test ')
        
        return log_dict
    
    def train(self, epoch):
        """Override train method to establish thresholds after training"""
        # First do regular training
        result = super().train(epoch)
        
        # After training is complete, establish thresholds
        if hasattr(self, 'best_log_dict') and self.tau_unc is None:
            print("Training completed. Establishing CEbUTAI thresholds...")
            self.establish_thresholds(self.val_loader)
        
        return result
    
    def establish_thresholds_balanced_validation(self, val_loader):
        """
        CRITICAL: Use balanced validation set as specified in CEbUTAI paper
        Current implementation uses all validation data - this needs to be balanced
        """
        self.network.eval()
        
        # Create balanced validation subset
        balanced_samples = self.create_balanced_validation_subset(val_loader)
        
        uncertainties = []
        confidences = []
        
        print("Establishing CEbUTAI thresholds using balanced validation set...")
        
        with torch.no_grad():
            for batch_idx, (data, target, sensitive, index) in enumerate(balanced_samples):
                data = data.to(self.device)
                target = target.to(self.device)
                
                # Get model predictions
                output = self.network(data)
                
                if self.is_binary:
                    # For binary classification, convert to probabilities
                    probs = torch.sigmoid(output)
                    # Create two-class probability distribution
                    probs_2class = torch.cat([1 - probs, probs], dim=-1)
                    predicted_classes = (probs > 0.5).long().squeeze()
                else:
                    probs_2class = F.softmax(output, dim=-1)
                    _, predicted_classes = torch.max(probs_2class, 1)
                
                # Filter samples predicted as majority class
                majority_mask = (predicted_classes == self.majority_class)
                
                if majority_mask.sum() > 0:
                    majority_probs = probs_2class[majority_mask]
                    
                    # Calculate metrics for majority class predictions
                    entropy = self.calculate_predictive_entropy(majority_probs)
                    confidence = self.calculate_confidence_score(majority_probs)
                    
                    uncertainties.extend(entropy.cpu().numpy())
                    confidences.extend(confidence.cpu().numpy())
        
        if len(uncertainties) == 0:
            print("Warning: No majority class predictions found in balanced validation set!")
            self.tau_unc = 0.5
            self.tau_conf = 0.5
        else:
            # Calculate threshold values as averages
            self.tau_unc = np.mean(uncertainties)
            self.tau_conf = np.mean(confidences)
        
        print(f"CEbUTAI Thresholds established using balanced validation set:")
        print(f"  Uncertainty threshold (τ_unc): {self.tau_unc:.4f}")
        print(f"  Confidence threshold (τ_conf): {self.tau_conf:.4f}")
        print(f"  Majority class: {self.majority_class}")
    
    def create_balanced_validation_subset(self, val_loader):
        """
        Create balanced validation subset for threshold establishment
        This is crucial for CEbUTAI's effectiveness
        """
        class_samples = {}
        
        # Collect samples by class
        for batch_idx, (data, target, sensitive, index) in enumerate(val_loader):
            if self.is_binary:
                target_classes = (target > 0.5).long().squeeze()
            else:
                target_classes = target.long()
            
            for i, class_idx in enumerate(target_classes):
                class_idx = class_idx.item()
                if class_idx not in class_samples:
                    class_samples[class_idx] = []
                class_samples[class_idx].append((data[i], target[i], sensitive[i], index[i]))
        
        # Balance the samples
        min_samples = min(len(samples) for samples in class_samples.values())
        balanced_data = []
        
        for class_idx, samples in class_samples.items():
            balanced_data.extend(samples[:min_samples])
        
        return balanced_data
    
    def record_val(self):
        """
        Override to support MEDFAIR's model selection strategies
        Must return validation predictions for DTO, Pareto, and Overall AUC selection
        """
        self.network.eval()
        
        # Establish thresholds first if not already done
        if self.tau_unc is None or self.tau_conf is None:
            self.establish_thresholds(self.val_loader)
        
        # Create and return prediction dataframe for model selection
        return self.create_prediction_dataframe()
    
    def create_prediction_dataframe(self):
        """Create prediction dataframe compatible with MEDFAIR evaluation"""
        self.network.eval()
        
        predictions = []
        with torch.no_grad():
            for batch_idx, (data, target, sensitive, index) in enumerate(self.val_loader):
                data = data.to(self.device)
                output = self.network(data)
                
                # Handle case where network returns tuple (output, additional_info)
                if isinstance(output, tuple):
                    output = output[0]  # Take only the main output tensor
                
                # Apply CEbUTAI correction
                corrected_output, _ = self.cebutai_correction(output, apply_correction=True)
                
                # Safety clamp: ensure corrected output produces valid probabilities
                corrected_output = torch.clamp(corrected_output, -5, 5)
                
                # Additional safety check for valid probabilities
                corrected_probs_check = torch.sigmoid(corrected_output)
                if torch.any(corrected_probs_check < 0) or torch.any(corrected_probs_check > 1):
                    corrected_probs_check = torch.clamp(corrected_probs_check, 0.01, 0.99)
                    corrected_output = torch.logit(corrected_probs_check)
                    corrected_output = torch.clamp(corrected_output, -5, 5)
                
                batch_preds = {
                    'predictions': corrected_output.cpu().numpy(),
                    'targets': target.cpu().numpy(),
                    'sensitive': sensitive.cpu().numpy(),
                    'indices': index.cpu().numpy()
                }
                predictions.append(batch_preds)
        
        # Combine all batches
        all_preds_logits = np.concatenate([p['predictions'] for p in predictions])
        all_targets = np.concatenate([p['targets'] for p in predictions])
        all_sensitive = np.concatenate([p['sensitive'] for p in predictions])
        all_indices = np.concatenate([p['indices'] for p in predictions])
        
        # Convert logits to probabilities for prediction dataframe
        all_preds = 1 / (1 + np.exp(-all_preds_logits))  # Manual sigmoid
        
        # Ensure all arrays are 1D
        all_preds = all_preds.flatten() if all_preds.ndim > 1 else all_preds
        all_targets = all_targets.flatten() if all_targets.ndim > 1 else all_targets
        all_sensitive = all_sensitive.flatten() if all_sensitive.ndim > 1 else all_sensitive
        all_indices = all_indices.flatten() if all_indices.ndim > 1 else all_indices
        
        # Safety clamp probabilities
        all_preds = np.clip(all_preds, 0.001, 0.999)
        
        # Create dataframe
        pred_df = pd.DataFrame({
            'predictions': all_preds,
            'targets': all_targets,
            'sensitive': all_sensitive,
            'indices': all_indices
        })
        
        return pred_df
    
    def evaluate_fairness_metrics(self, predictions, targets, sensitive_attrs):
        """
        Evaluate using MEDFAIR's dual-metric approach:
        1. Utility metrics (Overall AUC, Sensitivity)
        2. Group fairness (AUC Gap, Min-AUC)
        """
        from utils.evaluation import calculate_fairness_metrics
        
        # Calculate subgroup performance
        fairness_results = {}
        
        for group_idx in range(self.sens_classes):
            group_mask = (sensitive_attrs == group_idx)
            if group_mask.sum() > 0:
                group_preds = predictions[group_mask]
                group_targets = targets[group_mask]
                
                # Calculate group-specific metrics
                group_metrics = calculate_fairness_metrics(group_preds, group_targets)
                fairness_results[f'group_{group_idx}'] = group_metrics
        
        # Calculate overall fairness metrics
        fairness_results['auc_gap'] = self.calculate_auc_gap(fairness_results)
        fairness_results['min_auc'] = self.calculate_min_auc(fairness_results)
        
        return fairness_results
    
    def calculate_auc_gap(self, fairness_results):
        """Calculate AUC gap between groups"""
        aucs = []
        for key, metrics in fairness_results.items():
            if key.startswith('group_') and 'auc' in metrics:
                aucs.append(metrics['auc'])
        
        if len(aucs) >= 2:
            return max(aucs) - min(aucs)
        return 0.0
    
    def calculate_min_auc(self, fairness_results):
        """Calculate minimum AUC across groups"""
        aucs = []
        for key, metrics in fairness_results.items():
            if key.startswith('group_') and 'auc' in metrics:
                aucs.append(metrics['auc'])
        
        return min(aucs) if aucs else 0.0