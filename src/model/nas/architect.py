"""
Architect class for architecture parameter optimization in NAS.

This module implements the bi-level optimization strategy for Neural Architecture Search,
where architecture parameters (alphas) are updated on the validation set while network
weights are updated on the training set.

Based on DARTS (Differentiable Architecture Search):
Liu, H., Simonyan, K., & Yang, Y. (2018). DARTS: Differentiable Architecture Search.
arXiv preprint arXiv:1806.09055.
"""

import torch
import torch.nn as nn


class Architect:
    """
    Manages architecture parameter (alpha) optimization for NAS.

    In Neural Architecture Search, we have two types of parameters:
    1. Network weights (w): Updated on training set
    2. Architecture parameters (α): Updated on validation set

    This class handles the optimization of architecture parameters using a separate
    optimizer, implementing bi-level optimization:

    min_α  L_val(w*(α), α)
    s.t.   w*(α) = argmin_w L_train(w, α)

    Where:
    - L_val: Validation loss (segmentation + FLOPs regularization using log-ratio)
    - L_train: Training loss
    - w: Network weights
    - α: Architecture parameters (alphas in MixedOp)

    FLOPs Regularization:
    Uses log-ratio penalty: lambda * log(FLOPs / baseline_flops)
    - Baseline: 1 GigaFLOP (fixed reference for all architectures)
    - Relative penalty encourages efficiency without collapsing to tiny models
    - Gradient magnitude is normalized (1/FLOPs coefficient)

    The optimization is done in an alternating fashion (per epoch):
    1. First, update w on training set (handled by main training loop)
    2. Then, update α on validation set (handled by this class)

    Args:
        model (nn.Module): The NAS supernet containing MixedOp modules
        arch_lr (float): Learning rate for architecture parameters. Default: 3e-4
        arch_weight_decay (float): Weight decay for architecture parameters. Default: 1e-3

    Example:
        >>> supernet = NasSearchSuperUnet3D(...)
        >>> architect = Architect(supernet, arch_lr=3e-4)
        >>>
        >>> # In training loop:
        >>> for train_batch, val_batch in zip(train_loader, val_loader):
        >>>     # Step 1: Update network weights on training set
        >>>     weight_optimizer.zero_grad()
        >>>     loss = compute_loss(supernet(train_batch), train_batch)
        >>>     loss.backward()
        >>>     weight_optimizer.step()
        >>>
        >>>     # Step 2: Update architecture parameters on validation set
        >>>     architect.step(val_batch, tau=temperature, lambda_flops=0.01)
    """

    def __init__(
        self,
        model: nn.Module,
        arch_lr: float = 3e-4,
        arch_weight_decay: float = 1e-3,
    ):
        """
        Initialize the Architect for architecture parameter optimization.

        Args:
            model: The NAS supernet with architecture parameters (alphas)
            arch_lr: Learning rate for architecture parameters
            arch_weight_decay: L2 regularization for architecture parameters
        """
        self.model = model

        # Collect all architecture parameters (alphas) from the model
        if not hasattr(model, 'arch_parameters'):
            raise ValueError(
                "Model has no architecture parameters. "
                "Ensure the model contains MixedOp modules with learnable alphas."
            )

        self.alphas = list(model.arch_parameters())

        if not self.alphas:
            raise ValueError(
                "Model has no architecture parameters. "
                "Ensure the model contains MixedOp modules with learnable alphas."
            )

        # Create optimizer for architecture parameters
        # Using Adam as it typically works well for architecture search
        self.optimizer = torch.optim.Adam(
            self.alphas,
            lr=arch_lr,
            betas=(0.5, 0.999),  # Following DARTS paper
            weight_decay=arch_weight_decay,
        )

        # Baseline FLOPs for log-ratio penalty (fixed at 1 GigaFLOP)
        # This provides a stable reference point for all architectures
        self.baseline_flops_giga = 1.0  # 1 GigaFLOP

    def step(
        self,
        input1: torch.Tensor,
        target: torch.Tensor,
        criterion: nn.Module,
        tau: float = 1.0,
        lambda_flops: float = 0.0,
    ) -> dict[str, float]:
        """
        Perform one optimization step on architecture parameters.

        This updates the architecture parameters (alphas) based on the validation loss.
        The loss includes both task-specific loss (e.g., segmentation) and
        computational cost (FLOPs) regularization using log-ratio penalty.

        Log-ratio penalty formulation:
            penalty = lambda_flops * log(FLOPs / baseline_flops)

        This encourages architectures to match the baseline efficiency:
            - penalty > 0: Architecture is MORE expensive than baseline (penalized)
            - penalty = 0: Architecture MATCHES baseline (equilibrium)
            - penalty < 0: Architecture is MORE efficient than baseline (rewarded)

        Args:
            input1: Input tensor (B, C, D, H, W)
            target: Target tensor for supervision
            criterion: Loss function (e.g., hybrid Dice + CrossEntropy)
            tau: Temperature for Gumbel-Softmax sampling
            lambda_flops: Weight for FLOPs regularization term

        Returns:
            dict with loss components:
                - 'total': Total loss (segmentation + lambda_flops * log(flops/baseline))
                - 'seg_loss': Segmentation loss
                - 'flops': Expected FLOPs (in GigaFLOPs)
                - 'flops_loss': FLOPs regularization term (can be negative)

        Example:
            >>> metrics = architect.step(
            ...     input1=val_images,
            ...     target=val_labels,
            ...     criterion=hybrid_loss,
            ...     tau=0.8,
            ...     lambda_flops=0.01
            ... )
            >>> print(f"Alpha update - Loss: {metrics['total']:.4f}, FLOPs: {metrics['flops']:.2f} GFLOPs")
        """
        self.optimizer.zero_grad()

        # Forward pass through supernet with current architecture
        logits = self.model(input1, tau=tau)

        # Compute task-specific loss (e.g., segmentation loss)
        seg_loss = criterion(logits, target)

        # Compute expected FLOPs for the current architecture
        # NOTE: FLOPs calculation is SKIPPED when lambda_flops=0 (warmup phase)
        #       This is intentional to save computation during early training.
        #       Result: flops_giga=0.0 displayed in logs during warmup.
        flops_giga = seg_loss.new_tensor(0.0)
        flops_loss = seg_loss.new_tensor(0.0)
        if lambda_flops > 0:
            # Calculate expected FLOPs based on architecture probabilities
            flops = self.model.expected_flops(input1.shape)
            # Normalize to GigaFLOPs for numerical stability
            flops_giga = flops / 1e9

            # Log-ratio penalty (relative to baseline)
            # Formulation: log(FLOPs / baseline) encourages efficiency relative to target
            # - Penalty > 0: Architecture is more expensive than baseline
            # - Penalty = 0: Architecture matches baseline (equilibrium)
            # - Penalty < 0: Architecture is more efficient than baseline (rewarded)
            eps = 1e-6  # Numerical stability
            flops_ratio = (flops_giga + eps) / (self.baseline_flops_giga + eps)
            flops_penalty = torch.log(flops_ratio)
            flops_loss = lambda_flops * flops_penalty

            total_loss = seg_loss + flops_loss
        else:
            # During warmup (lambda_flops=0): only use segmentation loss
            total_loss = seg_loss

        # Backward pass - compute gradients w.r.t. architecture parameters
        total_loss.backward()

        # Update architecture parameters
        self.optimizer.step()

        # Return metrics for logging
        return {
            'total': total_loss.item(),
            'seg_loss': seg_loss.item(),
            'flops': flops_giga.item(),
            'flops_loss': flops_loss.item() if lambda_flops > 0 else 0.0,
        }

    def get_learning_rate(self) -> float:
        """Get current learning rate for architecture parameters."""
        return self.optimizer.param_groups[0]['lr']

    def set_learning_rate(self, lr: float) -> None:
        """
        Set learning rate for architecture parameters.

        Useful for implementing learning rate schedules during architecture search.

        Args:
            lr: New learning rate
        """
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def state_dict(self) -> dict:
        """
        Get state dict for checkpointing.

        Returns:
            Dictionary containing optimizer state
        """
        return {
            'optimizer': self.optimizer.state_dict(),
        }

    def load_state_dict(self, state_dict: dict) -> None:
        """
        Load state dict from checkpoint.

        Args:
            state_dict: Dictionary containing optimizer state
        """
        self.optimizer.load_state_dict(state_dict['optimizer'])

    def get_num_arch_params(self) -> int:
        """
        Get total number of architecture parameters.

        Returns:
            Total number of alpha parameters across all MixedOps
        """
        return sum(p.numel() for p in self.alphas)

    def print_alphas(self, mode: str = "softmax") -> None:
        """
        Print current architecture parameter values.

        Useful for monitoring which operations are being selected during search.

        Args:
            mode: How to display alphas. Options:
                - "raw": Raw alpha values
                - "softmax": After softmax (probabilities)
                - "gumbel": After Gumbel-Softmax with hard=True
        """
        print(f"\n{'='*60}")
        print(f"Architecture Parameters (mode={mode})")
        print(f"{'='*60}")

        for i, alpha in enumerate(self.alphas):
            if mode == "raw":
                values = alpha.data
            elif mode == "softmax":
                values = torch.softmax(alpha.data, dim=0)
            elif mode == "gumbel":
                values = torch.nn.functional.gumbel_softmax(alpha.data, tau=1.0, hard=True)
            else:
                raise ValueError(f"Unknown mode: {mode}")

            print(f"Alpha {i:2d}: {values.cpu().numpy()}")
        print(f"{'='*60}\n")
