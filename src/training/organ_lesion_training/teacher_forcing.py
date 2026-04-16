"""
Teacher forcing scheduler for gradual transition from GT to predicted ROIs.
"""

from typing import Literal


class TeacherForcingScheduler:
    """
    Manages the ratio of GT vs predicted ROIs during training.

    Gradually transitions from using ground truth organ masks (100%)
    to using predicted organ masks (20% GT, 80% predicted).

    Schedule:
    - Epochs 0 to ⅓: 100% GT ROIs (warm start)
    - Epochs ⅓ to ⅔: Linear decay from 100% to final ratio
    - Epochs ⅔ to end: Final ratio (default 20% GT)
    """

    def __init__(
        self,
        num_epochs: int,
        start_ratio: float = 1.0,
        end_ratio: float = 0.2,
        mode: Literal["linear", "step", "exponential"] = "step",
    ):
        """
        Args:
            num_epochs: Total number of training epochs
            start_ratio: Initial GT ratio (default 1.0 = 100% GT)
            end_ratio: Final GT ratio (default 0.2 = 20% GT, 80% predicted)
            mode: Schedule mode
                - "step": 100% → 50% → 20% in three phases
                - "linear": Linear decay from start to end
                - "exponential": Exponential decay
        """
        self.num_epochs = num_epochs
        self.start_ratio = start_ratio
        self.end_ratio = end_ratio
        self.mode = mode

        # Phase boundaries (for step mode)
        self.phase1_end = num_epochs // 3
        self.phase2_end = 2 * num_epochs // 3

    def get_ratio(self, epoch: int) -> float:
        """
        Get the GT ratio for the current epoch.

        Args:
            epoch: Current epoch (0-indexed)

        Returns:
            gt_ratio: Probability of using GT organ mask [0.0, 1.0]
        """
        if self.mode == "step":
            return self._step_schedule(epoch)
        elif self.mode == "linear":
            return self._linear_schedule(epoch)
        elif self.mode == "exponential":
            return self._exponential_schedule(epoch)
        else:
            raise ValueError(f"Unknown schedule mode: {self.mode}")

    def _step_schedule(self, epoch: int) -> float:
        """
        Step schedule with three phases.

        Phase 1 (0 to ⅓): 100% GT
        Phase 2 (⅓ to ⅔): 50% GT
        Phase 3 (⅔ to end): 20% GT (configurable via end_ratio)
        """
        if epoch < self.phase1_end:
            return self.start_ratio  # 100% GT
        elif epoch < self.phase2_end:
            return 0.5  # 50% GT
        else:
            return self.end_ratio  # 20% GT

    def _linear_schedule(self, epoch: int) -> float:
        """
        Linear decay from start_ratio to end_ratio.

        Phase 1 (0 to ⅓): 100% GT (warm start)
        Phase 2 (⅓ to end): Linear decay to end_ratio
        """
        if epoch < self.phase1_end:
            return self.start_ratio

        # Linear decay after phase 1
        progress = (epoch - self.phase1_end) / (self.num_epochs - self.phase1_end)
        ratio = self.start_ratio - progress * (self.start_ratio - self.end_ratio)
        return max(self.end_ratio, ratio)

    def _exponential_schedule(self, epoch: int) -> float:
        """
        Exponential decay from start_ratio to end_ratio.

        Phase 1 (0 to ⅓): 100% GT (warm start)
        Phase 2 (⅓ to end): Exponential decay to end_ratio
        """
        if epoch < self.phase1_end:
            return self.start_ratio

        # Exponential decay after phase 1
        progress = (epoch - self.phase1_end) / (self.num_epochs - self.phase1_end)
        # ratio = start * exp(-k * progress)
        # At progress=1, ratio = end_ratio
        # end_ratio = start * exp(-k) => k = -log(end_ratio / start)
        import math
        k = -math.log(self.end_ratio / self.start_ratio)
        ratio = self.start_ratio * math.exp(-k * progress)
        return max(self.end_ratio, ratio)

    def print_schedule(self):
        """Print the schedule for visualization."""
        print(f"\nTeacher Forcing Schedule ({self.mode} mode):")
        print(f"{'='*60}")
        print(f"{'Epoch':<10} {'GT Ratio':<15} {'Phase':<20}")
        print(f"{'-'*60}")

        milestones = [0, self.phase1_end - 1, self.phase1_end,
                     self.phase2_end - 1, self.phase2_end, self.num_epochs - 1]

        for epoch in milestones:
            if epoch >= self.num_epochs:
                continue
            ratio = self.get_ratio(epoch)

            if epoch < self.phase1_end:
                phase = "Phase 1 (Warm start)"
            elif epoch < self.phase2_end:
                phase = "Phase 2 (Transition)"
            else:
                phase = "Phase 3 (Realistic)"

            print(f"{epoch:<10} {ratio:.1%}{'':>10} {phase:<20}")

        print(f"{'='*60}\n")
