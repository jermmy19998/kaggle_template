import logging
from typing import Optional

class EarlyStopping:
    """
    Early stopping to terminate training if validation score does not improve.

    Args:
        patience (int): Number of epochs to wait before stopping
        delta (float): Minimum change to qualify as improvement
        logger (logging.Logger): Optional logger
        metric (str): Name of monitored metric
    """
    def __init__(self, patience: int = 10, delta: float = 0.0, logger: Optional[logging.Logger] = None, metric: str = "score"):
        self.patience = patience
        self.delta = delta
        self.logger = logger
        self.metric = metric

        self.best_score = -float("inf")
        self.counter = 0
        self.early_stop = False

    def __call__(self, score: float, epoch: int):
        if score > self.best_score + self.delta:
            self.best_score = score
            self.counter = 0
            if self.logger:
                self.logger.info(f"📈 Improvement detected at epoch {epoch}: {self.metric}={score:.5f}")
        else:
            self.counter += 1
            if self.logger:
                self.logger.info(f"⏳ No improvement at epoch {epoch}. Counter={self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
                if self.logger:
                    self.logger.info(f"🛑 Early stopping triggered at epoch {epoch}")
