import os
import logging

def get_logger(cfg, log_dir: str) -> logging.Logger:
    """
    Initialize a logger that writes to both console and file.

    Args:
        cfg: Config object (expects cfg.exp_name)
        log_dir: Directory to save log file

    Returns:
        logging.Logger
    """
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(cfg.exp_name)
    logger.setLevel(logging.INFO)
    
    # Avoid adding multiple handlers
    if not logger.handlers:
        # Console handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        formatter = logging.Formatter("[%(asctime)s] %(message)s", "%Y-%m-%d %H:%M:%S")
        ch.setFormatter(formatter)
        # In Python < 3.7 StreamHandler doesn't accept encoding directly, 
        # but we can wrap sys.stdout if needed. However, usually setting env var is better.
        # For FileHandler it is supported.
        logger.addHandler(ch)

        # File handler
        log_path = os.path.join(log_dir, f"{cfg.exp_name}.log")
        fh = logging.FileHandler(log_path, encoding="utf-8") # Force UTF-8 for file
        fh.setLevel(logging.INFO)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger
