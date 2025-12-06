from . import engine_segmentation_3d
from . import engine_segmentation_2d
from . import engine_classification

def get_trainer(task_type: str):
    """
    Return (train_fn, val_fn) based on task_type.
    """
    if task_type == "3d_segmentation":
        return engine_segmentation_3d.train_one_epoch, engine_segmentation_3d.validate_one_epoch
    elif task_type == "2d_segmentation":
        return engine_segmentation_2d.train_one_epoch, engine_segmentation_2d.validate_one_epoch
    elif task_type == "classification":
        return engine_classification.train_one_epoch, engine_classification.validate_one_epoch
    else:
        raise ValueError(f"Unknown task: {task_type}")
