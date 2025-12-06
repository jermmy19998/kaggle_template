import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler

def get_scheduler(args, optimizer):
    """
    Create scheduler based on config.
    """
    sched_name = args.scheduler.name
    
    if hasattr(lr_scheduler, sched_name):
        SchedClass = getattr(lr_scheduler, sched_name)
        # Extract relevant args from config, excluding 'name'
        # This is a bit tricky as different schedulers have different args.
        # For CosineAnnealingLR, we need T_max.
        
        kwargs = {}
        if sched_name == "CosineAnnealingLR":
            kwargs["T_max"] = args.scheduler.T_max
        
        # Add other schedulers handling here if needed
        
        return SchedClass(optimizer, **kwargs)
    else:
        raise ValueError(f"Unknown scheduler: {sched_name}")