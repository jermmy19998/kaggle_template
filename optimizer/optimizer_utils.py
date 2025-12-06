import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler

def get_optimizer(args, model):
    """
    Create optimizer based on config.
    """
    opt_name = args.optimizer.name
    lr = args.optimizer.lr
    weight_decay = args.optimizer.weight_decay
    
    # Dynamically get optimizer class from torch.optim
    if hasattr(optim, opt_name):
        OptClass = getattr(optim, opt_name)
        return OptClass(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {opt_name}")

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
