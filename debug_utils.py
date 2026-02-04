import logging
import os
from typing import Dict, List, Tuple, Any, Optional
from enum import Enum, auto
from dataclasses import dataclass

def ensure_results_dir():
    """Create a results directory if it doesn't exist."""
    results_dir = "simulation_results"
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    return results_dir

# Debug Configuration Classes
class DebugLevel(Enum):
    NONE = 0
    BASIC = auto()
    DETAILED = auto()
    FULL = auto()

class DebugCategory(Enum):
    PROPOSALS = auto()
    RESOURCE_ALLOCATION = auto()
    UAV_STATES = auto()
    TASK_PROCESSING = auto()

    UTILITIES = auto()
    METRICS = auto()
    PERFORMANCE = auto()
    ALL = auto()
    ACCEPTANCE_PROCESS = auto()

@dataclass
class DebugConfig:
    level: DebugLevel = DebugLevel.NONE
    categories: List[DebugCategory] = None
    log_to_file: bool = False
    log_file: str = "simulation_debug.log"
    print_to_console: bool = True

class DebugManager:
    def __init__(self, config: DebugConfig):
        self.config = config
        self._setup_logging()
        
    def _setup_logging(self):
        handlers = []
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        if self.config.print_to_console:
            console_handler = logging.StreamHandler()
            console_handler.setFormatter(formatter)
            handlers.append(console_handler)
            
        if self.config.log_to_file:
            results_dir = ensure_results_dir()
            log_path = os.path.join(results_dir, self.config.log_file)
            file_handler = logging.FileHandler(log_path)
            file_handler.setFormatter(formatter)
            handlers.append(file_handler)
            
        self.logger = logging.getLogger('SimulationDebug')
        self.logger.setLevel(logging.DEBUG)
        
        for handler in handlers:
            self.logger.addHandler(handler)

    def should_debug(self, category: DebugCategory) -> bool:
        if self.config.level == DebugLevel.NONE:
            return False
        if DebugCategory.ALL in self.config.categories:
            return True
        return category in self.config.categories

    def log_proposal(self, time_step: int, gd_id: int, proposal: Dict[str, Any]):
        if not self.should_debug(DebugCategory.PROPOSALS):
            return
            
        self.logger.debug(
            f"\nTime Step {time_step} - GD {gd_id} Proposal:"
            f"\n  Selected UAV: {proposal['uav'].id}"
            f"\n  Task Size: {proposal['task_size']} bits"
            f"\n  Compute Cycles: {proposal['compute_cycles']}"
    
            f"\n  Channel Gain: {proposal['channel_gain']:.2e}"
        )

    def log_task_processing(self, time_step: int, gd_id: int, uav_id: int,
                           t_local: float, t_comm: float, t_compute: float, 
                           channel_rate: float, time_saved: float, sensing_possible: bool):
        if not self.should_debug(DebugCategory.TASK_PROCESSING):
            return
            
        self.logger.debug(
            f"\nTime Step {time_step} - GD {gd_id} -> UAV {uav_id} Processing:"
            f"\n  Local Processing Time: {t_local:.4f}s"
            f"\n  Communication Time: {t_comm:.4f}s"
            f"\n  UAV Computing Time: {t_compute:.4f}s"
            f"\n  Channel Rate: {channel_rate:.2e} bps"
            f"\n  Time Saved: {time_saved:.4f}s"
    
            f"\n  Offloading {'Beneficial' if time_saved > 0 else 'Not Beneficial'}"
        )



    def log_resource_allocation(self, time_step: int, uav_id: int,
                              num_proposals: int, accepted_proposals: int,
                              allocated_bandwidth: float, allocated_cpu: float):
        if not self.should_debug(DebugCategory.RESOURCE_ALLOCATION):
            return
            
        self.logger.debug(
            f"\nTime Step {time_step} - UAV {uav_id} Resource Allocation:"
            f"\n  Total Proposals: {num_proposals}"
            f"\n  Accepted Proposals: {accepted_proposals}"
            f"\n  Bandwidth per GD: {allocated_bandwidth:.2e} Hz"
            f"\n  CPU Frequency per GD: {allocated_cpu:.2e} Hz"
        )

    def log_performance(self, time_step: int, metrics: Dict[str, float]):
        if not self.should_debug(DebugCategory.PERFORMANCE):
            return
            
        self.logger.debug(
            f"\nTime Step {time_step} - Performance Metrics:"
            f"\n  Average GD Utility: {metrics['avg_gd_utility']:.4f}"
            f"\n  Sum GD Utility: {metrics['sum_gd_utility']:.4f}"
            f"\n  Accepted Tasks: {metrics['num_accepted_tasks']}"
            f"\n  Local Sensing: {metrics['num_sensing_local']}"
            f"\n  UAV Sensing: {metrics['num_sensing_uav']}"
            f"\n  Active UAVs: {metrics['active_uavs']}"
        )

    def log_acceptance_process(self, time_step: int, uav_id: int, 
                             proposal_details: Dict[str, Any],
                             marginal_utility: float,
                             current_utility: float,
                             updated_utility: float,
                             accepted: bool,
                             reason: str):
        if not self.should_debug(DebugCategory.ACCEPTANCE_PROCESS):
            return
            
        self.logger.debug(
            f"\nTime Step {time_step} - UAV {uav_id} Proposal Evaluation:"
            f"\n  GD ID: {proposal_details['gd'].id}"
            f"\n  Task Details:"
            f"\n    Task Size: {proposal_details['task_size']} bits"
            f"\n    Compute Cycles: {proposal_details['compute_cycles']}"

            f"\n    Channel Gain: {proposal_details['channel_gain']:.2e}"
            f"\n  Evaluation:"
            f"\n    Marginal Utility: {marginal_utility:.4f}"
            f"\n    Current UAV Utility: {current_utility:.4f}"
            f"\n    Projected UAV Utility: {updated_utility:.4f}"
            f"\n    Decision: {'ACCEPTED' if accepted else 'REJECTED'}"
            f"\n    Reason: {reason}"
        ) 