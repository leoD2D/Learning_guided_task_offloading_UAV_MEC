# environment.py

import numpy as np
from groundDevices import GroundDevice
from uavs import UAV

class Environment:
    def __init__(
        self,
        num_gds,
        num_uavs,
        uav_bandwidth,
        uav_cpu_freq,
        uav_task_sizes,
        uav_compute_cycles,
        uav_tau,
        gd_cpu_freq,
        gd_task_sizes,
        gd_compute_cycles,
        noise_power,
        transmit_power,
        gd_static_power,
        gd_kappa,
        path_loss_exponent,
        fc,
        c,
        l_los,
        l_nlos,
        constants=None,
        uav_positions=None,
        gd_positions=None,
        uav_states=None,
        gd_selection_mode=None,
        negative_rewards=False,
        discount_beta=None,
        utilities_initial=None,
        learning_param=None,
        context_distance_steps=None, 
        context_frequency_steps=None, 
        context_position_steps=None, 
        tile_num_tilings=None,
        resource_allocation_mode=None,
        debug_modes = None
    ):
        """
        Initialize the simulation environment.

        Args:
            num_gds (int): Number of ground devices (GDs).
            num_uavs (int): Number of UAVs.
            uav_bandwidth (float): Maximum bandwidth for UAVs.
            uav_cpu_freq (float): Maximum CPU frequency for UAVs.
            uav_tau (float): Maximum time allowed for UAV to finish its own sensing task [seconds].
            gd_task_sizes (list): List of task sizes for GDs.
            gd_compute_cycles (list): List of computational complexities for GD tasks.
            noise_power (float): Noise power in the channel.
            transmit_power (float): Transmission power of GDs.
            gd_static_power (float): Static power for GDs.
            gd_kappa (float): Switched capacitance for GDs.
            path_loss_exponent (float): Path loss exponent for communication.
            debug_mode (bool): Enable detailed logging if True.
            uav_positions (array): Pre-generated positions for UAVs.
            gd_positions (array): Pre-generated positions for GDs.
            uav_states (array): Initial states for UAVs (online/offline counters).
            fc (float): Carrier frequency (Hz).
            c (float): Speed of light (m/s).
            l_los (float): Loss factor for line-of-sight (LoS).
            l_nlos (float): Loss factor for non-line-of-sight (NLoS).
            constants (dict): Environment-specific constants for LoS/NLoS calculations.
            debug_manager (DebugManager): Debug manager for logging.
            uav_omega (float): Weight factor for utility calculation (0-1).
            ucb_c (float): UCB exploration parameter.
            utilities_initial (float): Initial utility for GDs.
            ts_beta (float): Beta parameter for TS.
            epsilon (float): Epsilon parameter for epsilon-greedy.
            use_discounted (bool): Toggles discounted update on/off.
            discount_beta (float): Constant step-size (0.05-0.2 are good starters).
            resource_allocation_mode (str): Resource allocation mode.
            debug_modes (dict): Debug modes
        """
        self.num_gds = num_gds
        self.num_uavs = num_uavs
        self.debug_mode = debug_modes

        
        # UAV and GD positions (support static (N,3) or trajectories (T,N,3))
        self.uav_positions_over_time = None
        self.gd_positions_over_time = None
        # Normalize inputs to always have over-time arrays when possible
        if uav_positions is not None and np.ndim(uav_positions) == 3:
            self.uav_positions_over_time = uav_positions
            self.uav_positions = uav_positions[0]
        else:
            self.uav_positions = uav_positions
        if gd_positions is not None and np.ndim(gd_positions) == 3:
            self.gd_positions_over_time = gd_positions
            self.gd_positions = gd_positions[0]
        else:
            self.gd_positions = gd_positions

        # Precomputed UAV states
        self.uav_states = uav_states

        # Handle per-timestep UAV task profiles
        self.uav_task_sizes_over_time = None
        self.uav_compute_cycles_over_time = None
        # uav_task_sizes / uav_compute_cycles can be (M,) or (T, M)
        if uav_task_sizes is not None and np.ndim(uav_task_sizes) == 2:
            self.uav_task_sizes_over_time = uav_task_sizes
            initial_uav_task_sizes = uav_task_sizes[0]
        else:
            initial_uav_task_sizes = uav_task_sizes
        if uav_compute_cycles is not None and np.ndim(uav_compute_cycles) == 2:
            self.uav_compute_cycles_over_time = uav_compute_cycles
            initial_uav_compute_cycles = uav_compute_cycles[0]
        else:
            initial_uav_compute_cycles = uav_compute_cycles

        self.accepted_gds = set()
        self.current_proposal_metrics = {}


        # Initialize UAVs with their precomputed states and omega
        self.uavs = [
            UAV(
                id=i,
                position=self.uav_positions[i],
                bandwidth=uav_bandwidth[i],
                cpu_frequency=uav_cpu_freq,
                tau=uav_tau,
                task_size=initial_uav_task_sizes[i],
                compute_cycles=initial_uav_compute_cycles[i],
                states=uav_states[:, i].tolist(),  # Pass the states as a list
                resource_allocation_mode=resource_allocation_mode,
                debug_modes = debug_modes
            )
            for i in range(num_uavs)
        ]

        # Initialize GDs with task sizes and complexities
        self.gds = [
            GroundDevice(
                id=i,
                position=self.gd_positions[i],
                cpu_freq=gd_cpu_freq,
                task_size=gd_task_sizes[i],
                compute_cycles=gd_compute_cycles[i],
                transmit_power=transmit_power,
                noise_power=noise_power,
                static_power=gd_static_power,
                kappa=gd_kappa,
                path_loss_exponent=path_loss_exponent,
                fc=fc,
                c=c,
                l_los=l_los,
                l_nlos=l_nlos,
                constants=constants,
                num_uavs=num_uavs,
                selection_mode=gd_selection_mode,
                negative_rewards=negative_rewards,
                discount_beta=discount_beta,
                debug_modes=debug_modes,
                learning_param=learning_param,
                utilities_initial=utilities_initial,
                context_distance_steps=context_distance_steps, 
                context_frequency_steps=context_frequency_steps, 
                context_position_steps=context_position_steps, 
                tile_num_tilings=tile_num_tilings
            )
            for i in range(num_gds)
        ]

        self.current_time_step = 0

    def update_entity_positions(self, time_step):
        """Update UAV and GD positions if trajectories are provided."""
        if self.uav_positions_over_time is not None:
            self.uav_positions = self.uav_positions_over_time[time_step]
            for i, uav in enumerate(self.uavs):
                uav.position = self.uav_positions[i]
        if self.gd_positions_over_time is not None:
            self.gd_positions = self.gd_positions_over_time[time_step]
            for i, gd in enumerate(self.gds):
                gd.position = self.gd_positions[i]

    def update_uav_task_profile(self, time_step):
        """Update UAV task size and compute cycles if time-varying profiles are provided."""
        if self.uav_task_sizes_over_time is not None:
            sizes = self.uav_task_sizes_over_time[time_step]
            for i, uav in enumerate(self.uavs):
                uav.task_size = sizes[i]
        if self.uav_compute_cycles_over_time is not None:
            cycles = self.uav_compute_cycles_over_time[time_step]
            for i, uav in enumerate(self.uavs):
                uav.compute_cycles = cycles[i]

    def next_step(self):
        """
        Perform one time step in the simulation.

        - Update UAV online/offline states.
        - Collect GD proposals for UAVs.
        - UAVs accept or reject tasks based on utility and resources.
        - Update utilities for GDs and UAVs.
        """
        self.reset()
        # Update mobility, UAV task profiles, and online/offline states
        self.update_uav_states(self.current_time_step)
        self.update_entity_positions(self.current_time_step)
        self.update_uav_task_profile(self.current_time_step)
        

        # Step 2: Collect proposals from GDs
        task_proposals = []
        total_proposals = 0  # Track total number of proposals
        for gd in self.gds:
            proposal = gd.propose_task(self.uavs, self.current_time_step)
            if proposal:
                proposal['gd'] = gd
                task_proposals.append(proposal)
                total_proposals += 1  # Count proposals

        # Step 3: UAVs process task proposals
        accepted_proposals = 0  # Track number of accepted proposals
        rejected_proposals = 0
        accepted_gds = set()  # Keep track of which GDs had their proposals accepted
        
        for uav in self.uavs:
            proposals_for_uav = [p for p in task_proposals if p['uav'].id == uav.id]
            accepted_gds_with_resources = uav.process_proposals(
                self.gds, 
                proposals_for_uav, 
                self.current_time_step
            )
            accepted_proposals += len(accepted_gds_with_resources)  # Count accepted proposals
            
            # Track which GDs had their proposals accepted
            for gd, _, _, _, _ in accepted_gds_with_resources:
                accepted_gds.add(gd.id)
                self.accepted_gds.add(gd)

            # Step 4: Update GD utilities for accepted proposals
            for gd, allocated_bandwidth, allocated_cpu_freq, uav_id, uav_position in accepted_gds_with_resources:
                gd.update_utility(
                    uav, 
                    allocated_bandwidth, 
                    allocated_cpu_freq,
                    uav_id, 
                    uav_position, 
                    self.current_time_step,
                )

        # Update utilities for rejected proposals
        for proposal in task_proposals:
            gd = proposal['gd']
            if gd.id not in accepted_gds:
                gd.update_utility_rejection()
                rejected_proposals += 1

        if self.debug_mode["debug_env_proposals"]:
            print(f"\nTime Step {self.current_time_step} - Matching:")
            print(f"\n Accepted GDs:")
            [print(gd) for gd in accepted_gds]
            print(f"\n Rejected GDs:")
            for proposal in task_proposals:
                gd = proposal['gd']
                if gd.id not in accepted_gds:
                    print(gd.id)

            



        # Store proposal metrics for this time step
        self.current_proposal_metrics = {
            'total_proposals': total_proposals,
            'accepted_proposals': accepted_proposals,
            'rejected_proposals': rejected_proposals,
            'proposal_rate': total_proposals / self.num_gds,
            'acceptance_rate': accepted_proposals / total_proposals if total_proposals > 0 else 0,
            'rejection_rate': rejected_proposals / total_proposals if total_proposals > 0 else 0
        }

        
        self.current_time_step += 1

    def reset(self):
        """
        Resets the utility values in the time step to 0
        """
        self.current_proposal_metrics = {}
        self.accepted_gds = set()
        for gd in self.gds:
            gd.reset()
        for uav in self.uavs:
            uav.reset()

    def update_uav_states(self, current_time_step):
        """
        Update UAV states using the precomputed uav_states.

        Args:
            current_time_step (int): The current time step in the simulation.
        """
        for i, uav in enumerate(self.uavs):
            uav.update_state(current_time_step)

    def get_average_gd_utility(self):
        """
        Calculate the average utility across all GDs.

        Returns:
            float: Average GD utility.
        """
        return np.mean([gd.utility for gd in self.gds])

    def get_average_uav_utility(self):
        """
        Calculate the average utility across all UAVs.

        Returns:
            float: Average UAV utility.
        """
        return np.mean([uav.utility for uav in self.uavs])

    def get_metrics(self):
        """
        Collect various performance metrics for the current time step.
        
        Returns:
            dict: Dictionary containing various performance metrics
        """

        
        metrics = {
            # Add utility metrics
            'avg_gd_utility': np.mean([gd.utility for gd in self.gds]),
            'sum_gd_utility': sum(gd.utility for gd in self.gds),
            'avg_uav_utility': np.mean([uav.utility for uav in self.uavs]),
            'sum_uav_utility': sum(uav.utility for uav in self.uavs),
            # Add proposal metrics
            'total_proposals': self.current_proposal_metrics['total_proposals'],
            'accepted_proposals': self.current_proposal_metrics['accepted_proposals'],
            'rejected_proposals': self.current_proposal_metrics['rejected_proposals'],
            'proposal_rate': self.current_proposal_metrics['proposal_rate'],
            'acceptance_rate': self.current_proposal_metrics['acceptance_rate'],
            'rejection_rate': self.current_proposal_metrics['rejection_rate'],
            # Add energy metrics
            'avg_gd_energy_local': np.mean([gd.energy_local for gd in self.gds]),
            'sum_gd_energy_local': sum(gd.energy_local for gd in self.gds),
            'avg_gd_energy_execution': np.mean([gd.energy_execution for gd in self.gds]),
            'sum_gd_energy_execution': sum(gd.energy_execution for gd in self.gds),
            'avg_gd_energy_offload': np.mean([gd.energy_offload for gd in self.accepted_gds]) if self.accepted_gds else 0,
            'sum_gd_energy_offload': sum(gd.energy_offload for gd in self.accepted_gds),
            'avg_gd_energy_static_offload': np.mean([gd.energy_static_offload for gd in self.accepted_gds]) if self.accepted_gds else 0,
            'sum_gd_energy_static_offload': sum(gd.energy_static_offload for gd in self.accepted_gds),
            'avg_gd_energy_communication_offload': np.mean([gd.energy_communication_offload for gd in self.accepted_gds]) if self.accepted_gds else 0,
            'sum_gd_energy_communication_offload': sum(gd.energy_communication_offload for gd in self.accepted_gds),
            # Add time metrics
            'avg_gd_time_local': np.mean([gd.time_local for gd in self.gds]),
            'sum_gd_time_local': sum(gd.time_local for gd in self.gds),
            'avg_gd_time_execution': np.mean([gd.time_execution for gd in self.gds]),
            'sum_gd_time_execution': sum(gd.time_execution for gd in self.gds),
            'avg_gd_time_offload': np.mean([gd.time_offload for gd in self.accepted_gds]) if self.accepted_gds else 0,
            'sum_gd_time_offload': sum(gd.time_offload for gd in self.accepted_gds),
            'avg_gd_time_computation_offload': np.mean([gd.time_computation_offload for gd in self.accepted_gds]) if self.accepted_gds else 0,
            'avg_gd_time_communication_offload': np.mean([gd.time_communication_offload for gd in self.accepted_gds]) if self.accepted_gds else 0,
            # Add Environment metrics
            'active_uavs': sum(1 for uav in self.uavs if uav.online)
        }
        #Debug for metrices
        if self.debug_mode["debug_env_metrics"]:
            print(f"\nTime Step {self.current_time_step} - Results:"
            f"\n  Average GD Utility: {metrics['avg_gd_utility']:.4f}"
            f"\n  Sum GD Utility: {metrics['sum_gd_utility']:.4f}"
            f"\n  Accepted Proposals: {metrics['accepted_proposals']}"
            f"\n  Energy : {metrics['sum_gd_energy_execution']}"
            f"\n  Time: {metrics['sum_gd_time_execution']}"
            f"\n  Active UAVs: {metrics['active_uavs']}"
            )

        return metrics
