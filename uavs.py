import numpy as np
try:
    import cvxpy as cp
except Exception:
    cp = None

class Proposal:
    def __init__(self, proposal_dict):
        self.proposal_dict = proposal_dict

    def __hash__(self):
        # Use frozenset to create a hashable representation of the dictionary
        return hash(frozenset(self.proposal_dict.items()))

    def __eq__(self, other):
        if not isinstance(other, Proposal):
            return False
        return self.proposal_dict == other.proposal_dict

    def __getitem__(self, key):
        # Allow dictionary-like access
        return self.proposal_dict[key]



class UAV:
    def __init__(self, id, position, bandwidth, cpu_frequency, task_size, compute_cycles, states, tau, resource_allocation_mode = "equal", debug_modes = None):
        """
        Initialize a UAV.

        Args:
            id (int): ID of the UAV.
            position (tuple): 3D position of the UAV (x, y, z).
            bandwidth (float): Maximum bandwidth available to the UAV.
            cpu_frequency (float): Maximum CPU frequency of the UAV.
            states (list): Precomputed online/offline states for the UAV.
            omega (float): Weight factor for utility calculation (0-1).
                          Higher values prioritize time saved over extra sensing time.
        """
        self.id = id
        self.position = position
        self.bandwidth = bandwidth
        self.cpu_frequency = cpu_frequency
        self.task_size = task_size
        self.compute_cycles = compute_cycles
        self.tau = tau
        self.states = states  # List of online/offline states
        self.online = states[0]  # Initialize state based on the first time step
        self.utility = 0  # UAV's utility
        self.utility_over_time = []
        self.proposals = []  # List to store proposals received
        self.online_time = 0  # Track total time UAV has been online
        self.resource_allocation_mode = resource_allocation_mode
        self.debug_mode = debug_modes

    def reset(self):
        self.utility = 0
        self.proposals = []

    def update_state(self, time_step):
        """
        Update the UAV's online/offline state based on the current time step.

        Args:
            time_step (int): Current time step in the simulation.
        """
        self.online = self.states[time_step]
        if self.online:
            self.online_time += 1
        else:
            self.online_time = 0

    def get_online_time(self, current_time_step):
        """
        Get the total time the UAV has been online up to the current time step.

        Args:
            current_time_step (int): Current time step in the simulation.

        Returns:
            int: Total time the UAV has been online.
        """
        return self.online_time

    def process_proposals(self, gds, proposals, time_step=None):
        """
        Process the received proposals and accept/reject tasks based on UAV's strategy.

        Args:
            gds (list): List of GD objects.
            proposals (list): List of proposals received from GDs.
            debug (DebugManager): Debug manager for logging.
            time_step (int): Current time step in the simulation.

        Returns:
            list: List of tuples (gd, allocated_bandwidth, allocated_cpu_freq) for accepted GDs.
        """

        # Set current time step for debugging context
        self.current_time_step = time_step

        #Debug for UAV's postion
        if self.debug_mode["debug_uav_position"]:
            print(f"\nTime Step {self.current_time_step} - UAV {self.id} - Position: {self.position}")
            print(f"\nTime Step {self.current_time_step} - UAV {self.id} - State: {self.states[time_step]}")
            print(f"\nTime Step {self.current_time_step} - UAV {self.id} - Online: {self.online}")


        #Debug for UAV's task
        if self.debug_mode["debug_uav_task"]:
            print(f"\nTime Step {self.current_time_step} - UAV {self.id} - task:"
                f"\n size: {self.task_size}"
                f"\n compute cycles: {self.compute_cycles}"
                f"\n Tau: {self.tau}"
                )


        if self.online:
            
            A_mt = set()
            proposals = [Proposal(proposal) for proposal in proposals]
            W_mt = {}
            f_s = (self.task_size * self.compute_cycles) / self.tau  # required sensing frequency
            if f_s >= self.cpu_frequency:
                f_available = 0
                return []
            else:
                f_available = self.cpu_frequency - f_s                   # available for GDs
                
            #Debug for UAV's task
            if self.debug_mode["debug_uav_task"]:
                print(f"\n Available fequency: {f_available}")

            #Debug for UAV's proposal
            if self.debug_mode["debug_uav_proposals"]:
                print(f"\nTime Step {self.current_time_step} - UAV {self.id} -Proposals:")

            # Calculate marginal contributions
            for proposal in proposals:
                gd_id = proposal['gd'].id
                marginal_utility = self.calculate_marginal_utility(proposal.proposal_dict, f_available)
                W_mt[gd_id] = (marginal_utility, proposal)
                #Debug for UAV's proposal
                if self.debug_mode["debug_uav_proposals"]:
                    print(f"\n GD {gd_id} - Marginal Utility: {marginal_utility}")


            # Sort by marginal utility
            sorted_proposals = sorted(W_mt.items(), key=lambda item: item[1][0], reverse=True)

            # Evaluate each proposal
            for gd_id, (marginal_utility, proposal) in sorted_proposals:
                updated_utility = self.calculate_uav_utility(A_mt | {proposal}, f_available)
                current_utility = self.calculate_uav_utility(A_mt, f_available)
                #Debug for UAV's proposal
                if self.debug_mode["debug_uav_selection"]:
                    print(f"\n Matching round: {gd_id}, GD {proposal['gd'].id}"
                        f"\nCurrent Utility: {current_utility}, Updated Utility: {updated_utility}"
                    )

                # Determine acceptance reason
                if updated_utility > current_utility:
                    reason = "Increases overall utility"
                    accepted = True
                    A_mt.add(proposal)
                else:
                    if marginal_utility <= 0:
                        reason = "Negative or zero marginal utility"
                    else:
                        reason = "Reduces overall utility due to resource sharing"
                    accepted = False
                    
                #Debug for UAV's proposal
                if self.debug_mode["debug_uav_selection"]:
                    print(f"\n Accepted : {accepted}, Reason : {reason}")

            
            # Calculate final resource allocation
            # All proposals require bandwidth since sensing is always done locally
            try:
                allocated_bandwidth, allocated_cpu_freq = self.allocate_resources(A_mt, f_available)
            except RuntimeError:
                if self.debug_mode.get("debug_uav_selection", False):
                    print(f"UAV {self.id}: final allocation infeasible/unbounded; rejecting all proposals.")
                return []

            # Filter to proposals that actually yield time saving and non-negative utility
            accepted_filtered = []
            tol = 1e-9
            for proposal in A_mt:
                s = float(proposal['task_size'])
                c = float(proposal['compute_cycles'])
                f_local = float(proposal['cpu_frequency'])
                t_local = (s * c) / f_local
                E_local = float(proposal['kappa']) * (f_local ** 2) * s * c + float(proposal['static_power']) * t_local
                bw_i = max(allocated_bandwidth.get(proposal['gd'].id, 0.0), 0.0)
                f_i = max(allocated_cpu_freq.get(proposal['gd'].id, 0.0), 0.0)
                if bw_i <= 0 or f_i <= 0:
                    continue
                rate = bw_i * np.log2(1 + (float(proposal['channel_gain']) * float(proposal['transmit_power'])) / max(bw_i * float(proposal['noise_power']), 1e-12))
                if rate <= 0:
                    continue
                t_comm = s / rate
                t_comp = s * c / f_i
                E_off = float(proposal['transmit_power']) * t_comm + float(proposal['static_power']) * t_comp
                util = E_local - E_off
                if (t_local + tol) >= (t_comm + t_comp) and util >= -tol:
                    accepted_filtered.append(proposal)

            self.utility = self.calculate_uav_utility(set(accepted_filtered), f_available)

            #Debug for UAV's proposal
            if self.debug_mode["debug_uav_acceptance"]:
                print(f"\nTime Step {self.current_time_step} - UAV {self.id} - Utility: {self.utility} Accepted GDs: ")
                [print(f"\n GD ID: {proposal['gd'].id} , Allocated Bandwidth: {allocated_bandwidth[proposal['gd'].id]} , Allocated Frequency: {allocated_cpu_freq[proposal['gd'].id]}") for proposal in A_mt]

            return [(proposal['gd'],
                    allocated_bandwidth[proposal['gd'].id],
                    allocated_cpu_freq[proposal['gd'].id],
                    self.id,
                    self.position) for proposal in accepted_filtered]
        else:
            return []

    def calculate_marginal_utility(self, proposal, f_available):
        """
        Calculate the marginal utility of accepting a GD's proposal.

        Args:
            proposal (dict): Proposal containing GD task details.
            f_available (float): Available CPU frequency for GDs.
        Returns:
            float: Marginal utility value.
        """
        if not proposal:
            return 0
        t_local = proposal['task_size'] * proposal['compute_cycles'] / proposal['cpu_frequency']
        E_cmp_local = proposal['kappa'] * (proposal['cpu_frequency'] ** 2) * proposal['task_size'] * proposal['compute_cycles']
        E_static_local = proposal['static_power'] * t_local
        E_local = E_cmp_local + E_static_local
        
        # Calculate time savings - always sense locally, only offload computation
        channel_rate = self.bandwidth * np.log2(
            1 + (proposal['channel_gain'] * proposal['transmit_power']) / 
            (self.bandwidth * proposal['noise_power']) # TODO: check if this is correct
        )
        t_comm = proposal['task_size'] / channel_rate
        t_compute = proposal['task_size'] * proposal['compute_cycles'] / f_available
        E_comm = t_comm * proposal['transmit_power']
        E_static = proposal['static_power'] * t_compute
        E_offload = E_comm + E_static
        utility = E_local - E_offload
        return utility

    def calculate_uav_utility(self, accepted_proposals, f_available):
        """
        Calculate the UAV's utility for a given set of accepted proposals.

        Args:
            accepted_proposals (set): Set of accepted task proposals.

        Returns:
            float: Utility value.
        """
        if not accepted_proposals:
            return 0

        total_utility = 0
        
        # Calculate allocated resources per proposal. If infeasible/unbounded, treat as zero utility
        try:
            allocated_bandwidth, allocated_cpu_freq = self.allocate_resources(accepted_proposals, f_available)
        except RuntimeError:
            return 0

        tol = 1e-9
        for proposal in accepted_proposals:
            t_local = proposal['task_size'] * proposal['compute_cycles'] / proposal['cpu_frequency']
            E_cmp_local = proposal['kappa'] * (proposal['cpu_frequency'] ** 2) * proposal['task_size'] * proposal['compute_cycles']
            E_static_local = proposal['static_power'] * t_local
            E_local = E_cmp_local + E_static_local
            # Always sense locally, only offload computation
            bw_i = max(allocated_bandwidth.get(proposal['gd'].id, 0.0), 0.0)
            f_i = max(allocated_cpu_freq.get(proposal['gd'].id, 0.0), 0.0)
            if bw_i <= 0 or f_i <= 0:
                continue
            channel_rate = bw_i * np.log2(
                1 + (proposal['channel_gain'] * proposal['transmit_power']) / 
                max(bw_i * proposal['noise_power'], 1e-12)
            )
            if channel_rate <= 0:
                continue
            t_comm = proposal['task_size'] / channel_rate
            t_compute = proposal['task_size'] * proposal['compute_cycles'] / f_i
            E_comm = t_comm * proposal['transmit_power']
            E_static = proposal['static_power'] * t_compute
            E_offload = E_comm + E_static
            utility = E_local - E_offload
            if (t_local + tol) >= (t_comm + t_compute) and utility >= -tol:
                total_utility += max(utility, 0.0)
        
        return total_utility


    def allocate_resources(self, accepted_proposals, f_available):
        """
        Allocate resources to the accepted proposals.

        Args:
            accepted_proposals (set): Set of accepted task proposals.
            f_available (float): Available CPU frequency for GDs.

        Returns:
            dict: Allocated bandwidth.
            dict: Allocated CPU frequency.
        """
        # Handle empty set early
        if not accepted_proposals:
            return {}, {}

        allocated_bandwidth = {}
        allocated_cpu_freq = {}
        if self.resource_allocation_mode == "proportional":
            # Bandwidth proportional to per-Hz SNR: alpha_i = (h_i * P_i) / N_i
            # CPU proportional to task demand: s_i * c_i
            eps = 1e-12
            total_snr = 0.0
            total_task_demand = 0.0
            for proposal in accepted_proposals:
                h = float(proposal['channel_gain'])
                P = float(proposal['transmit_power'])
                N = max(float(proposal['noise_power']), eps)
                alpha = (h * P) / N
                total_snr += max(alpha, eps)
                total_task_demand += float(proposal['task_size']) * float(proposal['compute_cycles'])
            for proposal in accepted_proposals:
                h = float(proposal['channel_gain'])
                P = float(proposal['transmit_power'])
                N = max(float(proposal['noise_power']), eps)
                alpha = (h * P) / N
                snr_weight = max(alpha, eps) / total_snr if total_snr > 0 else 0.0
                task_weight = (
                    (float(proposal['task_size']) * float(proposal['compute_cycles'])) / total_task_demand
                    if total_task_demand > 0 else 0.0
                )
                allocated_bandwidth[proposal['gd'].id] = snr_weight * self.bandwidth
                allocated_cpu_freq[proposal['gd'].id] = task_weight * f_available
                
        elif self.resource_allocation_mode == "equal":
            for proposal in accepted_proposals:
                allocated_bandwidth[proposal['gd'].id] = self.bandwidth / len(accepted_proposals) 
                allocated_cpu_freq[proposal['gd'].id] = f_available / len(accepted_proposals)
        elif self.resource_allocation_mode == "optimal":
            if cp is None:
                raise ImportError("CVXPY is required for 'optimal' allocation mode. Please install cvxpy.")

            proposals = list(accepted_proposals)
            n = len(proposals)

            # Decision variables
            b = cp.Variable(n, nonneg=True)  # bandwidth per proposal
            f = cp.Variable(n, nonneg=True)  # CPU freq per proposal
            r = cp.Variable(n, nonneg=True)  # achieved rate per proposal
            # Soft slack variables to avoid infeasibility while heavily penalizing violations
            s_time = cp.Variable(n, nonneg=True)
            s_energy = cp.Variable(n, nonneg=True)

            # Numerical offsets used to ensure domain of inv_pos without forcing per-user minimums
            eps = 1e-9
            inv_eps = 1e-9
            constraints = [
                cp.sum(b) <= max(self.bandwidth, 0.0),
                cp.sum(f) <= max(f_available, 0.0),
                # Keep variables nonnegative; inv_pos domains handled via small offsets
                # r and f are declared nonnegative; no additional lower bounds needed
            ]

            E_offload_terms = []

            for i, proposal in enumerate(proposals):
                s = float(proposal['task_size'])
                c = float(proposal['compute_cycles'])
                P = float(proposal['transmit_power'])
                N = float(proposal['noise_power'])
                h = float(proposal['channel_gain'])
                static_power = float(proposal['static_power'])

                # Constants for local processing and SNR scaling
                t_local = (s * c) / float(proposal['cpu_frequency'])
                E_cmp_local = float(proposal['kappa']) * (float(proposal['cpu_frequency']) ** 2) * s * c
                E_static_local = static_power * t_local
                E_local = E_cmp_local + E_static_local

                alpha = (h * P) / max(N, eps)

                # Capacity hypograph: r_i <= (1/ln2) * [-rel_entr(b_i, b_i + alpha)]
                # Ensures r <= b * log2(1 + alpha/b) while staying DCP-compliant
                concave_cap_nats = -cp.rel_entr(b[i], b[i] + alpha + eps)
                constraints.append(r[i] <= (1.0 / np.log(2)) * concave_cap_nats)

                # Communication and computation times (use small offsets for domain safety)
                t_comm = s * cp.inv_pos(r[i] + inv_eps)
                t_comp = s * c * cp.inv_pos(f[i] + inv_eps)

                # Time saving constraint (softened with slack)
                constraints.append(t_comm + t_comp <= t_local + s_time[i])

                # Energies for offloading
                E_comm = P * t_comm
                E_static = static_power * t_comp
                E_off = E_comm + E_static

                # Ensure non-negative utility (softened with slack)
                constraints.append(E_off <= E_local + s_energy[i])

                E_offload_terms.append(E_off)

            # Heavily penalize any slack usage to keep feasibility without defaulting to equal allocation
            lambda_time = 1e6
            lambda_energy = 1e6
            objective = cp.Minimize(
                cp.sum(cp.hstack(E_offload_terms))
                + lambda_time * cp.sum(s_time)
                + lambda_energy * cp.sum(s_energy)
            )

            problem = cp.Problem(objective, constraints)

            # Prefer the most reliable installed solver for exponential cones
            solver_order = []
            try:
                installed = set(cp.installed_solvers())
            except Exception:
                installed = set()
            # MOSEK (best if available), then SCS with tuned params, finally default
            if hasattr(cp, "MOSEK") and "MOSEK" in installed:
                solver_order.append((cp.MOSEK, {}))
            # Tune SCS for higher accuracy and more iterations
            if hasattr(cp, "SCS") and "SCS" in installed:
                solver_order.append((cp.SCS, {"max_iters": 20000000, "eps": 1e-6, "acceleration_lookback": 10, "verbose": False}))
            # Always include a final attempt with cvxpy's default
            solver_order.append((None, {"verbose": False}))

            last_exception = None
            for solver, params in solver_order:
                try:
                    if solver is None:
                        problem.solve(**params)
                    else:
                        problem.solve(solver=solver, **params)
                    break
                except Exception as e:
                    last_exception = e
                    continue

            # Use the solution only if solver produced values; otherwise, signal failure
            b_val = None if b.value is None else np.maximum(b.value, 0.0)
            f_val = None if f.value is None else np.maximum(f.value, 0.0)

            if b_val is None or f_val is None:
                status = getattr(problem, "status", "unknown")
                # Propagate failure to caller; upstream will decide how to handle (e.g., reject set)
                raise RuntimeError(f"Optimal allocation failed: solver status={status}")

            for i, proposal in enumerate(proposals):
                allocated_bandwidth[proposal['gd'].id] = float(b_val[i])
                allocated_cpu_freq[proposal['gd'].id] = float(f_val[i])


        else:
            raise ValueError(f"Invalid resource allocation mode: {self.resource_allocation_mode}")
        return allocated_bandwidth, allocated_cpu_freq

