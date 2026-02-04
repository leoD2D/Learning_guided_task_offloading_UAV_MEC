# groundDevices.py

import numpy as np
from scipy.special import softmax

class GroundDevice:
    def __init__(self, id, position, cpu_freq, task_size, compute_cycles, transmit_power, noise_power, path_loss_exponent, static_power, kappa, fc, c, l_los, l_nlos, constants, num_uavs, utilities_initial, learning_param, context_distance_steps, context_frequency_steps, context_position_steps, tile_num_tilings, selection_mode="gmab", negative_rewards=False, discount_beta=0.10, debug_modes = None, ):
        """
        Initialize a Ground Device (GD).

        Args:
            id (int): ID of the GD.
            position (tuple): 3D position of the GD (x, y, z).
            cpu_freq (int): CPU frequency of the GD.
            task_size (float): Size of the GD's task in bits.
            compute_cycles (float): Number of CPU cycles required to process the task.
            transmit_power (float): Transmission power for communication.
            noise_power (float): Noise power in the channel.
            path_loss_exponent (float): Path loss exponent for communication.
            static_power (float): Static power for GDs.
            kappa (float): Switched capacitance for GDs.
            fc (float): Carrier frequency.
            c (float): Speed of light.
            l_los (float): Loss factor for LoS.
            l_nlos (float): Loss factor for NLoS.
            constants (dict): Environment-specific constants C and D.
            num_uavs (int): Number of UAVs in the environment.
            selection_mode (str): Strategy for UAV selection.
            ucb_c (float): UCB exploration parameter.
            use_discounted (bool): Toggles discounted update on/off.
            discount_beta (float): Constant step-size (0.05-0.2 are good starters).
        """

        self.id = id
        self.position = position
        self.cpu_freq = cpu_freq
        self.task_size = task_size
        self.compute_cycles = compute_cycles
        self.transmit_power = transmit_power
        self.noise_power = noise_power
        self.path_loss_exponent = path_loss_exponent
        self.static_power = static_power
        self.kappa = kappa
        self.fc = fc
        self.c = c
        self.l_los = l_los
        self.l_nlos = l_nlos
        self.constants = constants
        self.selection_mode = selection_mode
        self.negative_rewards = negative_rewards
        self.debug_mode = debug_modes
        self.time_local = (self.compute_cycles * self.task_size) / self.cpu_freq
        self.time_computation_offload = 0
        self.time_communication_offload = 0
        self.time_offload = 0
        self.time_execution = 0

        self.energy_computation = self.kappa * (self.cpu_freq ** 2) * self.task_size * self.compute_cycles
        self.energy_static_local = self.static_power * self.time_local
        self.energy_local = self.energy_computation + self.energy_static_local
        self.energy_offload = 0
        self.energy_communication = 0
        self.energy_static_offload = 0
        self.energy_execution = 0

        self.channel_rate = 0

        # More conservative learning parameters
        self.epsilon = learning_param


        # Set UCB exploration parameter from input
        self.ucb_c = learning_param



        self.local_time = (self.compute_cycles * self.task_size) / self.cpu_freq

        self.utilities_initial = utilities_initial
        self.action_counts_initial = 0
        self.utilities = {i: self.utilities_initial for i in range(num_uavs)}
        self.utilities['local'] = 0
        self.action_counts = {i: self.action_counts_initial for i in range(num_uavs)}
        self.action_counts['local'] = self.action_counts_initial




        self.utility = 0
        self.selected_uav = None

        # Add GMAB-specific parameters
        self.preferences = {i: 0.0 for i in range(num_uavs)}  # Initialize preferences as dictionary
        self.preferences['local'] = 0.0  # Initialize local preference
        self.running_avg_reward = 0  # Initialize running average reward
        self.reward_count = 0  # Counter for updating running average
        self.learning_rate = 0.1  # Learning rate for preference updates

        self.ts_means = {i: self.utilities_initial for i in range(num_uavs)}
        self.ts_counts = {i: 0 for i in range(num_uavs)}
        self.ts_variances = {i: 1.0 for i in range(num_uavs)}
        self.ts_means['local'] = 0.0
        self.ts_counts['local'] = 0
        self.ts_variances['local'] = 0  # Assume known/constant reward variance for now
        self.ts_std_dev_min = 0.01

        self.ts_beta = learning_param


        self.discount_beta = discount_beta


        #Context: Distance
        self.context_distance_steps = context_distance_steps
        self.context_distance_min = 120
        self.context_distance_max = 1420

        self.context_frequency_steps = context_frequency_steps
        self.context_frequency_min = 0
        self.context_frequency_max = 18

        self.context_position_steps = context_position_steps
        self.context_position_min = 0 
        self.context_position_max = 708 
        self.context_center = (500.0, 500.0)

        # Arrays for utilities + counts
        self.context_utility = np.zeros((
            self.context_distance_steps,
            self.context_frequency_steps,
            self.context_position_steps
        ), dtype=float)

        self.context_counts = np.zeros_like(self.context_utility, dtype=int)

        # store last chosen context index for updating
        self.selected_context_idx = None
        # --- Tile coding (contextual UCB approximation) ---
        self.tile_num_tilings = tile_num_tilings
        self.tile_bins = np.array([context_distance_steps, context_frequency_steps, context_position_steps], dtype=int)
        self.tile_tiles_per_tiling = int(np.prod(self.tile_bins))
        self.tile_total_tiles = self.tile_tiles_per_tiling * self.tile_num_tilings
        self.tile_feature_min = np.array([
            self.context_distance_min,
            self.context_frequency_min,
            self.context_position_min
        ], dtype=float)
        self.tile_feature_max = np.array([
            self.context_distance_max,
            self.context_frequency_max,
            self.context_position_max
        ], dtype=float)
        self.tile_feature_range = np.maximum(self.tile_feature_max - self.tile_feature_min, 1e-9)
        self.tile_offsets = self._build_tile_offsets(self.tile_num_tilings, self.tile_bins)
        self.tile_ucb_weights = np.zeros(self.tile_total_tiles, dtype=float)
        self.tile_visit_counts = np.zeros(self.tile_total_tiles, dtype=float)
        self.tile_learning_rate = 0.1
        self.selected_tile_indices = None


    def reset(self):
        self.utility = 0
        self.selected_uav=None
        self.time_execution = 0
        self.energy_execution = 0
        self.time_computation_offload = 0
        self.time_communication_offload = 0
        self.time_offload = 0
        self.channel_rate = 0
        self.energy_communication_offload = 0
        self.selected_context_idx = None
        self.selected_tile_indices = None

    def calculate_distance(self, uav_position):
        """
        Calculate the 3D Euclidean distance between the GD and the UAV.

        Args:
            uav_position (tuple): 3D position of the UAV.

        Returns:
            float: Distance between the GD and the UAV.
        """
        return np.linalg.norm(np.array(self.position) - np.array(uav_position))

    def calculate_channel_gain(self, uav_position):
        """
        Calculate the channel gain between GD k and UAV m using air-to-ground channel model.

        Args:
            uav_position (tuple): 3D position of the UAV.

        Returns:
            float: Channel gain (h_kmt).
        """
        # Calculate the 3D distance
        distance = np.linalg.norm(np.array(self.position) - np.array(uav_position))
        
        # Calculate elevation angle in degrees
        theta = np.arctan(uav_position[2] / distance) * 180 / np.pi
        
        # LoS probability using sigmoid model
        p_los = 1 / (1 + self.constants['C'] * np.exp(-self.constants['D'] * (theta - self.constants['C'])))
        p_nlos = 1 - p_los

        # Path loss for LoS and NLoS
        pl_los = 2 * self.path_loss_exponent * np.log10((4 * np.pi * distance * self.fc) / self.c) + self.l_los
        pl_nlos = 2 * self.path_loss_exponent * np.log10((4 * np.pi * distance * self.fc) / self.c) + self.l_nlos

        # Total path loss using probabilistic model
        pl_total = pl_los * p_los + pl_nlos * p_nlos

        # Channel gain in linear scale
        h_kmt = 10 ** (-pl_total / 10)

        return h_kmt

    def create_feasible_set(self, uavs):
        """
        Create a feasible set of UAVs that are online, including a local computation option.

        Args:
            uavs (list): List of UAV objects.

        Returns:
            list: List of feasible UAVs that are online, plus a 'local' option.
        """
        feasible_uavs = [
            uav for uav in uavs if uav.online
        ]
        # Add local computation option
        feasible_uavs.append('local')
        return feasible_uavs

    def _discretize(self, value, vmin, vmax, steps):
        """Map a continuous value into [0, steps-1]."""
        # clip value into [vmin, vmax]
        value = max(vmin, min(value, vmax))
        # compute bin index
        bin_size = (vmax - vmin) / steps
        idx = int((value - vmin) / bin_size)
        if idx >= steps:  # edge case when value==vmax
            idx = steps - 1
        return idx

    def _raw_context_features(self, uav):
        distance = self.calculate_distance(uav.position)
        available_freq = max(0.0, uav.cpu_frequency - (uav.task_size * uav.compute_cycles) / uav.tau)
        cx, cy = float(self.context_center[0]), float(self.context_center[1])
        px, py = float(uav.position[0]), float(uav.position[1])
        radial_distance = np.hypot(px - cx, py - cy)
        return np.array([distance, available_freq, radial_distance], dtype=float)

    def _context_index(self, uav):
        distance, available_freq, radial_distance = self._raw_context_features(uav)
        i = self._discretize(
            distance, self.context_distance_min, self.context_distance_max, self.context_distance_steps
        )
        j = self._discretize(
            available_freq, self.context_frequency_min, self.context_frequency_max, self.context_frequency_steps
        )
        k = self._discretize(
            radial_distance, self.context_position_min, self.context_position_max, self.context_position_steps
        )
        return (i, j, k)

    def _ctx_to_uavs(self, feasible_uavs):
        """Map context index (i,j,k) -> list of UAVs in that bin for this step."""
        mapping = {}
        for u in feasible_uavs:
            if u == 'local':
                continue
            idx = self._context_index(u)
            mapping.setdefault(idx, []).append(u)
        return mapping

    def _pick_uav_in_bin(self, ctx_to_uavs, idx):
        """Choose a UAV within the selected context bin.
        Tie-breaker: highest channel gain (deterministic & usually best)."""
        cands = ctx_to_uavs[idx]
        return max(cands, key=lambda u: self.calculate_channel_gain(u.position))

    def _ctx_ucb(self, idx, t):
        i, j, k = idx
        mean = self.context_utility[i, j, k]
        n = self.context_counts[i, j, k]
        bonus = self.ucb_c * np.sqrt(np.log(t + 1) / (n + 0.1))
        return mean + bonus


    def _build_tile_offsets(self, num_tilings, bins):
        dims = len(bins)
        offsets = np.zeros((num_tilings, dims), dtype=float)
        for tiling in range(num_tilings):
            offsets[tiling] = ((tiling + np.arange(dims)) % num_tilings) / (num_tilings * bins)
        return offsets

    def _tile_indices_for_uav(self, uav):
        features = self._raw_context_features(uav)
        normalized = (features - self.tile_feature_min) / self.tile_feature_range
        normalized = np.clip(normalized, 0.0, 0.999999)
        indices = []
        for tiling, offset in enumerate(self.tile_offsets):
            coords = np.floor((normalized + offset) * self.tile_bins).astype(int)
            coords = np.clip(coords, 0, self.tile_bins - 1)
            linear = tiling * self.tile_tiles_per_tiling + np.ravel_multi_index(tuple(coords), self.tile_bins)
            indices.append(int(linear))
        return tuple(indices)

    def _tile_action_value(self, tile_indices):
        if tile_indices is None:
            return 0.0
        idx = np.asarray(tile_indices, dtype=int)
        if idx.size == 0:
            return 0.0
        weights = self.tile_ucb_weights
        return float(np.sum(weights[idx]) / idx.size)

    def select_uav(self, feasible_uavs, current_time_step):
        if self.selection_mode == "gmab":
            return self.gmab_selection(feasible_uavs, current_time_step)
        elif self.selection_mode == "epsilon_greedy":
            return self.epsilon_greedy_selection(feasible_uavs, current_time_step)
        elif self.selection_mode == "epsilon_greedy_discounted":
            return self.epsilon_greedy_discounted_selection(feasible_uavs, current_time_step)
        elif self.selection_mode == "epsilon_greedy_new_arm":
            return self.epsilon_greedy_new_arm_selection(feasible_uavs, current_time_step)
        elif self.selection_mode == "ucb":
            return self.ucb_selection(feasible_uavs, current_time_step)
        elif self.selection_mode == "ucb_discounted":
            return self.ucb_discounted_selection(feasible_uavs, current_time_step)
        elif self.selection_mode == "ucb_new_arm":
            return self.ucb_new_arm_selection(feasible_uavs, current_time_step)
        elif self.selection_mode == "thompson":
            return self.thompson_sampling_selection(feasible_uavs, current_time_step)
        elif self.selection_mode == "thompson_discounted":
            return self.thompson_sampling_discounted_selection(feasible_uavs, current_time_step)
        elif self.selection_mode == "thompson_new_arm":
            return self.thompson_sampling_new_arm_selection(feasible_uavs, current_time_step)	
        elif self.selection_mode == "random":
            return self.random_selection(feasible_uavs, current_time_step)
        elif self.selection_mode == "closest":
            return self.closest_selection(feasible_uavs, current_time_step)
        elif self.selection_mode == "context_ucb":        # <-- NEW
            return self.context_ucb_selection(feasible_uavs, current_time_step)
        elif self.selection_mode == "context_ucb_tile":
            return self.context_ucb_tile_selection(feasible_uavs, current_time_step)
        elif self.selection_mode == "local":
            return self.local_selection(feasible_uavs, current_time_step)



    def epsilon_greedy_selection(self, feasible_uavs, current_time_step):
        """
        Simple epsilon-greedy selection
        """

        # First check for unexplored options (action_count = 0)
        unexplored_options = [
            uav for uav in feasible_uavs 
            if self.action_counts[uav.id if uav != 'local' else 'local'] == 0
        ]
        
        # If there are unexplored options, randomly select one
        if unexplored_options:
            return np.random.choice(unexplored_options)


        if np.random.rand() < self.epsilon:
            return np.random.choice(feasible_uavs)
        else:
            # Get utilities for feasible UAVs
            uav_utilities = [self.utilities[uav.id if uav != 'local' else 'local'] for uav in feasible_uavs]
            return feasible_uavs[np.argmax(uav_utilities)]

    def epsilon_greedy_discounted_selection(self, feasible_uavs, current_time_step):
        """
        Simple epsilon-greedy selection with discounted update
        """


        # First check for unexplored options (action_count = 0)
        unexplored_options = [
            uav for uav in feasible_uavs 
            if self.action_counts[uav.id if uav != 'local' else 'local'] == 0
        ]
        
        # If there are unexplored options, randomly select one
        if unexplored_options:
            return np.random.choice(unexplored_options)


        if np.random.rand() < self.epsilon:
            return np.random.choice(feasible_uavs)
        else:
            # Get utilities for feasible UAVs
            uav_utilities = [self.utilities[uav.id if uav != 'local' else 'local'] for uav in feasible_uavs]
            return feasible_uavs[np.argmax(uav_utilities)]


    def epsilon_greedy_new_arm_selection(self, feasible_uavs, current_time_step):
        """
        Simple epsilon-greedy selection with new arm exploration
        """

        for uav in feasible_uavs:
            if uav != 'local':
                online_time = uav.get_online_time(current_time_step)
                if online_time == 1:
                    self.action_counts[uav.id] = 0
                    self.utilities[uav.id] = self.utilities_initial

        # First check for unexplored options (action_count = 0)
        unexplored_options = [
            uav for uav in feasible_uavs 
            if self.action_counts[uav.id if uav != 'local' else 'local'] == 0
        ]
        
        # If there are unexplored options, randomly select one
        if unexplored_options:
            return np.random.choice(unexplored_options)


        if np.random.rand() < self.epsilon:
            return np.random.choice(feasible_uavs)
        else:
            # Get utilities for feasible UAVs
            uav_utilities = [self.utilities[uav.id if uav != 'local' else 'local'] for uav in feasible_uavs]
            return feasible_uavs[np.argmax(uav_utilities)]


    def ucb_selection(self, feasible_uavs, current_time_step):
        """
        UCB   
        """

        # First check for unexplored options (action_count = 0)
        unexplored_options = [
            uav for uav in feasible_uavs 
            if self.action_counts[uav.id if uav != 'local' else 'local'] == 0
        ]
        
        # If there are unexplored options, randomly select one
        if unexplored_options:
            return np.random.choice(unexplored_options)
         
        # If no unexplored options, use UCB values
        ucb_values = [
            self.utilities[uav.id if uav != 'local' else 'local'] + 
            self.ucb_c * np.sqrt(np.log(current_time_step + 1) / (self.action_counts[uav.id if uav != 'local' else 'local'] + 0.1))
            for uav in feasible_uavs
        ]
        return feasible_uavs[np.argmax(ucb_values)]


    def ucb_discounted_selection(self, feasible_uavs, current_time_step):
        """
        UCB with discounted update
        """
        # First check for unexplored options (action_count = 0)
        unexplored_options = [
            uav for uav in feasible_uavs 
            if self.action_counts[uav.id if uav != 'local' else 'local'] == 0
        ]
        
        # If there are unexplored options, randomly select one
        if unexplored_options:
            return np.random.choice(unexplored_options)
         
        # If no unexplored options, use UCB values
        ucb_values = [
            self.utilities[uav.id if uav != 'local' else 'local'] + 
            self.ucb_c * np.sqrt(np.log(current_time_step + 1) / (self.action_counts[uav.id if uav != 'local' else 'local'] + 0.1))
            for uav in feasible_uavs
        ]
        return feasible_uavs[np.argmax(ucb_values)]

    def ucb_new_arm_selection(self, feasible_uavs, current_time_step):
        """
        UCB with new arm exploration
        """

        for uav in feasible_uavs:
            if uav != 'local':
                online_time = uav.get_online_time(current_time_step)
                if online_time == 1:
                    self.action_counts[uav.id] = 0
                    self.utilities[uav.id] = self.utilities_initial

        # First check for unexplored options (action_count = 0)
        unexplored_options = [
            uav for uav in feasible_uavs 
            if self.action_counts[uav.id if uav != 'local' else 'local'] == 0
        ]
        
        # If there are unexplored options, randomly select one
        if unexplored_options:
            return np.random.choice(unexplored_options)
         
        # If no unexplored options, use UCB values
        ucb_values = [
            self.utilities[uav.id if uav != 'local' else 'local'] + 
            self.ucb_c * np.sqrt(np.log(current_time_step + 1) / (self.action_counts[uav.id if uav != 'local' else 'local'] + 0.1))
            for uav in feasible_uavs
        ]
        return feasible_uavs[np.argmax(ucb_values)]
    
    
    def gmab_selection(self, feasible_uavs, current_time_step):
        """
        GMAB selection using softmax over preferences
        """
        if self.new_arm:
            for uav in feasible_uavs:
                if uav != 'local':
                    online_time = uav.get_online_time(current_time_step)
                    if online_time == 1:
                        self.preferences[uav.id] = 0.0



        # Get preferences for feasible UAVs
        prefs = np.array([self.preferences[uav.id if uav != 'local' else 'local'] for uav in feasible_uavs])
        
        # Compute softmax probabilities
        softmax_probs = np.exp(prefs)  
        softmax_probs /= np.sum(softmax_probs)
        
        # Select UAV based on softmax distribution
        selected_index = np.random.choice(len(feasible_uavs), p=softmax_probs)
        return feasible_uavs[selected_index]

    def thompson_sampling_selection(self, feasible_uavs, current_time_step):

        samples = {}
        for uav in feasible_uavs:
            key = uav.id if uav != 'local' else 'local'
            mean = self.ts_means[key]
            count = self.ts_counts[key]
            #std_dev = np.sqrt(self.ts_variances[key] / (count + 1))  # Add 1 to avoid div by 0
            std_dev = max(self.ts_std_dev_min, self.ts_variances[key]*np.exp(-self.ts_beta*count))
            samples[key] = np.random.normal(loc=mean, scale=std_dev)
        
        best_key = max(samples, key=samples.get)
        for uav in feasible_uavs:
            if (uav != 'local' and uav.id == best_key) or (uav == 'local' and best_key == 'local'):
                key = uav.id if uav != 'local' else 'local'
                self.ts_counts[key] += 1
                return uav

        
    def thompson_sampling_discounted_selection(self, feasible_uavs, current_time_step):

        samples = {}
        for uav in feasible_uavs:
            key = uav.id if uav != 'local' else 'local'
            mean = self.ts_means[key]
            count = self.ts_counts[key]
            #std_dev = np.sqrt(self.ts_variances[key] / (count + 1))  # Add 1 to avoid div by 0
            std_dev = max(self.ts_std_dev_min, self.ts_variances[key]*np.exp(-self.ts_beta*count))
            samples[key] = np.random.normal(loc=mean, scale=std_dev)
        
        best_key = max(samples, key=samples.get)
        for uav in feasible_uavs:
            if (uav != 'local' and uav.id == best_key) or (uav == 'local' and best_key == 'local'):
                key = uav.id if uav != 'local' else 'local'
                self.ts_counts[key] += 1
                return uav

    def thompson_sampling_new_arm_selection(self, feasible_uavs, current_time_step):

        for uav in feasible_uavs:
            if uav != 'local':
                online_time = uav.get_online_time(current_time_step)
                if online_time == 1:
                    self.ts_means[uav.id] = self.utilities_initial
                    self.ts_counts[uav.id] = 0
                    self.ts_variances[uav.id] = 1

        samples = {}
        for uav in feasible_uavs:
            key = uav.id if uav != 'local' else 'local'
            mean = self.ts_means[key]
            count = self.ts_counts[key]
            #std_dev = np.sqrt(self.ts_variances[key] / (count + 1))  # Add 1 to avoid div by 0
            std_dev = max(self.ts_std_dev_min, self.ts_variances[key]*np.exp(-self.ts_beta*count))
            samples[key] = np.random.normal(loc=mean, scale=std_dev)
        
        best_key = max(samples, key=samples.get)
        for uav in feasible_uavs:
            if (uav != 'local' and uav.id == best_key) or (uav == 'local' and best_key == 'local'):
                key = uav.id if uav != 'local' else 'local'
                self.ts_counts[key] += 1
                return uav

    def context_ucb_selection(self, feasible_uavs, current_time_step):
        if not feasible_uavs:
            return 'local'

        ctx_to_uavs = self._ctx_to_uavs(feasible_uavs)
        if not ctx_to_uavs:
            return 'local'

        # --- 1) Unseen-bin pre-check (forced exploration) ---
        unseen = [idx for idx in ctx_to_uavs.keys()
                if self.context_counts[idx[0], idx[1], idx[2]] == 0]
        if unseen:
            chosen_idx = unseen[np.random.randint(len(unseen))]
            u = self._pick_uav_in_bin(ctx_to_uavs, chosen_idx)
            self.selected_context_idx = chosen_idx
            self.selected_uav = getattr(u, 'id', 'local')
            return u  # no local comparison here by design

        # --- 2) Standard UCB once all present bins have >=1 sample ---
        best_idx, best_u, best_score = None, None, -np.inf
        for idx, uavs in ctx_to_uavs.items():
            s = self._ctx_ucb(idx, current_time_step)  # your UCB over (i,j,k)
            if s > best_score:
                best_score = s
                best_idx = idx
                best_u = self._pick_uav_in_bin(ctx_to_uavs, idx)

        # Now compare with local
        local_ucb = self.utilities.get('local', 0.0) + \
            self.ucb_c * np.sqrt(np.log(current_time_step + 1) /
                                (self.action_counts.get('local', 0) + 0.1))
        if (best_u is None) or (local_ucb >= best_score):
            self.selected_context_idx = None
            return 'local'

        self.selected_context_idx = best_idx
        self.context_counts[best_idx] += 1
        self.selected_uav = getattr(best_u, 'id', 'local')
        return best_u

    def context_ucb_tile_selection(self, feasible_uavs, current_time_step):
        if not feasible_uavs:
            self.selected_tile_indices = None
            self.selected_uav = 'local'
            return 'local'

        self.selected_context_idx = None

        non_local = [u for u in feasible_uavs if u != 'local']
        if not non_local:
            self.selected_tile_indices = None
            self.selected_uav = 'local'
            return 'local'

        tile_cache = {}
        unexplored = []
        for uav in non_local:
            indices = self._tile_indices_for_uav(uav)
            idx_array = np.asarray(indices, dtype=int)
            tile_cache[uav.id] = idx_array
            if np.any(self.tile_visit_counts[idx_array] == 0):
                unexplored.append(uav)

        if unexplored:
            chosen = np.random.choice(unexplored)
            self.selected_tile_indices = tile_cache[chosen.id]
            self.tile_visit_counts[self.selected_tile_indices] += 1
            self.selected_uav = chosen.id
            return chosen

        log_term = np.log(current_time_step + 1)
        best_score = -np.inf
        best_uav = None

        for uav in non_local:
            idx_array = tile_cache[uav.id]
            estimate = self._tile_action_value(idx_array)
            mean_count = np.mean(self.tile_visit_counts[idx_array])
            count = max(mean_count, 1e-6)
            bonus = self.ucb_c * np.sqrt(log_term / (count + 1e-9))
            score = estimate + bonus
            if score > best_score:
                best_score = score
                best_uav = uav

        local_visits = self.action_counts.get('local', 0)
        local_score = self.utilities.get('local', 0.0) + self.ucb_c * np.sqrt(
            np.log(current_time_step + 1) / (local_visits + 0.1)
        )

        if best_uav is None or local_score >= best_score:
            self.selected_tile_indices = None
            self.selected_uav = 'local'
            return 'local'

        self.selected_tile_indices = tile_cache[best_uav.id]
        self.tile_visit_counts[self.selected_tile_indices] += 1
        self.selected_uav = best_uav.id
        return best_uav

    def random_selection(self, feasible_uavs, current_time_step):
        return np.random.choice(feasible_uavs)

    def local_selection(self, feasible_uav, current_time_step):
        return 'local'

    def closest_selection(self, feasible_uavs, current_time_step):
        """
        Select the closest UAV from the feasible set based on Euclidean distance.
        
        Args:
            feasible_uavs (list): List of feasible UAV objects
            current_time_step (int): Current simulation time step (unused but kept for consistency)
            
        Returns:
            UAV: The closest feasible UAV
        """
        return min(feasible_uavs, key=lambda uav: self.calculate_distance(uav.position) if uav !='local'else np.inf)

    def propose_task(self, uavs, current_time_step):
        """
        Propose a task to the most suitable UAV based on LoS and utility, or compute locally.

        Args:
            uavs (list): List of UAV objects in the environment.
            current_time_step (int): Current simulation time step.
            debug (object, optional): Debug object for logging.

        Returns:
            dict: Proposal containing the selected UAV and task details, or an empty dict if computing locally.
        """

        self.current_time_step = current_time_step
        
        #Debug for GD's postion
        if self.debug_mode["debug_gd_position"]:
            print(f"\nTime Step {self.current_time_step} - GD {self.id} - Position: {self.position}")

        #Debug for GD's task
        if self.debug_mode["debug_gd_task"]:
            print(f"\nTime Step {self.current_time_step} - GD {self.id} - task:"
                f"\n size: {self.task_size}"
                f"\n compute cycles: {self.compute_cycles}"
                f"\n local time: {self.local_time}"
                f"\n local energy: {self.energy_local}"
                )



        feasible_uavs = self.create_feasible_set(uavs)

        #Debug for set of feasible UAVs
        if self.debug_mode["debug_gd_proposals"]:
            feasible_labels = [uav.id if uav != 'local' else 'local' for uav in feasible_uavs]
            print(f"\nTime Step {self.current_time_step} - GD {self.id} - feasible UAVs: {feasible_labels}")


        if feasible_uavs:
            selected_uav = self.select_uav(feasible_uavs, current_time_step)
            
            #Debug for selected UAV
            if self.debug_mode["debug_gd_proposals"]:
                selected_label = selected_uav if selected_uav == 'local' else getattr(selected_uav, 'id', selected_uav)
                print(f"\nTime Step {self.current_time_step} - GD {self.id} - selected UAV: {selected_label}")


            # Handle local computation case
            if selected_uav == 'local':
                self.action_counts['local'] += 1
                self.selected_uav = 'local'

                self.time_execution = self.time_local
                self.energy_execution = self.energy_local

                return {}
            
            # Handle UAV case
            self.action_counts[selected_uav.id] += 1
            self.selected_uav = selected_uav.id
            


            channel_gain = self.calculate_channel_gain(selected_uav.position)
            
            proposal = {
                'uav': selected_uav,
                'task_size': self.task_size,
                'compute_cycles': self.compute_cycles,
                'cpu_frequency': self.cpu_freq,
                'kappa': self.kappa,
                'transmit_power': self.transmit_power,
                'channel_gain': channel_gain,
                'noise_power': self.noise_power,
                'static_power': self.static_power
            }

            return proposal
        else:
            return {}

    def update_utility(self, uav, allocated_bandwidth, allocated_cpu_freq, 
                      uav_id, uav_position, current_time_step):
        """
        Modified utility update with GMAB preference updates
        """
        if uav_id != self.selected_uav and self.debug_mode["debug_gd_utility"]:
            print(f"\nTime Step {self.current_time_step} - GD {self.id} - Warning: uav_id {uav_id} != selected_uav {self.selected_uav}")

        #Debug for GD's Utility 
        if self.debug_mode["debug_gd_utility"]:
            print(f"\nTime Step {self.current_time_step} - GD {self.id}  is accepted by UAV {uav_id} with:" 
            f"\n  Allocated Bandwidth : {allocated_bandwidth:.2e} Hz"
            f"\n  AllocatedCPU Frequency : {allocated_cpu_freq:.2e} Hz"
            )
        
        self.time_computation_offload = self.task_size * self.compute_cycles / allocated_cpu_freq

        channel_gain = self.calculate_channel_gain(uav_position)
        self.channel_rate = allocated_bandwidth * np.log2(
            1 + (channel_gain * self.transmit_power) / 
            (allocated_bandwidth * self.noise_power)
        )
        self.time_communication_offload = self.task_size / self.channel_rate
        self.time_offload = self.time_communication_offload + self.time_computation_offload
        self.time_execution = self.time_offload
        
        self.energy_communication_offload = self.transmit_power * self.time_communication_offload
        self.energy_static_offload = self.static_power * self.time_computation_offload
        self.energy_offload = self.energy_communication_offload + self.energy_static_offload
        self.energy_execution = self.energy_offload
        self.utility = self.energy_local - self.energy_offload


        #Debug for GD's Utility 
        if self.debug_mode["debug_gd_utility"]:
            print(f"\n Energy: {self.energy_execution}" 
            f"\n  Time : {self.time_execution} Hz"
            f"\n  Utility : {self.utility} Hz"
            )
        # Update running average reward
        self.reward_count += 1
        self.running_avg_reward += (self.utility - self.running_avg_reward) / self.reward_count

        #Debug for GD's Utility 
        if self.debug_mode["debug_gd_utility"]:
            print(f"\n Old expected Utility for UAV {uav_id} : {self.utilities[uav_id]}")

        if self.selection_mode == "gmab":
            self.update_preferences(uav_id, self.utility)
        elif self.selection_mode == "context_ucb":
            self.update_context_utility(self.utility)
        elif self.selection_mode == "context_ucb_tile":
            self.update_tile_context_utility(self.utility)
        elif self.selection_mode == "thompson":
            self.update_thompson_sampling_mean(uav_id, self.utility)
        elif self.selection_mode == "thompson_discounted":
            self.update_thompson_sampling_mean_discounted(uav_id, self.utility)
        elif self.selection_mode == "thompson_new_arm":
            self.update_thompson_sampling_mean_discounted(uav_id, self.utility)
        elif self.selection_mode == "epsilon_greedy":
            self.update_utility_estimation(uav_id, self.utility)
        elif self.selection_mode == "epsilon_greedy_discounted":
            self.update_utility_estimation_discounted(uav_id, self.utility)
        elif self.selection_mode == "epsilon_greedy_new_arm":
            self.update_utility_estimation_discounted(uav_id, self.utility)
        elif self.selection_mode == "ucb":
            self.update_utility_estimation(uav_id, self.utility)
        elif self.selection_mode == "ucb_discounted":
            self.update_utility_estimation_discounted(uav_id, self.utility)
        elif self.selection_mode == "ucb_new_arm":
            self.update_utility_estimation_discounted(uav_id, self.utility)

        #Debug for GD's Utility 
        if self.debug_mode["debug_gd_utility"]:
            print(f"\n New expected Utility for UAV {uav_id} : {self.utilities[uav_id]}")

    def update_utility_estimation(self, uav_id, reward):
        self.utilities[uav_id] += 1/self.action_counts[uav_id] * (reward - self.utilities[uav_id])

    def update_utility_estimation_discounted(self, uav_id, reward):
        self.utilities[uav_id] += self.discount_beta * (reward - self.utilities[uav_id])

    def update_thompson_sampling_mean(self, uav_id, reward):
        self.ts_means[uav_id] += 1/self.ts_counts[uav_id] * (reward - self.ts_means[uav_id])

    def update_thompson_sampling_mean_discounted(self, uav_id, reward):
        self.ts_means[uav_id] += self.discount_beta * (reward - self.ts_means[uav_id])

    def update_preferences(self, selected_uav_id, reward):
        """
        Update preferences using GMAB algorithm
        """
        # Calculate reward difference from average
        delta = reward - self.running_avg_reward
        
        # Compute current softmax probabilities for all options
        all_prefs = np.array(list(self.preferences.values()))
        probs = np.exp(all_prefs)
        probs /= np.sum(probs)
        
        # Convert probs back to dictionary
        probs_dict = {k: v for k, v in zip(self.preferences.keys(), probs)}
        
        # Update selected UAV's preference
        self.preferences[selected_uav_id] += self.learning_rate * delta * (1 - probs_dict[selected_uav_id])
        
        # Update preferences for non-selected UAVs
        for n in self.preferences.keys():
            if n != selected_uav_id:
                self.preferences[n] -= self.learning_rate * delta * probs_dict[n]

    def update_context_utility(self, reward):
        if self.selected_context_idx is not None:
            i, j, k = self.selected_context_idx
            self.context_utility[i, j, k] += self.discount_beta * (reward - self.context_utility[i, j, k] )
            


    def update_tile_context_utility(self, reward):
        if self.selected_tile_indices is None:
            return
        if self.selected_uav == 'local':
            return
        idx = np.asarray(self.selected_tile_indices, dtype=int)
        if idx.size == 0:
            return
        weights = self.tile_ucb_weights
        estimate = np.sum(weights[idx]) / idx.size
        alpha = self.discount_beta 
        alpha = alpha / idx.size
        weights[idx] += alpha * (reward - estimate)

    def update_utility_rejection(self):
        """
        Update utility when a proposal is rejected.
        Sets a random negative utility between -0.1 and -0.01.
        
        Args:
            debug (object, optional): Debug object for logging.
        """

         #Debug for GD's Utility 
        if self.debug_mode["debug_gd_utility"]:
            print(f"\nTime Step {self.current_time_step} - GD {self.id}  was rejected by UAV {self.selected_uav}")

        if self.negative_rewards:
            # Generate random negative utility between -0.1 and -0.01
            self.utility = np.random.uniform(-0.01, -0.001)
        else:
            self.utility = 0
        
        #Debug for GD's Utility 
        if self.debug_mode["debug_gd_utility"]:
            print(f"\n Utility: {self.utility}")
            print(f"\n Old expected Utility for UAV {self.selected_uav} : {self.utilities[self.selected_uav]}")

        uav_id = self.selected_uav

        if self.selection_mode == "gmab":
            self.update_preferences(uav_id, self.utility)
        elif self.selection_mode == "context_ucb":
            self.update_context_utility(self.utility)
        elif self.selection_mode == "context_ucb_tile":
            self.update_tile_context_utility(self.utility)
        elif self.selection_mode == "thompson":
            self.update_thompson_sampling_mean(uav_id, self.utility)
        elif self.selection_mode == "thompson_discounted":
            self.update_thompson_sampling_mean_discounted(uav_id, self.utility)
        elif self.selection_mode == "thompson_new_arm":
            self.update_thompson_sampling_mean_discounted(uav_id, self.utility)
        elif self.selection_mode == "epsilon_greedy":
            self.update_utility_estimation(uav_id, self.utility)
        elif self.selection_mode == "epsilon_greedy_discounted":
            self.update_utility_estimation_discounted(uav_id, self.utility)
        elif self.selection_mode == "epsilon_greedy_new_arm":
            self.update_utility_estimation_discounted(uav_id, self.utility)
        elif self.selection_mode == "ucb":
            self.update_utility_estimation(uav_id, self.utility)
        elif self.selection_mode == "ucb_discounted":
            self.update_utility_estimation_discounted(uav_id, self.utility)
        elif self.selection_mode == "ucb_new_arm":
            self.update_utility_estimation_discounted(uav_id, self.utility)
        #Debug for GD's Utility 
        if self.debug_mode["debug_gd_utility"]:
            print(f"\n New expected Utility for UAV {self.selected_uav} : {self.utilities[self.selected_uav]}")

        self.time_execution = self.time_local
        self.energy_execution = self.energy_local

        # Update running average reward
        self.reward_count += 1
        self.running_avg_reward += (self.utility - self.running_avg_reward) / self.reward_count

        



