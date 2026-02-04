import numpy as np

def _clip_to_area(xy, area_size):
    """Clip 2D coordinates to stay within [0, width] x [0, height]."""
    w, h = area_size
    xy[:, 0] = np.clip(xy[:, 0], 0, w)
    xy[:, 1] = np.clip(xy[:, 1], 0, h)
    return xy

def generate_random_walk_over_time(start_positions, time_steps, step_size, area_size):
    """
    Generate positions over time using a 2D random walk with fixed step size per step.

    Movement options each step: stay, or move 1 step in +/-x or +/-y direction.

    Args:
        start_positions (np.ndarray): (N, 3) starting positions; z is fixed and preserved.
        time_steps (int): Number of time steps to generate (>=1). Output includes t=0..time_steps-1.
        step_size (float): Step size per time step in meters.
        area_size (tuple): (width, height) area bounds.

    Returns:
        np.ndarray: (time_steps, N, 3) positions over time.
    """
    N = start_positions.shape[0]
    traj = np.zeros((time_steps, N, 3), dtype=float)
    traj[0] = start_positions
    z = start_positions[:, 2:3]

    # Possible moves: stay, +/-x, +/-y
    moves = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [-1.0, 0.0],
            [0.0, 1.0],
            [0.0, -1.0],
        ]
    ) * float(step_size)

    rng = np.random.default_rng()
    width, height = area_size
    for t in range(1, time_steps):
        prev_xy = traj[t - 1, :, :2]
        # Sample a move per agent
        idx = rng.integers(0, len(moves), size=N)
        step = moves[idx]
        new_xy = prev_xy + step
        # Clip to area bounds
        new_xy = _clip_to_area(new_xy, area_size=(width, height))
        traj[t, :, :2] = new_xy
        traj[t, :, 2:] = z
    return traj

def _generate_cluster_centers(area_size, num_centers, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    width, height = area_size
    centers = np.stack([
        rng.uniform(0, width, size=num_centers),
        rng.uniform(0, height, size=num_centers)
    ], axis=1)
    return centers

def _sample_points_near_centers(centers, num_points, spread, area_size, height, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    num_centers = centers.shape[0]
    # Assign each point to a random center
    assignments = rng.integers(0, num_centers, size=num_points)
    xy = centers[assignments] + rng.normal(loc=0.0, scale=spread, size=(num_points, 2))
    xy = _clip_to_area(xy, area_size)
    pos = np.hstack([xy, np.full((num_points, 1), height)])
    return pos, assignments

def generate_gd_grouping_trajectories(num_gds, time_steps, area_size, gd_height, step_size,
                                      num_centers=3, cluster_spread=50.0, rng=None):
    """
    Generate GD trajectories with clustering behavior:
    - Start near one of several random centers (Gaussian around center).
    - Move toward a randomly chosen target center (different from current),
      at most one step per timestep (step_size). Upon arrival, choose a new target center.
    """
    if rng is None:
        rng = np.random.default_rng()

    centers = _generate_cluster_centers(area_size, max(1, int(num_centers)), rng=rng)
    start_pos, start_assign = _sample_points_near_centers(centers, num_gds, cluster_spread, area_size, gd_height, rng=rng)

    traj = np.zeros((time_steps, num_gds, 3), dtype=float)
    traj[0] = start_pos

    def _sample_point_near(center_xy, spread):
        xy = center_xy + rng.normal(loc=0.0, scale=spread, size=(2,))
        xy = _clip_to_area(xy.reshape(1, 2), area_size).reshape(2,)
        return xy

    # For each GD, choose an initial target center (different from start if possible)
    target_idx = np.empty(num_gds, dtype=int)
    target_points = np.zeros((num_gds, 2), dtype=float)
    for i in range(num_gds):
        if centers.shape[0] == 1:
            target_idx[i] = 0
        else:
            choices = [c for c in range(centers.shape[0]) if c != start_assign[i]]
            target_idx[i] = rng.choice(choices)
        target_points[i] = _sample_point_near(centers[target_idx[i]], cluster_spread)

    for t in range(1, time_steps):
        prev_xy = traj[t - 1, :, :2]
        new_xy = prev_xy.copy()
        for i in range(num_gds):
            # Move toward a random target point near the assigned center
            target = target_points[i]
            vec = target - prev_xy[i]
            dist = np.linalg.norm(vec)
            if dist <= step_size or dist == 0:
                # Arrived: pick a new different target center and a random point near it
                if centers.shape[0] == 1:
                    # Only one center: pick a fresh random point near it
                    target_points[i] = _sample_point_near(centers[0], cluster_spread)
                else:
                    choices = [c for c in range(centers.shape[0]) if c != target_idx[i]]
                    target_idx[i] = rng.choice(choices)
                    target_points[i] = _sample_point_near(centers[target_idx[i]], cluster_spread)
                # No movement this step if arrived (or re-choose next step)
            else:
                step_vec = (vec / dist) * step_size
                new_xy[i] = prev_xy[i] + step_vec
        new_xy = _clip_to_area(new_xy, area_size)
        traj[t, :, :2] = new_xy
        traj[t, :, 2] = gd_height

    return traj


def generate_gd_grouping_trajectories_with_centers(num_gds, time_steps, area_size, gd_height, step_size,
                                                   num_centers=3, cluster_spread=50.0, rng=None):
    """
    Variant of grouping trajectory generator that also returns the cluster centers used.

    Returns:
        (traj, centers)
        traj: (T, K, 3)
        centers: (C, 2) XY positions of centers
    """
    if rng is None:
        rng = np.random.default_rng()

    centers = _generate_cluster_centers(area_size, max(1, int(num_centers)), rng=rng)
    start_pos, start_assign = _sample_points_near_centers(centers, num_gds, cluster_spread, area_size, gd_height, rng=rng)

    traj = np.zeros((time_steps, num_gds, 3), dtype=float)
    traj[0] = start_pos

    def _sample_point_near(center_xy, spread):
        xy = center_xy + rng.normal(loc=0.0, scale=spread, size=(2,))
        xy = _clip_to_area(xy.reshape(1, 2), area_size).reshape(2,)
        return xy

    target_idx = np.empty(num_gds, dtype=int)
    target_points = np.zeros((num_gds, 2), dtype=float)
    for i in range(num_gds):
        if centers.shape[0] == 1:
            target_idx[i] = 0
        else:
            choices = [c for c in range(centers.shape[0]) if c != start_assign[i]]
            target_idx[i] = rng.choice(choices)
        target_points[i] = _sample_point_near(centers[target_idx[i]], cluster_spread)

    for t in range(1, time_steps):
        prev_xy = traj[t - 1, :, :2]
        new_xy = prev_xy.copy()
        for i in range(num_gds):
            target = target_points[i]
            vec = target - prev_xy[i]
            dist = np.linalg.norm(vec)
            if dist <= step_size or dist == 0:
                if centers.shape[0] == 1:
                    target_points[i] = _sample_point_near(centers[0], cluster_spread)
                else:
                    choices = [c for c in range(centers.shape[0]) if c != target_idx[i]]
                    target_idx[i] = rng.choice(choices)
                    target_points[i] = _sample_point_near(centers[target_idx[i]], cluster_spread)
            else:
                step_vec = (vec / dist) * step_size
                new_xy[i] = prev_xy[i] + step_vec
        new_xy = _clip_to_area(new_xy, area_size)
        traj[t, :, :2] = new_xy
        traj[t, :, 2] = gd_height

    return traj, centers

def generate_uav_states(num_uavs, time_steps, online_duration_min, online_duration_max, 
                       offline_duration_min, offline_duration_max):
    """
    Generate initial counters for UAV online/offline states with different durations per UAV.

    Args:
        num_uavs (int): Number of UAVs.
        time_steps (int): Total number of time steps.
        online_duration_min (int): Minimum duration for which a UAV is online.
        online_duration_max (int): Maximum duration for which a UAV is online.
        offline_duration_min (int): Minimum duration for which a UAV is offline.
        offline_duration_max (int): Maximum duration for which a UAV is offline.

    Returns:
        np.ndarray: UAV states over time (time_steps x num_uavs).
    """
    # Generate random durations for each UAV
    online_durations = np.random.randint(online_duration_min, online_duration_max + 1, size=num_uavs)
    offline_durations = np.random.randint(offline_duration_min, offline_duration_max + 1, size=num_uavs)
    
    # Initialize counters for each UAV
    uav_counters = np.random.randint(0, online_durations + offline_durations, size=num_uavs)
    
    # Array to store online/offline states for each UAV over time
    uav_states = np.zeros((time_steps, num_uavs), dtype=bool)

    # Populate the online/offline states
    for t in range(time_steps):
        for uav_idx in range(num_uavs):
            # Determine if the UAV is online or offline
            total_cycle = online_durations[uav_idx] + offline_durations[uav_idx]
            is_online = uav_counters[uav_idx] < online_durations[uav_idx]
            uav_states[t, uav_idx] = is_online

            # Increment the counter and reset if it exceeds the cycle duration
            uav_counters[uav_idx] = (uav_counters[uav_idx] + 1) % total_cycle

    return uav_states

def _sample_uav_task_size(params, rng):
    """Sample UAV task size using params. Falls back to fixed if min/max missing."""
    if "uav_task_size_min" in params and "uav_task_size_max" in params:
        return rng.uniform(params["uav_task_size_min"], params["uav_task_size_max"])
    # Fallback to fixed value
    return params["uav_task_size_fixed"]

def _sample_uav_compute_cycles(params, rng):
    """Sample UAV compute cycles using provided min/max (uniform)."""
    return rng.uniform(params["uav_compute_cycles_min"], params["uav_compute_cycles_max"])

def generate_uav_stationary_trajectories(uav_states, area_size, uav_height, charging_station_xy=(0.0, 0.0)):
    """
    Create UAV trajectories where each UAV stays at a random location during each online period,
    and moves to the charging station during offline periods.

    Args:
        uav_states (np.ndarray): (T, M) boolean online/offline states.
        area_size (tuple): (width, height) of the area.
        uav_height (float): altitude for UAVs (z).
        charging_station_xy (tuple): (x, y) for charging base.

    Returns:
        np.ndarray: (T, M, 3) UAV positions over time.
    """
    T, M = uav_states.shape
    traj = np.zeros((T, M, 3), dtype=float)
    rng = np.random.default_rng()
    width, height = area_size
    base = np.array([charging_station_xy[0], charging_station_xy[1], uav_height], dtype=float)

    for m in range(M):
        current_pos = base.copy()
        for t in range(T):
            online = bool(uav_states[t, m])
            if online:
                # If starting online or coming from offline, choose a new random spot
                if t == 0 or not uav_states[t - 1, m]:
                    x = rng.uniform(0, width)
                    y = rng.uniform(0, height)
                    current_pos = np.array([x, y, uav_height], dtype=float)
                # Else: remain at current_pos
            else:
                # Offline: at base
                current_pos = base.copy()
            traj[t, m] = current_pos
    return traj

def generate_uav_static_trajectories(uav_states, area_size, uav_height):
    """
    Generate static trajectories for UAVs.
    """
    T, M = uav_states.shape
    traj = np.zeros((T, M, 3), dtype=float)
    rng = np.random.default_rng()
    for m in range(M):
        current_pos = np.array([rng.uniform(0, area_size[0]), rng.uniform(0, area_size[1]), uav_height], dtype=float)
        for t in range(T): 
            traj[t, m] = current_pos
    return traj

def generate_uav_tasks_over_time(uav_states, params):
    """
    Generate per-timestep UAV task size and compute cycles, constant within each online period,
    refreshed at the start of each new online period. Values persist during offline segments
    (they are unused while offline).

    Args:
        uav_states (np.ndarray): (T, M) boolean online/offline states.
        params (dict): Simulation params.

    Returns:
        (np.ndarray, np.ndarray): (T, M) task sizes, (T, M) compute cycles
    """
    T, M = uav_states.shape
    sizes = np.zeros((T, M), dtype=float)
    cycles = np.zeros((T, M), dtype=float)
    rng = np.random.default_rng()

    for m in range(M):
        current_size = 0.0
        current_cycles = 0.0
        for t in range(T):
            if uav_states[t, m] and (t == 0 or not uav_states[t - 1, m]):
                # Start of a new online period: sample fresh profile
                current_size = _sample_uav_task_size(params, rng)
                current_cycles = _sample_uav_compute_cycles(params, rng)
            # Persist current values (also across offline for simplicity)
            sizes[t, m] = current_size
            cycles[t, m] = current_cycles
    return sizes, cycles

def generate_uav_tasks_static(uav_states, params):
    """
    Generate the tasks for the UAVs using a normal distribution.

    Args:
        num_uavs (int): Number of ground devices (UAVs).
        uav_task_size_fixed (float): Fixed task size for UAVs.
        uav_compute_cycles_mean (float): Mean compute cycles per bit for UAV tasks.
        uav_compute_cycles_std (float): Standard deviation of compute cycles per bit for UAV tasks.
        uav_compute_cycles_min (float): Minimum compute cycles per bit for UAV tasks.
        uav_compute_cycles_max (float): Maximum compute cycles per bit for UAV tasks.

    Returns:
        tuple: (task_sizes, compute_cycles) lists for UAVs.
    """

    T, M = uav_states.shape
    sizes = np.zeros((T, M), dtype=float)
    cycles = np.zeros((T, M), dtype=float)
    rng = np.random.default_rng()

    for m in range(M):
        current_size = _sample_uav_task_size(params, rng)
        current_cycles = _sample_uav_compute_cycles(params, rng)
        for t in range(T):
            sizes[t, m] = current_size
            cycles[t, m] = current_cycles
    return sizes, cycles

def generate_gd_tasks(num_gds, gd_task_size_mean, gd_task_size_std, gd_task_size_min, gd_task_size_max, 
                     gd_compute_cycles_mean, gd_compute_cycles_std, gd_compute_cycles_min, gd_compute_cycles_max,
                     gd_task_types, gd_task_type_one_size, gd_task_type_two_size, gd_task_type_three_size, gd_task_type_compute_cycles_mean, gd_task_type_compute_cycles_std, gd_task_type_compute_cycles_min,
    gd_task_type_compute_cycles_max):
    """
    Generate the tasks for the GDs. If `gd_task_types` is False, sample task sizes
    and compute cycles from a uniform distribution within the provided min/max bounds.

    Args:
        num_gds (int): Number of ground devices (GDs).
        gd_task_size_mean (float): Mean task size for GDs.
        gd_task_size_std (float): Standard deviation of task size for GDs.
        gd_task_size_min (float): Minimum task size for GDs.
        gd_task_size_max (float): Maximum task size for GDs.
        gd_compute_cycles_mean (float): Mean compute cycles per bit for GD tasks.
        gd_compute_cycles_std (float): Standard deviation of compute cycles per bit for GD tasks.
        gd_compute_cycles_min (float): Minimum compute cycles per bit for GD tasks.
        gd_compute_cycles_max (float): Maximum compute cycles per bit for GD tasks.
        gd_task_types (bool): Whether to use task types.
        gd_task_type_one_size (float): Size of task type one.
        gd_task_type_two_size (float): Size of task type two.
        gd_task_type_three_size (float): Size of task type three.
        gd_task_type_one_compute_cycles (float): Compute cycles for task type one.
        gd_task_type_two_compute_cycles (float): Compute cycles for task type two.
        gd_task_type_three_compute_cycles (float): Compute cycles for task type three.
    Returns:
        tuple: (task_sizes, compute_cycles) lists for GDs.
    """
    if gd_task_types:
        # Assign a type to each GD
        types = np.random.choice([1, 2, 3], size=num_gds, p=[0.4, 0.3, 0.3])
        gd_task_sizes = np.zeros(num_gds)
        gd_task_sizes[types == 1] = gd_task_type_one_size
        gd_task_sizes[types == 2] = gd_task_type_two_size
        gd_task_sizes[types == 3] = gd_task_type_three_size
        #gd_compute_cycles = np.random.uniform(gd_compute_cycles_min, gd_compute_cycles_max, num_gds)
        gd_compute_cycles = np.clip(
            np.random.normal(gd_task_type_compute_cycles_mean, gd_task_type_compute_cycles_std, num_gds),
            a_min=gd_task_type_compute_cycles_min,
            a_max=gd_task_type_compute_cycles_max,
        )
    else:   
        # Uniformly sample within [min, max]
        gd_task_sizes = np.random.uniform(gd_task_size_min, gd_task_size_max, num_gds)
        gd_compute_cycles = np.random.uniform(gd_compute_cycles_min, gd_compute_cycles_max, num_gds)

  

    return gd_task_sizes, gd_compute_cycles

def generate_uav_bandwidth(num_uavs, uav_bandwidth_max, uav_bandwidth_min):
    """
    Generate per-UAV bandwidths uniformly at random.

    Args:
        num_uavs (int): Number of UAVs.
        uav_bandwidth_max (float): Upper bound (Hz).
        uav_bandwidth_min (float): Lower bound (Hz).

    Returns:
        np.ndarray: Array of shape (num_uavs,) with bandwidths in [min, max].
    """
    uav_bandwidth = np.random.uniform(uav_bandwidth_min, uav_bandwidth_max, num_uavs)

    return uav_bandwidth


def generate_simulation_data(modes, params):
    """
    Generate all simulation data using the provided parameters.

    Args:
        params (dict): Dictionary containing all simulation parameters.

    Returns:
        tuple: All generated simulation data (uav_positions, gd_positions, uav_states, 
               uav_task_sizes, uav_compute_cycles, gd_task_sizes, gd_compute_cycles)
    """
    time_steps = params["time_steps"]

    # Generate UAV states with new parameters (needed for trajectories and task profiles)
    uav_states = None
    if modes["uav_offline_mode"]:
        # Generate UAV states with online/offline times
        uav_states = generate_uav_states(
            num_uavs=params["num_uavs"],
            time_steps=time_steps,
            online_duration_min=params["online_duration_min"],
            online_duration_max=params["online_duration_max"],
            offline_duration_min=params["offline_duration_min"],
            offline_duration_max=params["offline_duration_max"]
        )
    else:
        # Generate UAV states with all online
        uav_states = np.ones((time_steps, params["num_uavs"]), dtype=bool)   

    uav_positions = None
    if modes["uav_movement_mode"] == "static":
        # UAV trajectories: static at one position
        uav_positions = generate_uav_static_trajectories(
            uav_states=uav_states,
            area_size=params["area_size"],
            uav_height=params["uav_height"],
        )
    else:  
        # UAV trajectories: stationary during online at random spot; offline at charging base
        charging_xy = params.get("charging_station_xy", (0.0, 0.0))
        uav_positions = generate_uav_stationary_trajectories(
            uav_states=uav_states,
            area_size=params["area_size"],
            uav_height=params["uav_height"],
            charging_station_xy=charging_xy,
        )

    # GD positions: modes - static, random, grouping
    gd_step_size = params.get("gd_step_size", 0.0)
    movement_mode = modes.get("gd_movement_mode", "random")  # "static" | "random" | "grouping"
    if movement_mode == "static":
        gd_positions0 = np.hstack(
            (
                np.random.uniform(low=[0, 0], high=params["area_size"], size=(params["num_gds"], 2)),
                np.full((params["num_gds"], 1), params["gd_height"]),
            )
        )
        gd_positions = np.repeat(gd_positions0[np.newaxis, :, :], time_steps, axis=0)
    elif movement_mode == "grouping":
        num_centers = params.get("gd_group_num_centers", 3)
        cluster_spread = params.get("gd_cluster_spread", 50.0)
        step_sz = gd_step_size if gd_step_size and gd_step_size > 0 else 1.0
        gd_positions = generate_gd_grouping_trajectories(
            num_gds=params["num_gds"],
            time_steps=time_steps,
            area_size=params["area_size"],
            gd_height=params["gd_height"],
            step_size=step_sz,
            num_centers=num_centers,
            cluster_spread=cluster_spread,
        )
    else:
        # random walk (default)
        gd_positions0 = np.hstack(
            (
                np.random.uniform(low=[0, 0], high=params["area_size"], size=(params["num_gds"], 2)),
                np.full((params["num_gds"], 1), params["gd_height"]),
            )
        )
        step_sz = gd_step_size if gd_step_size and gd_step_size > 0 else 1.0
        gd_positions = generate_random_walk_over_time(
            start_positions=gd_positions0,
            time_steps=time_steps,
            step_size=step_sz,
            area_size=params["area_size"],
        )


    uav_task_sizes = None
    uav_compute_cycles = None
    if modes["uav_task_changing"]:
        # Generate UAV task profiles over time (constant within online durations)
        uav_task_sizes, uav_compute_cycles = generate_uav_tasks_over_time(
            uav_states=uav_states,
            params=params,
        )
    else:
        uav_task_sizes, uav_compute_cycles = generate_uav_tasks_static(
            uav_states=uav_states,
            params=params,
        )

    # Generate GD tasks
    gd_task_sizes, gd_compute_cycles = generate_gd_tasks(
        num_gds=params["num_gds"],
        gd_task_size_mean=params["gd_task_size_mean"],
        gd_task_size_std=params["gd_task_size_std"],
        gd_task_size_min=params["gd_task_size_min"],
        gd_task_size_max=params["gd_task_size_max"],
        gd_compute_cycles_mean=params["gd_compute_cycles_mean"],
        gd_compute_cycles_std=params["gd_compute_cycles_std"],
        gd_compute_cycles_min=params["gd_compute_cycles_min"],
        gd_compute_cycles_max=params["gd_compute_cycles_max"],
        gd_task_types=modes["gd_task_types"],
        gd_task_type_one_size=params["gd_task_type_one_size"],
        gd_task_type_two_size=params["gd_task_type_two_size"],
        gd_task_type_three_size=params["gd_task_type_three_size"],
        gd_task_type_compute_cycles_mean=params["gd_task_type_compute_cycles_mean"],
        gd_task_type_compute_cycles_std=params["gd_task_type_compute_cycles_std"],
        gd_task_type_compute_cycles_min=params["gd_task_type_compute_cycles_min"],
        gd_task_type_compute_cycles_max=params["gd_task_type_compute_cycles_max"],
    )

    uav_bandwidth = generate_uav_bandwidth(
        params["num_uavs"],
        params["uav_bandwidth_max"],
        params["uav_bandwidth_min"],
    )

    return (
        uav_positions,  # (T, M, 3)
        gd_positions,   # (T, K, 3)
        uav_states,     # (T, M)
        uav_task_sizes,    # (T, M)
        uav_compute_cycles,# (T, M)
        gd_task_sizes,  # (K,)
        gd_compute_cycles, # (K,)
        uav_bandwidth,  # (M,)
    )
