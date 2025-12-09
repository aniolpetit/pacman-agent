# ---------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).

import random
import util

from capture_agents import CaptureAgent
from game import Directions, Actions
from util import nearest_point

# Final version: Balanced defensive + ofensive strategy

#################
# Team creation #
#################

def create_team(first_index, second_index, is_red,
                first='DefensiveAgent', second='OffensiveAgent', num_training=0):
    """
    This function should return a list of two agents that will form the
    team, initialized using firstIndex and secondIndex as their agent
    index numbers.  isRed is True if the red team is being created, and
    will be False if the blue team is being created.
    """
    return [eval(first)(first_index), eval(second)(second_index)]

##################
# Helper methods #
##################

# A* over entire map using maze distance as heuristic
def a_star_path(agent, game_state, start, goal):
    start = nearest_point(start)
    goal = nearest_point(goal)
    if start == goal:
        return []
    walls = game_state.get_walls()
    frontier = util.PriorityQueue()
    frontier.push((start, []), 0)
    visited = set()
    while not frontier.is_empty():
        current, path = frontier.pop()
        if current in visited:
            continue
        visited.add(current)
        if current == goal:
            return path + [goal]
        for neighbor in Actions.get_legal_neighbors(current, walls):
            if neighbor not in visited:
                new_path = path + [neighbor]
                cost = len(new_path) + agent.get_maze_distance(neighbor, goal)
                frontier.push((neighbor, new_path), cost)
    return None

def path_to_action(current_pos, next_pos):
    current_pos = nearest_point(current_pos)
    next_pos = nearest_point(next_pos)
    dx = next_pos[0] - current_pos[0]
    dy = next_pos[1] - current_pos[1]
    if dx > 0:
        return Directions.EAST
    elif dx < 0:
        return Directions.WEST
    elif dy > 0:
        return Directions.NORTH
    elif dy < 0:
        return Directions.SOUTH
    return Directions.STOP

def get_visible_ghosts(agent, game_state):
    ghosts = []
    for op in agent.get_opponents(game_state):
        state = game_state.get_agent_state(op)
        if not state.is_pacman and state.get_position() is not None:
            ghosts.append((state.get_position(), state.scared_timer))
    return ghosts


def opportunistic_return_action(agent, game_state, my_pos, home_target, visible_ghosts,
                                base_path_func, to_action_func, risk_map=None,
                                max_extra_steps=4, path_prefix_len=8, food_radius=2):
    """
    Small detour while returning home to scoop nearby food if it is safe.
    - base_path_func(start, goal) should return a list path (including goal).
    - to_action_func(current, next_step) converts the first step into an action.
    - Risk is avoided if a dangerous ghost is near or risk map marks the spot unsafe.
    """
    base_path = base_path_func(my_pos, home_target)
    if not base_path:
        return None

    food_list = agent.get_food(game_state).as_list()
    if not food_list:
        return None

    # Restrict search to early segment of return path to cap work
    path_window = base_path[:max(1, path_prefix_len)]
    base_len = len(base_path)

    # Skip detours if an active ghost is already nearby
    for g_pos, timer in visible_ghosts:
        if timer == 0 and agent.get_maze_distance(my_pos, g_pos) <= 3:
            return None

    candidates = []
    for food in food_list:
        # Only consider food close to the current return path
        dist_to_path = min(agent.get_maze_distance(food, step) for step in path_window)
        if dist_to_path > food_radius:
            continue

        # Skip if visible dangerous ghost is close to that food
        if any(timer == 0 and agent.get_maze_distance(food, g_pos) <= 3 for g_pos, timer in visible_ghosts):
            continue

        # Skip if risk map says unsafe
        if risk_map is not None and risk_map.get(food, 0.0) > 0.15:
            continue

        detour_len = agent.get_maze_distance(my_pos, food) + agent.get_maze_distance(food, home_target)
        if detour_len <= base_len + max_extra_steps:
            path_to_food = base_path_func(my_pos, food)
            path_to_home = base_path_func(food, home_target)
            if path_to_food and path_to_home:
                extra = detour_len - base_len
                candidates.append((extra, agent.get_maze_distance(my_pos, food), food, path_to_food))

    if not candidates:
        return None

    # Choose smallest detour, tie-breaking by closeness to current position
    _, _, target_food, path_to_food = min(candidates, key=lambda x: (x[0], x[1]))
    return to_action_func(my_pos, path_to_food[0])

def _enemy_front_clear(self, game_state, my_pos, visible_ghosts):
    for pos, timer in visible_ghosts:
        if timer == 0 and self.get_maze_distance(my_pos, pos) <= 6:
            return False
    return True


##########
# Agents #
##########

class DefensiveAgent(CaptureAgent):
    """Always defensive agent that protects the home side."""

    def __init__(self, index, time_for_computing=.1):
        super().__init__(index, time_for_computing)
        self.start = None
        self.beliefs = {}
        self.prev_food = set()
        self.last_eaten_food_pos = None
        self.last_eaten_timer = 0

    def register_initial_state(self, game_state):
        self.start = game_state.get_agent_position(self.index)
        CaptureAgent.register_initial_state(self, game_state)
        self._initialize_beliefs(game_state)
        self.prev_food = set(self.get_food_you_are_defending(game_state).as_list())
        self.last_eaten_food_pos = None
        self.last_eaten_timer = 0

    def _initialize_beliefs(self, game_state):
        walls = game_state.get_walls()
        all_positions = [(x, y) for x in range(walls.width)
                         for y in range(walls.height) if not walls[x][y]]
        for opponent in self.get_opponents(game_state):
            self.beliefs[opponent] = util.Counter()
            for pos in all_positions:
                self.beliefs[opponent][pos] = 1.0 / len(all_positions)

    def update_beliefs(self, game_state):
        my_pos = game_state.get_agent_position(self.index)
        if my_pos is None:
            return
        distances = game_state.get_agent_distances()
        walls = game_state.get_walls()
        for opponent in self.get_opponents(game_state):
            if opponent not in self.beliefs:
                self._initialize_beliefs(game_state)
            opponent_state = game_state.get_agent_state(opponent)
            opponent_pos = opponent_state.get_position()
            if opponent_pos is not None:
                opponent_pos = nearest_point(opponent_pos)
                self.beliefs[opponent] = util.Counter()
                self.beliefs[opponent][opponent_pos] = 1.0
            else:
                if opponent >= len(distances):
                    continue
                noisy_dist = distances[opponent]
                if noisy_dist is not None:
                    new_belief = util.Counter()
                    for pos in self.beliefs[opponent]:
                        x, y = int(pos[0]), int(pos[1])
                        if 0 <= x < walls.width and 0 <= y < walls.height and not walls[x][y]:
                            true_dist = self.get_maze_distance(my_pos, pos)
                            prob = game_state.get_distance_prob(true_dist, noisy_dist)
                            new_belief[pos] = self.beliefs[opponent][pos] * prob
                    if new_belief.total_count() > 0:
                        new_belief.normalize()
                        self.beliefs[opponent] = new_belief

    def choose_action(self, game_state):
        my_pos = game_state.get_agent_position(self.index)
        if my_pos is None:
            return Directions.STOP
        visible_ghosts = get_visible_ghosts(self, game_state)

        # If scared, flee immediate ghosts; otherwise grab opportunistic food
        my_state = game_state.get_agent_state(self.index)
        if my_state.scared_timer > 0:
            # Check if danger nearby
            dangerous_ghosts = [g for g in visible_ghosts if g[1] == 0]
            
            # If danger nearby, run away to safety (home)
            if dangerous_ghosts:
                 best_dist = 9999
                 best_action = Directions.STOP
                 for action in game_state.get_legal_actions(self.index):
                     successor = game_state.generate_successor(self.index, action)
                     pos2 = successor.get_agent_position(self.index)
                     if pos2:
                         dist = min([self.get_maze_distance(pos2, g[0]) for g in dangerous_ghosts])
                         if dist > best_dist: # Maximize distance to threat
                             best_dist = dist
                             best_action = action
                 return best_action
            
            # Attack mode when safe: pick food but avoid duplicating teammate target
            # Determine my target food
            food_list = self.get_food(game_state).as_list()
            if not food_list:
                return Directions.STOP
                
            # Get teammate target if possible (heuristic)
            teammate_pos = None
            team_info = self._get_team_info(game_state)
            for teammate, pos in team_info['positions'].items():
                teammate_pos = pos
                break
            
            # If teammate is closer to my best food, pick second best or split map
            my_best_food = min(food_list, key=lambda f: self.get_maze_distance(my_pos, f))
            
            if teammate_pos:
                teammate_dist = self.get_maze_distance(teammate_pos, my_best_food)
                my_dist = self.get_maze_distance(my_pos, my_best_food)
                
                # If teammate is significantly closer to my target, choose another one
                if teammate_dist < my_dist:
                    # Filter out food close to teammate
                    alternative_food = [f for f in food_list if self.get_maze_distance(teammate_pos, f) > 5]
                    if alternative_food:
                        my_best_food = min(alternative_food, key=lambda f: self.get_maze_distance(my_pos, f))
            
            path = a_star_path(self, game_state, my_pos, my_best_food)
            if path:
                return path_to_action(my_pos, path[0])
            return Directions.STOP

        # If we drifted to enemy side, head back via boundary with optional food detour
        if not self._is_on_defense_side(game_state, my_pos):
            boundary = self._get_boundary_positions(game_state)
            if boundary:
                 best_exit = min(boundary, key=lambda b: self.get_maze_distance(my_pos, b))
                 # Use global a_star_path because local _a_star_path is restricted
                 path = a_star_path(self, game_state, my_pos, best_exit)
                 if path:
                     detour = opportunistic_return_action(
                         self, game_state, my_pos, best_exit, visible_ghosts,
                         lambda s, g: a_star_path(self, game_state, s, g),
                         path_to_action)
                     if detour:
                         return detour
                     return path_to_action(my_pos, path[0])

        # Track eaten defensive food to infer invisible invaders
        # Even if we can't see the enemy, we know they're near recently eaten food
        current_food = set(self.get_food_you_are_defending(game_state).as_list())
        if len(current_food) < len(self.prev_food):
            eaten = self.prev_food - current_food
            for food in eaten:
                self.last_eaten_food_pos = food
                self.last_eaten_timer = 20 # Chase for 20 moves
        self.prev_food = current_food
        
        if self.last_eaten_timer > 0:
            self.last_eaten_timer -= 1
        else:
            self.last_eaten_food_pos = None

        # Refresh beliefs and teammate position snapshot
        self.update_beliefs(game_state)
        team_info = self._get_team_info(game_state)
        score = self.get_score(game_state)

        # If winning, use clustered defense with role assignment
        # When winning, use sophisticated multi-agent coordination
        if score > 0:
            # Compute prioritized invaders by food carried and escape distance
            invaders = self._get_all_invaders(game_state)
            prioritized_invaders = self._prioritize_invaders(game_state, invaders, my_pos)
            
            # Immediate kill if any invader is adjacent
            # If any invader is adjacent, KILL IT immediately!
            if prioritized_invaders:
                for inv_info in prioritized_invaders:
                    if inv_info['dist_to_me'] <= 1:
                        # Confirm it's not a safe position for them (e.g. they are Pacman)
                        # prioritize_invaders only returns Pacmen invaders, so safe to kill
                        path = self._a_star_path(game_state, my_pos, inv_info['invader']['pos'])
                        if path: return self._path_to_action(my_pos, path[0])

            # Rank defensive food clusters by density and proximity to border
            critical_clusters = self._find_critical_food_clusters(game_state)
            # Filter out empty clusters (density < 2 means no real cluster)
            critical_clusters = [c for c in critical_clusters if c['density'] >= 2]
            
            # Flag existence of very dense clusters to drive role choices
            has_dense_cluster = critical_clusters and critical_clusters[0]['density'] >= 5
            
            # Assign roles with teammate; prefer capsule guarding when clusters are sparse
            
            my_role = self._assign_roles(game_state, my_pos, team_info, 
                                         prioritized_invaders, critical_clusters, has_dense_cluster)
            
            # Role execution below
            if my_role == 'guard_cluster':
                # Guard the densest cluster and intercept nearby invaders
                
                # If teammate is guarding capsule, we should prioritize clusters near the border
                teammate_guarding_capsule = False
                capsules_defending = self.get_capsules_you_are_defending(game_state)
                if capsules_defending:
                    for teammate, pos in team_info['positions'].items():
                        for cap in capsules_defending:
                            if self.get_maze_distance(pos, cap) <= 2:
                                teammate_guarding_capsule = True
                                break
                
                if teammate_guarding_capsule:
                     # Re-sort clusters by distance to frontier (closest first)
                     # This makes the guardian cover the "leaky" border areas
                     critical_clusters.sort(key=lambda c: c['dist_to_frontier'])
                
                cluster = critical_clusters[0]
                guard_pos = self._get_guard_position(game_state, cluster)
                
                # Check for enemies close to cluster (within 6 steps)
                nearby_invaders = []
                if prioritized_invaders:
                    for inv_info in prioritized_invaders:
                        invader = inv_info['invader']
                        dist_to_cluster = self.get_maze_distance(
                            invader['pos'], cluster['center'])
                        if dist_to_cluster <= 6:
                            nearby_invaders.append((invader, inv_info['priority']))
                
                # Chase highest-priority invader close to the cluster
                if nearby_invaders:
                    target_invader = max(nearby_invaders, 
                                       key=lambda x: (x[1], -self.get_maze_distance(my_pos, x[0]['pos'])))[0]
                    path = self._a_star_path(game_state, my_pos, target_invader['pos'])
                    if path:
                        return self._path_to_action(my_pos, path[0])
                
                # Otherwise sit on guard position near frontier food
                if guard_pos:
                    if self.get_maze_distance(my_pos, guard_pos) > 0:
                        path = self._a_star_path(game_state, my_pos, guard_pos)
                        if path:
                            return self._path_to_action(my_pos, path[0])
                    else:
                        return Directions.STOP
            
            elif my_role == 'guard_border':
                # Guard border pellets and punish invaders near exits
                border_pos = self._get_border_guard_position(game_state, my_pos, team_info)
                if border_pos:
                    # Check for enemies close to border (within 5 steps)
                    nearby_invaders = []
                    if prioritized_invaders:
                        for inv_info in prioritized_invaders:
                            invader = inv_info['invader']
                            dist_to_border = min([self.get_maze_distance(invader['pos'], b) 
                                                 for b in self._get_boundary_positions(game_state)])
                            if dist_to_border <= 5:
                                nearby_invaders.append((invader, inv_info['priority']))
                    
                    # Attack invaders approaching our boundary
                    if nearby_invaders:
                        target_invader = max(nearby_invaders, 
                                           key=lambda x: (x[1], -self.get_maze_distance(my_pos, x[0]['pos'])))[0]
                        path = self._a_star_path(game_state, my_pos, target_invader['pos'])
                        if path:
                            return self._path_to_action(my_pos, path[0])
                    
                    # Otherwise hold the chosen border tile
                    if self.get_maze_distance(my_pos, border_pos) > 0:
                        path = self._a_star_path(game_state, my_pos, border_pos)
                        if path:
                            return self._path_to_action(my_pos, path[0])
                    else:
                        return Directions.STOP
            
            elif my_role == 'chase_food_carriers':
                # Chase food carriers with priority for recent eaten-food signals
                
                # If food vanished, rush that spot or inferred invader
                if self.last_eaten_food_pos and self.last_eaten_timer > 0:
                    # Prefer smart chase if an inferred invader matches the eaten food
                    inferred_target = None
                    if prioritized_invaders:
                        for inv_info in prioritized_invaders:
                            if not inv_info['invader']['visible']:
                                dist = self.get_maze_distance(inv_info['invader']['pos'], self.last_eaten_food_pos)
                                if dist < 2:
                                    inferred_target = inv_info
                                    break
                    
                    if inferred_target:
                        # Smart chase the inferred invader
                        action = self._smart_chase_invader(game_state, inferred_target['invader'], my_pos)
                        if action:
                            return action
                    else:
                        # Just go to the food location directly
                        path = self._a_star_path(game_state, my_pos, self.last_eaten_food_pos)
                        if path:
                            return self._path_to_action(my_pos, path[0])
                
                # Next chase visible food carriers
                food_carriers = []
                for inv_info in prioritized_invaders:
                    if inv_info['invader']['food_carried'] > 0:
                        food_carriers.append(inv_info)
                
                if food_carriers:
                    target_invader = self._get_chase_target(game_state, food_carriers, my_pos, team_info)
                    if target_invader:
                        # Smart chase: block exit, intercept, lead to dead ends
                        action = self._smart_chase_invader(game_state, target_invader, my_pos)
                        if action:
                            return action
                
                # Then chase any visible invaders not near guarded clusters
                if prioritized_invaders:
                    # Filter out invaders near clusters (guard handles those)
                    available_invaders = []
                    if critical_clusters:
                        densest_cluster = critical_clusters[0]
                        for inv_info in prioritized_invaders:
                            invader = inv_info['invader']
                            dist_to_cluster = self.get_maze_distance(
                                invader['pos'], densest_cluster['center'])
                            # Only chase if not close to cluster (>6 steps)
                            if dist_to_cluster > 6:
                                available_invaders.append(inv_info)
                    else:
                        available_invaders = prioritized_invaders
                    
                    if available_invaders:
                        target_invader = self._get_chase_target(game_state, available_invaders, my_pos, team_info)
                        if target_invader:
                            # Smart chase
                            action = self._smart_chase_invader(game_state, target_invader, my_pos)
                            if action:
                                return action
                
                # Patrol border when idle to avoid stopping
                border_pos = self._get_chaser_border_position(game_state, my_pos, critical_clusters, team_info)
                if border_pos:
                    if self.get_maze_distance(my_pos, border_pos) > 0:
                        path = self._a_star_path(game_state, my_pos, border_pos)
                        if path:
                            return self._path_to_action(my_pos, path[0])
                    else:
                        # At border, small patrol movement to avoid being static
                        # Pick a random neighbor to keep moving
                        actions = game_state.get_legal_actions(self.index)
                        safe_actions = [a for a in actions if a != Directions.STOP]
                        if safe_actions:
                            return random.choice(safe_actions)
                        return Directions.STOP
            
            # Backward compatibility: handle old role names
            elif my_role == 'guard_densest':
                if not critical_clusters:
                    # No clusters, use default patrol
                    action = self._patrol_defense(game_state, my_pos, team_info)
                    if action:
                        return action
                else:
                    # GUARD DENSEST: Kill enemies close to cluster, otherwise guard position
                    cluster = critical_clusters[0]
                    guard_pos = self._get_guard_position(game_state, cluster)
                    
                    # Check for enemies close to cluster (within 6 steps)
                    nearby_invaders = []
                    if prioritized_invaders:
                        for inv_info in prioritized_invaders:
                            invader = inv_info['invader']
                            dist_to_cluster = self.get_maze_distance(
                                invader['pos'], cluster['center'])
                            if dist_to_cluster <= 6:
                                nearby_invaders.append((invader, inv_info['priority']))
                    
                    # If enemy is close, kill them!
                    if nearby_invaders:
                        # Target closest or highest priority nearby invader
                        target_invader = max(nearby_invaders, 
                                           key=lambda x: (x[1], -self.get_maze_distance(my_pos, x[0]['pos'])))[0]
                        
                        # Chase and kill
                        path = self._a_star_path(game_state, my_pos, target_invader['pos'])
                        if path:
                            return self._path_to_action(my_pos, path[0])
                    
                    # No nearby enemies, return to guard position
                    if guard_pos:
                        if self.get_maze_distance(my_pos, guard_pos) > 0:
                            path = self._a_star_path(game_state, my_pos, guard_pos)
                            if path:
                                return self._path_to_action(my_pos, path[0])
                        else:
                            # Already at guard position, stay put
                            return Directions.STOP
            
            elif my_role == 'guard_second' and len(critical_clusters) > 1:
                # GUARD SECOND: Kill enemies close to cluster, otherwise guard position
                cluster = critical_clusters[1]
                guard_pos = self._get_guard_position(game_state, cluster)
                
                # Check for enemies close to this cluster (within 6 steps)
                nearby_invaders = []
                if prioritized_invaders:
                    for inv_info in prioritized_invaders:
                        invader = inv_info['invader']
                        dist_to_cluster = self.get_maze_distance(
                            invader['pos'], cluster['center'])
                        if dist_to_cluster <= 6:
                            nearby_invaders.append((invader, inv_info['priority']))
                
                # If enemy is close, kill them!
                if nearby_invaders:
                    # Target closest or highest priority nearby invader
                    target_invader = max(nearby_invaders, 
                                       key=lambda x: (x[1], -self.get_maze_distance(my_pos, x[0]['pos'])))[0]
                    
                    # Chase and kill
                    path = self._a_star_path(game_state, my_pos, target_invader['pos'])
                    if path:
                        return self._path_to_action(my_pos, path[0])
                
                # No nearby enemies, return to guard position
                if guard_pos:
                    if self.get_maze_distance(my_pos, guard_pos) > 0:
                        path = self._a_star_path(game_state, my_pos, guard_pos)
                        if path:
                            return self._path_to_action(my_pos, path[0])
                    else:
                        # Already at guard position, stay put
                        return Directions.STOP
            
            elif my_role == 'chase' and prioritized_invaders:
                # CHASER: Target invaders NOT near densest cluster (guard handles those)
                # Filter out invaders close to densest cluster
                available_invaders = []
                if critical_clusters:
                    densest_cluster = critical_clusters[0]
                    for inv_info in prioritized_invaders:
                        invader = inv_info['invader']
                        dist_to_densest = self.get_maze_distance(
                            invader['pos'], densest_cluster['center'])
                        # Only chase if invader is NOT close to densest cluster (>6 steps)
                        if dist_to_densest > 6:
                            available_invaders.append(inv_info)
                else:
                    # No clusters, chase any invader
                    available_invaders = prioritized_invaders
                
                # Target highest priority invader that's not near densest cluster
                if available_invaders:
                    target_invader = self._get_chase_target(game_state, available_invaders, 
                                                           my_pos, team_info)
                    if target_invader:
                        # Decide: block exit or intercept?
                        strategy = self._should_block_or_intercept(game_state, target_invader, my_pos)
                        
                        if strategy == 'block':
                            # Block escape route
                            boundary = self._get_boundary_positions(game_state)
                            if boundary:
                                exit_point = min(boundary, 
                                               key=lambda b: self.get_maze_distance(target_invader['pos'], b))
                                path = self._a_star_path(game_state, my_pos, exit_point)
                                if path:
                                    return self._path_to_action(my_pos, path[0])
                        else:
                            # Intercept directly
                            path = self._a_star_path(game_state, my_pos, target_invader['pos'])
                            if path:
                                return self._path_to_action(my_pos, path[0])
                # If no available invaders (all near densest cluster), patrol or guard second cluster
                elif len(critical_clusters) > 1:
                    # Guard second cluster if exists
                    guard_pos = self._get_guard_position(game_state, critical_clusters[1])
                    if guard_pos:
                        if self.get_maze_distance(my_pos, guard_pos) > 0:
                            path = self._a_star_path(game_state, my_pos, guard_pos)
                            if path:
                                return self._path_to_action(my_pos, path[0])
                        else:
                            return Directions.STOP
            
            elif my_role == 'patrol':
                # PATROL: Stay near densest cluster (backup guard), kill nearby enemies
                if critical_clusters:
                    cluster = critical_clusters[0]
                    guard_pos = self._get_guard_position(game_state, cluster)
                    
                    # Check for enemies close to cluster (within 6 steps)
                    nearby_invaders = []
                    if prioritized_invaders:
                        for inv_info in prioritized_invaders:
                            invader = inv_info['invader']
                            dist_to_cluster = self.get_maze_distance(
                                invader['pos'], cluster['center'])
                            if dist_to_cluster <= 6:
                                nearby_invaders.append((invader, inv_info['priority']))
                    
                    # If enemy is close, kill them!
                    if nearby_invaders:
                        target_invader = max(nearby_invaders, 
                                           key=lambda x: (x[1], -self.get_maze_distance(my_pos, x[0]['pos'])))[0]
                        path = self._a_star_path(game_state, my_pos, target_invader['pos'])
                        if path:
                            return self._path_to_action(my_pos, path[0])
                    
                    # No nearby enemies, stay near guard position
                    if guard_pos:
                        if self.get_maze_distance(my_pos, guard_pos) > 3:
                            path = self._a_star_path(game_state, my_pos, guard_pos)
                            if path:
                                return self._path_to_action(my_pos, path[0])
                        else:
                            return Directions.STOP
                else:
                    # No clusters, use default patrol
                    action = self._patrol_defense(game_state, my_pos, team_info)
                    if action:
                        return action
            
            # Backward compatibility: handle old 'guard' role name
            elif my_role == 'guard' and critical_clusters:
                # Treat as guard_densest for backward compatibility
                guard_pos = self._get_guard_position(game_state, critical_clusters[0])
                if guard_pos:
                    if self.get_maze_distance(my_pos, guard_pos) > 0:
                        path = self._a_star_path(game_state, my_pos, guard_pos)
                        if path:
                            return self._path_to_action(my_pos, path[0])
                    else:
                        return Directions.STOP
            
            # 6. Fallback: if no invaders and no clusters, patrol center
            if not prioritized_invaders and not critical_clusters:
                action = self._patrol_defense(game_state, my_pos, team_info)
                if action:
                    return action
        
        else:
            # Not winning: Use simpler defensive logic
            # 1. Capsule threats
            capsule_threat = self._find_capsule_threat(game_state, my_pos)
            if capsule_threat:
                action = self._block_capsule(game_state, capsule_threat, my_pos, team_info)
                if action:
                    return action

            # 2. Intercept invaders
            invaders = self._get_all_invaders(game_state)
            if invaders:
                prioritized_invaders = self._prioritize_invaders(game_state, invaders, my_pos)
                if prioritized_invaders:
                    target_invader = prioritized_invaders[0]['invader']
                    path = self._a_star_path(game_state, my_pos, target_invader['pos'])
                    if path:
                        return self._path_to_action(my_pos, path[0])

            # 3. Defensive patrol
            action = self._patrol_defense(game_state, my_pos, team_info)
            if action:
                return action

        # Fallback
        actions = game_state.get_legal_actions(self.index)
        safe_actions = []
        for action in actions:
            successor = game_state.generate_successor(self.index, action)
            pos = successor.get_agent_position(self.index)
            if pos and self._is_on_defense_side(game_state, pos):
                safe_actions.append(action)
        
        if Directions.STOP in safe_actions:
            safe_actions.remove(Directions.STOP)
            
        return random.choice(safe_actions) if safe_actions else Directions.STOP

    def _get_team_info(self, game_state):
        info = {'positions': {}}
        for teammate in self.get_team(game_state):
            if teammate != self.index:
                pos = game_state.get_agent_position(teammate)
                if pos:
                    info['positions'][teammate] = pos
        return info

    def _teammate_is_attacking(self, game_state):
        team_info = self._get_team_info(game_state)
        for teammate, pos in team_info['positions'].items():
            state = game_state.get_agent_state(teammate)
            if state.is_pacman:
                return True
        return False

    def _offensive_step(self, game_state):
        my_pos = game_state.get_agent_position(self.index)
        food_list = self.get_food(game_state).as_list()
        if not food_list:
            return None
        closest_food = min(food_list, key=lambda f: self.get_maze_distance(my_pos, f))
        path = a_star_path(self, game_state, my_pos, closest_food)
        if path:
            return path_to_action(my_pos, path[0])
        return None

    def _find_capsule_threat(self, game_state, my_pos):
        """Find if an opponent threatens a capsule on our side."""
        defending_capsules = self.get_capsules_you_are_defending(game_state)
        if not defending_capsules:
            return None
        
        for opponent in self.get_opponents(game_state):
            opponent_state = game_state.get_agent_state(opponent)
            opponent_pos = opponent_state.get_position()
            
            if opponent_pos is None:
                if opponent in self.beliefs:
                    likely = self.beliefs[opponent].sorted_keys()[:3]
                    for pos in likely:
                        for capsule in defending_capsules:
                            if self.get_maze_distance(pos, capsule) < 6:
                                return capsule
            else:
                for capsule in defending_capsules:
                    if self.get_maze_distance(opponent_pos, capsule) < 6:
                        return capsule
        
        return None

    def _block_capsule(self, game_state, capsule, my_pos, team_info):
        """Move to block a capsule threat."""
        if not self._should_handle_threat(capsule, my_pos, team_info):
            return None
        
        path = self._a_star_path(game_state, my_pos, capsule)
        if path:
            return self._path_to_action(my_pos, path[0])
        return None

    def _get_all_invaders(self, game_state):
        """Get all invaders with detailed information (position, food_carried, in_field, etc.)."""
        invaders = []
        # Visible invaders
        for opponent in self.get_opponents(game_state):
            opponent_state = game_state.get_agent_state(opponent)
            if opponent_state.is_pacman and opponent_state.get_position() is not None:
                pos = nearest_point(opponent_state.get_position())
                if self._is_on_defense_side(game_state, pos):
                    food_carried = opponent_state.num_carrying
                    invaders.append({
                        'pos': pos,
                        'opponent': opponent,
                        'food_carried': food_carried,
                        'in_field': True,
                        'visible': True
                    })
        
        # Inferred invader from food
        if self.last_eaten_food_pos and self.last_eaten_timer > 0:
            # Avoid adding if already seeing an invader very close to that spot
            is_covered = False
            for inv in invaders:
                if self.get_maze_distance(inv['pos'], self.last_eaten_food_pos) < 2:
                    is_covered = True
                    break
            if not is_covered:
                # Estimate food carried based on how much food was eaten
                # Conservative estimate: assume at least 1 food
                invaders.append({
                    'pos': self.last_eaten_food_pos,
                    'opponent': None,
                    'food_carried': 1,  # Conservative estimate
                    'in_field': True,
                    'visible': False
                })
                
        return invaders

    def _prioritize_invaders(self, game_state, invaders, my_pos):
        """Prioritize invaders by threat level: food_carried, in_field, distance to boundary."""
        if not invaders:
            return []
        
        boundary = self._get_boundary_positions(game_state)
        prioritized = []
        
        for inv in invaders:
            pos = inv['pos']
            food_carried = inv['food_carried']
            in_field = inv['in_field']
            
            # Calculate distance to boundary (escape route)
            if boundary:
                dist_to_boundary = min([self.get_maze_distance(pos, b) for b in boundary])
            else:
                dist_to_boundary = 10  # Default if no boundary
            
            # Priority score: higher is more urgent
            # Food carried is most important (each food = 10 points)
            # In field bonus (5 points)
            # Closer to boundary = higher priority (inverse distance, max 10)
            priority = (food_carried * 10) + (5 if in_field else 0) + max(0, 10 - dist_to_boundary)
            
            prioritized.append({
                'invader': inv,
                'priority': priority,
                'dist_to_boundary': dist_to_boundary,
                'dist_to_me': self.get_maze_distance(my_pos, pos)
            })
        
        # Sort by priority (highest first)
        prioritized.sort(key=lambda x: x['priority'], reverse=True)
        return prioritized

    def _find_critical_food_clusters(self, game_state):
        """Find and rank food clusters by density and proximity to frontier.
        Closer to border = significantly more dangerous, so higher priority."""
        defending_food = self.get_food_you_are_defending(game_state)
        food_list = defending_food.as_list()
        
        if not food_list:
            return []
        
        boundary = self._get_boundary_positions(game_state)
        if not boundary:
            return []
        
        # Calculate local food density for each food position
        clusters = []
        CLUSTER_RADIUS = 8  # Bigger radius for better coverage
        
        for food_pos in food_list:
            # Count nearby food (density)
            density = sum(1 for f in food_list 
                         if self.get_maze_distance(food_pos, f) <= CLUSTER_RADIUS)
            
            # Distance to frontier (closest boundary point)
            dist_to_frontier = min([self.get_maze_distance(food_pos, b) for b in boundary])
            
            # Value = density weighted heavily by frontier proximity
            # Use an exponential decay for distance penalty to strongly favor border proximity
            # Formula: density / (1 + distance * 0.5)
            # E.g.
            # Dist 0, Density 3 -> 3.0
            # Dist 5, Density 5 -> 5 / 3.5 = 1.4
            # This makes a small cluster (3) at border much more valuable than dense (5) far away
            value = density / (1.0 + dist_to_frontier * 0.5)
            
            clusters.append({
                'center': food_pos,
                'density': density,
                'dist_to_frontier': dist_to_frontier,
                'value': value
            })
        
        # Sort by value (highest first)
        clusters.sort(key=lambda x: x['value'], reverse=True)
        return clusters

    def _get_guard_position(self, game_state, cluster):
        """Get best guard position: closest to frontier within the cluster."""
        if not cluster:
            return None
        
        # Use boundary segments with food for better positioning
        boundary_segments = self._get_boundary_segments_with_food(game_state)
        
        if boundary_segments:
            # Find boundary segment closest to cluster center
            closest_segment = min(boundary_segments,
                                key=lambda s: self.get_maze_distance(cluster['center'], s['boundary_pos']))
            target_boundary = closest_segment['boundary_pos']
        else:
            # Fallback to regular boundary
            boundary = self._get_boundary_positions(game_state)
            if not boundary:
                return cluster['center']
            target_boundary = min(boundary, 
                                key=lambda b: self.get_maze_distance(cluster['center'], b))
        
        # Find food positions in cluster (within radius)
        defending_food = self.get_food_you_are_defending(game_state)
        food_list = defending_food.as_list()
        CLUSTER_RADIUS = 8
        
        cluster_food = [f for f in food_list 
                        if self.get_maze_distance(f, cluster['center']) <= CLUSTER_RADIUS]
        
        if not cluster_food:
            return cluster['center']
        
        # Among cluster food, find the one closest to frontier
        guard_pos = min(cluster_food, 
                       key=lambda f: self.get_maze_distance(f, target_boundary))
        
        return guard_pos

    def _assign_roles(self, game_state, my_pos, team_info, prioritized_invaders, critical_clusters, has_dense_cluster):
        """Assign roles based on cluster density: dense cluster vs spread food."""
        # Get teammate position
        teammate_pos = None
        for teammate, pos in team_info['positions'].items():
            teammate_pos = pos
            break
        
        if not teammate_pos:
            # No teammate info, default behavior
            return 'chase' if prioritized_invaders else 'guard'
        
        if has_dense_cluster and critical_clusters:
            # APPROACH 1: Dense cluster exists
            # One guards cluster, other chases enemies with food
            densest_cluster = critical_clusters[0]
            densest_guard_pos = self._get_guard_position(game_state, densest_cluster)
            
            if not densest_guard_pos:
                densest_guard_pos = densest_cluster['center']
            
            my_dist_to_densest = self.get_maze_distance(my_pos, densest_guard_pos)
            teammate_dist_to_densest = self.get_maze_distance(teammate_pos, densest_guard_pos)
            
            # Closer agent guards cluster
            if my_dist_to_densest < teammate_dist_to_densest - 1:
                return 'guard_cluster'
            else:
                return 'chase_food_carriers'
        
        else:
            # APPROACH 2: No dense cluster (food spread)
            # One guards border (protects pellets near border), other chases
            boundary = self._get_boundary_positions(game_state)
            if not boundary:
                # No boundary, default to chase
                return 'chase_food_carriers'
            
            # Find best border position for guarding
            border_guard_pos = self._get_border_guard_position(game_state, my_pos, team_info)
            
            if border_guard_pos:
                my_dist_to_border = self.get_maze_distance(my_pos, border_guard_pos)
                teammate_dist_to_border = self.get_maze_distance(teammate_pos, border_guard_pos)
                
                # Closer agent guards border
                if my_dist_to_border < teammate_dist_to_border - 1:
                    return 'guard_border'
                else:
                    return 'chase_food_carriers'
            else:
                # Can't find border position, default
                return 'chase_food_carriers'

    def _get_chase_target(self, game_state, prioritized_invaders, my_pos, team_info):
        """Get best invader to chase based on priority and coordination."""
        if not prioritized_invaders:
            return None
        
        # Get top priority invader
        top_invader_info = prioritized_invaders[0]
        top_invader = top_invader_info['invader']
        
        # Check if teammate is already handling it
        teammate_pos = None
        for teammate, pos in team_info['positions'].items():
            teammate_pos = pos
            break
        
        if teammate_pos:
            my_dist = self.get_maze_distance(my_pos, top_invader['pos'])
            teammate_dist = self.get_maze_distance(teammate_pos, top_invader['pos'])
            
            # If teammate is significantly closer, maybe target second priority
            if teammate_dist < my_dist - 2 and len(prioritized_invaders) > 1:
                return prioritized_invaders[1]['invader']
        
        return top_invader

    def _should_block_or_intercept(self, game_state, invader, my_pos):
        """Decide whether to block exit or intercept directly based on invader state."""
        boundary = self._get_boundary_positions(game_state)
        if not boundary:
            return 'intercept'
        
        # Calculate distances
        dist_to_boundary = min([self.get_maze_distance(invader['pos'], b) for b in boundary])
        dist_to_me = self.get_maze_distance(my_pos, invader['pos'])
        
        # If invader is loaded and close to boundary, block exit
        if invader['food_carried'] >= 3 and dist_to_boundary <= 5:
            return 'block'
        
        # If invader is very close to boundary (< 3 steps), always block
        if dist_to_boundary <= 3:
            return 'block'
        
        # Otherwise, intercept directly
        return 'intercept'

    def _block_invader_exit(self, game_state, invader_pos, my_pos):
        """Block the closest boundary point to the invader to cut off escape."""
        boundary = self._get_boundary_positions(game_state)
        if not boundary:
            return None
        
        # Find the boundary point closest to the invader (Likely exit)
        exit_point = min(boundary, key=lambda p: self.get_maze_distance(invader_pos, p))
        
        # Move to that point
        path = self._a_star_path(game_state, my_pos, exit_point)
        if path:
            return self._path_to_action(my_pos, path[0])
        return None
        
    def _intercept_invader(self, game_state, invader_pos, my_pos):
        """Chase the invader directly."""
        path = self._a_star_path(game_state, my_pos, invader_pos)
        if path:
            return self._path_to_action(my_pos, path[0])
        return None

    def _find_intercept_point(self, game_state, invader_pos):
        """Find best position to intercept invader."""
        boundary = self._get_boundary_positions(game_state)
        if not boundary:
            return invader_pos
        return min(boundary, key=lambda p: self.get_maze_distance(invader_pos, p))

    def _find_frontier_food_threat(self, game_state, my_pos):
        """Find food near the frontier that enemies might target."""
        defending_food = self.get_food_you_are_defending(game_state)
        if defending_food.count() == 0:
            return None
        
        boundary = self._get_boundary_positions(game_state)
        if not boundary:
            return None
        
        food_list = defending_food.as_list()
        frontier_food = []
        
        for food in food_list:
            min_boundary_dist = min([self.get_maze_distance(food, b) for b in boundary])
            if min_boundary_dist < 5:
                for opponent in self.get_opponents(game_state):
                    opponent_state = game_state.get_agent_state(opponent)
                    opponent_pos = opponent_state.get_position()
                    
                    if opponent_pos is None:
                        if opponent in self.beliefs:
                            likely = self.beliefs[opponent].sorted_keys()[:3]
                            for pos in likely:
                                if self.get_maze_distance(pos, food) < 8:
                                    frontier_food.append((food, min_boundary_dist))
                                    break
                    else:
                        if self.get_maze_distance(opponent_pos, food) < 8:
                            frontier_food.append((food, min_boundary_dist))
                            break
        
        if frontier_food:
            frontier_food.sort(key=lambda x: x[1])
            return frontier_food[0][0]
        
        return None

    def _block_frontier_food(self, game_state, food_pos, my_pos, team_info):
        """Block food near frontier."""
        if not self._should_handle_threat(food_pos, my_pos, team_info):
            return None
        
        path = self._a_star_path(game_state, my_pos, food_pos)
        if path:
            return self._path_to_action(my_pos, path[0])
        return None

    def _predict_entrance(self, game_state, my_pos):
        """Predict likely entrance points for unseen enemies."""
        entrances = []
        
        for opponent in self.get_opponents(game_state):
            opponent_state = game_state.get_agent_state(opponent)
            if opponent_state.get_position() is None and opponent in self.beliefs:
                likely = self.beliefs[opponent].sorted_keys()[:5]
                boundary = self._get_boundary_positions(game_state)
                
                for pos in likely:
                    if not self._is_on_defense_side(game_state, pos):
                        for boundary_pos in boundary:
                            dist = self.get_maze_distance(pos, boundary_pos)
                            if dist < 12:
                                prob = self.beliefs[opponent][pos]
                                entrances.append((boundary_pos, prob))
        
        if entrances:
            entrances.sort(key=lambda x: x[1], reverse=True)
            return entrances[0][0]
        
        return None

    def _block_entrance(self, game_state, entrance_pos, my_pos, team_info):
        """Block a predicted entrance."""
        if not self._should_handle_threat(entrance_pos, my_pos, team_info):
            return None
        
        path = self._a_star_path(game_state, my_pos, entrance_pos)
        if path:
            return self._path_to_action(my_pos, path[0])
        return None
        if path:
            return self._path_to_action(my_pos, path[0])
        return None

    def _should_handle_threat(self, threat_pos, my_pos, team_info):
        """Check if this agent should handle the threat."""
        my_dist = self.get_maze_distance(my_pos, threat_pos)
        for teammate, teammate_pos in team_info['positions'].items():
            teammate_dist = self.get_maze_distance(teammate_pos, threat_pos)
            if teammate_dist < my_dist - 1:
                return False
        return True

    def _patrol_defense(self, game_state, my_pos, team_info):
        """Patrol defensive positions: Go to the center of the frontier."""
        boundary = self._get_boundary_positions(game_state)
        if not boundary:
            return None
        
        # Filter boundary to only our side (already handled by get_boundary_positions)
        walls = game_state.get_walls()
        mid_y = walls.height // 2
        
        # Target the boundary position closest to the vertical center
        target = min(boundary, key=lambda p: abs(p[1] - mid_y))
        
        # If we are not at the target, go there
        if self.get_maze_distance(my_pos, target) > 0:
            path = self._a_star_path(game_state, my_pos, target)
            if path:
                return self._path_to_action(my_pos, path[0])
        
        # If we are there, STOP (or maybe we could wiggle, but STOP is fine)
        return Directions.STOP

    def _get_boundary_positions(self, game_state):
        """Get positions along the boundary."""
        boundary = []
        walls = game_state.get_walls()
        mid_x = walls.width // 2
        
        # For red team, boundary is mid_x - 1
        # For blue team, boundary is mid_x
        if self.red:
            boundary_x = mid_x - 1
        else:
            boundary_x = mid_x
            
        for y in range(walls.height):
            if not walls[boundary_x][y]:
                boundary.append((boundary_x, y))
        
        return boundary

    def _get_boundary_segments_with_food(self, game_state):
        """Get boundary segments that have food behind them, prioritized by food density."""
        boundary = self._get_boundary_positions(game_state)
        if not boundary:
            return []
        
        defending_food = self.get_food_you_are_defending(game_state)
        food_list = defending_food.as_list()
        
        if not food_list:
            return []
        
        # Group boundary points and calculate food density behind each
        segments = []
        FOOD_RADIUS = 5  # How far behind boundary to look for food
        
        for boundary_pos in boundary:
            # Count food within radius behind this boundary point
            food_count = 0
            for food_pos in food_list:
                dist = self.get_maze_distance(boundary_pos, food_pos)
                if dist <= FOOD_RADIUS:
                    food_count += 1
            
            if food_count > 0:  # Only include segments with food
                segments.append({
                    'boundary_pos': boundary_pos,
                    'food_density': food_count,
                    'closest_food': min([f for f in food_list 
                                        if self.get_maze_distance(boundary_pos, f) <= FOOD_RADIUS],
                                       key=lambda f: self.get_maze_distance(boundary_pos, f),
                                       default=None)
                })
        
        # Sort by food density (highest first)
        segments.sort(key=lambda s: s['food_density'], reverse=True)
        return segments

    def _get_border_guard_position(self, game_state, my_pos, team_info):
        """Get best border position to guard pellets near border."""
        boundary_segments = self._get_boundary_segments_with_food(game_state)
        if not boundary_segments:
            # Fallback to regular boundary
            boundary = self._get_boundary_positions(game_state)
            if boundary:
                return boundary[len(boundary) // 2]  # Middle boundary point
            return None
        
        # Get guard position to avoid crowding (if teammate is guarding cluster)
        guard_pos = None
        for teammate, pos in team_info['positions'].items():
            guard_pos = pos
            break
        
        # Pick boundary segment with highest food density, avoiding crowding
        best_segment = None
        best_score = -1
        
        for segment in boundary_segments[:5]:  # Consider top 5 segments
            boundary_pos = segment['boundary_pos']
            food_density = segment['food_density']
            
            score = food_density * 3  # Weight food density heavily
            
            # Avoid crowding with teammate
            if guard_pos:
                dist_to_teammate = self.get_maze_distance(boundary_pos, guard_pos)
                if dist_to_teammate > 5:
                    score += 5  # Bonus for being far from teammate
            
            if score > best_score:
                best_score = score
                best_segment = segment
        
        if best_segment:
            return best_segment['boundary_pos']
        
        return boundary_segments[0]['boundary_pos'] if boundary_segments else None

    def _get_chaser_border_position(self, game_state, my_pos, critical_clusters, team_info):
        """Get best border position for chaser to detect incoming enemies early."""
        boundary_segments = self._get_boundary_segments_with_food(game_state)
        if not boundary_segments:
            # Fallback to regular boundary
            boundary = self._get_boundary_positions(game_state)
            if boundary:
                # Pick boundary point closest to densest cluster
                if critical_clusters:
                    return min(boundary, 
                               key=lambda b: self.get_maze_distance(b, critical_clusters[0]['center']))
                else:
                    return boundary[len(boundary) // 2]  # Middle boundary point
            return None
        
        # Get guard position to avoid crowding
        guard_pos = None
        if critical_clusters:
            guard_pos = self._get_guard_position(game_state, critical_clusters[0])
        
        # Score each boundary segment
        best_segment = None
        best_score = -1
        
        for segment in boundary_segments:
            boundary_pos = segment['boundary_pos']
            food_density = segment['food_density']
            
            # Score based on:
            # 1. Food density (higher = better)
            # 2. Proximity to densest cluster (closer = better for early detection)
            # 3. Distance from guard (farther = better to avoid crowding)
            
            score = food_density * 2  # Weight food density
            
            if critical_clusters:
                dist_to_densest = self.get_maze_distance(
                    boundary_pos, critical_clusters[0]['center'])
                # Closer to densest cluster = higher score (max 10 points)
                score += max(0, 10 - dist_to_densest)
            
            if guard_pos:
                dist_to_guard = self.get_maze_distance(boundary_pos, guard_pos)
                # Farther from guard = higher score (avoid crowding)
                # But not too far (max 5 points bonus)
                if dist_to_guard > 5:
                    score += min(5, (dist_to_guard - 5) / 2)
            
            if score > best_score:
                best_score = score
                best_segment = segment
        
        if best_segment:
            return best_segment['boundary_pos']
        
        return None

    def _smart_chase_invader(self, game_state, invader, my_pos):
        """Smart chase strategy: block escape routes, intercept, lead to dead ends."""
        boundary = self._get_boundary_positions(game_state)
        if not boundary:
            # No boundary, just intercept
            path = self._a_star_path(game_state, my_pos, invader['pos'])
            if path:
                return self._path_to_action(my_pos, path[0])
            return None
        
        invader_pos = invader['pos']
        dist_to_boundary = min([self.get_maze_distance(invader_pos, b) for b in boundary])
        dist_to_me = self.get_maze_distance(my_pos, invader_pos)
        food_carried = invader['food_carried']
        
        # Strategy 1: If invader is very close to boundary and loaded, block exit immediately
        if food_carried >= 2 and dist_to_boundary <= 4:
            exit_point = min(boundary, key=lambda b: self.get_maze_distance(invader_pos, b))
            path = self._a_star_path(game_state, my_pos, exit_point)
            if path:
                return self._path_to_action(my_pos, path[0])
        
        # Strategy 2: If we're close to invader, intercept directly
        if dist_to_me <= 3:
            path = self._a_star_path(game_state, my_pos, invader_pos)
            if path:
                return self._path_to_action(my_pos, path[0])
        
        # Strategy 3: Calculate interception point between invader and their likely exit
        exit_point = min(boundary, key=lambda b: self.get_maze_distance(invader_pos, b))
        
        # Find a point between invader and exit that we can reach first
        interception_point = self._find_interception_point(
            game_state, invader_pos, exit_point, my_pos)
        
        if interception_point:
            # Check if we can reach interception point before or at same time as invader
            my_dist_to_intercept = self.get_maze_distance(my_pos, interception_point)
            invader_dist_to_intercept = self.get_maze_distance(invader_pos, interception_point)
            
            # If we can intercept, go there
            if my_dist_to_intercept <= invader_dist_to_intercept + 1:
                path = self._a_star_path(game_state, my_pos, interception_point)
                if path:
                    return self._path_to_action(my_pos, path[0])
        
        # Strategy 4: If invader is heading to exit, try to cut them off
        # Position ourselves between invader and exit, closer to exit
        if dist_to_boundary <= 8:
            # Find a point closer to exit than invader
            mid_point = self._find_cutoff_point(game_state, invader_pos, exit_point, my_pos)
            if mid_point:
                path = self._a_star_path(game_state, my_pos, mid_point)
                if path:
                    return self._path_to_action(my_pos, path[0])
        
        # Strategy 5: Fallback - intercept directly
        path = self._a_star_path(game_state, my_pos, invader_pos)
        if path:
            return self._path_to_action(my_pos, path[0])
        
        return None

    def _find_interception_point(self, game_state, invader_pos, exit_pos, my_pos):
        """Find a good interception point between invader and exit."""
        # Try points along the path from invader to exit
        # Use A* to find path from invader to exit, then pick a point we can reach
        path = self._a_star_path(game_state, invader_pos, exit_pos)
        if not path or len(path) < 2:
            return None
        
        # Try points along the path (closer to exit is better for blocking)
        for i in range(min(3, len(path) - 1), 0, -1):  # Try last 3 points first
            candidate = path[i]
            my_dist = self.get_maze_distance(my_pos, candidate)
            invader_dist = self.get_maze_distance(invader_pos, candidate)
            
            # If we can reach it at similar time or before invader, it's good
            if my_dist <= invader_dist + 2:
                return candidate
        
        # If no good interception, return midpoint
        return path[len(path) // 2] if path else None

    def _find_cutoff_point(self, game_state, invader_pos, exit_pos, my_pos):
        """Find a point to cut off invader's escape route."""
        # Find a point that's between invader and exit, but closer to exit
        boundary = self._get_boundary_positions(game_state)
        if not boundary:
            return None
        
        # Get positions near the exit point (within 3 steps)
        walls = game_state.get_walls()
        cutoff_candidates = []
        for dx in range(-3, 4):
            for dy in range(-3, 4):
                candidate = (exit_pos[0] + dx, exit_pos[1] + dy)
                x, y = int(candidate[0]), int(candidate[1])
                if (0 <= x < walls.width and 0 <= y < walls.height and 
                    not walls[x][y] and self._is_on_defense_side(game_state, candidate)):
                    dist_to_exit = self.get_maze_distance(candidate, exit_pos)
                    dist_to_invader = self.get_maze_distance(candidate, invader_pos)
                    # Prefer points closer to exit than invader
                    if dist_to_exit < dist_to_invader:
                        cutoff_candidates.append((candidate, dist_to_exit))
        
        if cutoff_candidates:
            # Pick closest to exit
            cutoff_candidates.sort(key=lambda x: x[1])
            return cutoff_candidates[0][0]
        
        return exit_pos

    def _is_on_defense_side(self, game_state, pos):
        """Check if position is on our defense side."""
        walls = game_state.get_walls()
        mid_x = walls.width // 2
        x = int(pos[0])
        if self.red:
            return x < mid_x
        else:
            return x >= mid_x

    def _a_star_path(self, game_state, start, goal):
        """A* pathfinding restricted to defensive side."""
        start = nearest_point(start)
        goal = nearest_point(goal)
        
        if start == goal:
            return []
        
        walls = game_state.get_walls()
        frontier = util.PriorityQueue()
        frontier.push((start, []), 0)
        visited = set()
        
        while not frontier.is_empty():
            current, path = frontier.pop()
            
            if current in visited:
                continue
            visited.add(current)
            
            if current == goal:
                return path + [goal]
            
            neighbors = Actions.get_legal_neighbors(current, walls)
            for neighbor in neighbors:
                # CRITICAL: Ensure we stay on defense side
                if self._is_on_defense_side(game_state, neighbor):
                    if neighbor not in visited:
                        new_path = path + [neighbor]
                        cost = len(new_path) + self.get_maze_distance(neighbor, goal)
                        frontier.push((neighbor, new_path), cost)
        
        return None

    def _path_to_action(self, current_pos, next_pos):
        """Convert path step to action."""
        current_pos = nearest_point(current_pos)
        next_pos = nearest_point(next_pos)
        
        dx = next_pos[0] - current_pos[0]
        dy = next_pos[1] - current_pos[1]
        
        if dx > 0:
            return Directions.EAST
        elif dx < 0:
            return Directions.WEST
        elif dy > 0:
            return Directions.NORTH
        elif dy < 0:
            return Directions.SOUTH
        else:
            return Directions.STOP


class OffensiveAgent(CaptureAgent):
    """Adaptive offensive agent that actively seeks food pellets."""

    def __init__(self, index, time_for_computing=.1):
        super().__init__(index, time_for_computing)
        self.start = None
        self.beliefs = {}
        self.risk_map = None
        self.history = []
        self.escape_target = None
        self.escape_timer = 0
        self.prev_food = set()
        self.last_eaten_food_pos = None
        self.last_eaten_timer = 0
        self.patrol_target = None

    def register_initial_state(self, game_state):
        self.start = game_state.get_agent_position(self.index)
        CaptureAgent.register_initial_state(self, game_state)
        self.init_beliefs(game_state)
        self.history = []
        self.escape_target = None
        self.escape_timer = 0
        self.prev_food = set(self.get_food_you_are_defending(game_state).as_list())
        self.last_eaten_food_pos = None
        self.last_eaten_timer = 0
        self.patrol_target = None

    def init_beliefs(self, game_state):
        """Initialize uniform belief distribution for each enemy agent."""
        walls = game_state.get_walls()
        all_positions = [(x, y) for x in range(walls.width)
                         for y in range(walls.height) if not walls[x][y]]
        for opponent in self.get_opponents(game_state):
            self.beliefs[opponent] = util.Counter()
            for pos in all_positions:
                self.beliefs[opponent][pos] = 1.0 / len(all_positions)

    def observe(self, game_state):
        """Update beliefs based on observations (visible positions and noisy distances)."""
        my_pos = game_state.get_agent_position(self.index)
        if my_pos is None:
            return
        distances = game_state.get_agent_distances()
        walls = game_state.get_walls()
        for opponent in self.get_opponents(game_state):
            if opponent not in self.beliefs:
                self.init_beliefs(game_state)
            opponent_state = game_state.get_agent_state(opponent)
            opponent_pos = opponent_state.get_position()
            if opponent_pos is not None:
                # Enemy is visible, set belief to exact position
                opponent_pos = nearest_point(opponent_pos)
                self.beliefs[opponent] = util.Counter()
                self.beliefs[opponent][opponent_pos] = 1.0
            else:
                # Enemy not visible, use noisy distance
                if opponent >= len(distances):
                    continue
                noisy_dist = distances[opponent]
                if noisy_dist is not None:
                    new_belief = util.Counter()
                    for pos in self.beliefs[opponent]:
                        x, y = int(pos[0]), int(pos[1])
                        if 0 <= x < walls.width and 0 <= y < walls.height and not walls[x][y]:
                            true_dist = self.get_maze_distance(my_pos, pos)
                            prob = game_state.get_distance_prob(true_dist, noisy_dist)
                            new_belief[pos] = self.beliefs[opponent][pos] * prob
                    if new_belief.total_count() > 0:
                        new_belief.normalize()
                        self.beliefs[opponent] = new_belief

    def elapse_time(self, game_state):
        """Update beliefs to account for time passing (spread probability to neighbors)."""
        walls = game_state.get_walls()
        for opponent in self.get_opponents(game_state):
            if opponent not in self.beliefs:
                continue
            new_belief = util.Counter()
            for pos in self.beliefs[opponent]:
                x, y = int(pos[0]), int(pos[1])
                if 0 <= x < walls.width and 0 <= y < walls.height and not walls[x][y]:
                    # Keep some probability at current position
                    new_belief[pos] += self.beliefs[opponent][pos] * 0.2
                    # Spread probability to neighbors
                    neighbors = Actions.get_legal_neighbors(pos, walls)
                    prob_per_neighbor = self.beliefs[opponent][pos] * 0.8 / max(len(neighbors), 1)
                    for neighbor in neighbors:
                        new_belief[neighbor] += prob_per_neighbor
            if new_belief.total_count() > 0:
                new_belief.normalize()
                self.beliefs[opponent] = new_belief

    def update_beliefs(self, game_state):
        """Update beliefs by first observing, then elapsing time."""
        self.observe(game_state)
        self.elapse_time(game_state)

    def get_most_likely_positions(self):
        """Return the most likely positions for each enemy agent."""
        result = {}
        for opponent in self.beliefs:
            if self.beliefs[opponent].total_count() > 0:
                sorted_positions = self.beliefs[opponent].sorted_keys()
                result[opponent] = sorted_positions[:5] if sorted_positions else []
            else:
                result[opponent] = []
        return result

    def compute_risk_map(self, game_state):
        """Compute a risk map based on enemy belief distributions."""
        walls = game_state.get_walls()
        risk_map = util.Counter()
        R = 3  # Radius for risk propagation
        
        # Get all legal positions
        all_positions = [(x, y) for x in range(walls.width)
                         for y in range(walls.height) if not walls[x][y]]
        
        # Initialize risk map
        for pos in all_positions:
            risk_map[pos] = 0.0
        
        # For each enemy, compute risk based on belief distribution
        for opponent in self.get_opponents(game_state):
            if opponent not in self.beliefs:
                continue
            opponent_state = game_state.get_agent_state(opponent)
            scared_timer = opponent_state.scared_timer if opponent_state else 0
            
            # Only consider dangerous enemies (not scared and on their side)
            if scared_timer > 0:
                continue
            
            # Check if enemy is on their side (defensive position)
            for pos, prob in self.beliefs[opponent].items():
                if prob <= 0:
                    continue
                x, y = int(pos[0]), int(pos[1])
                if not (0 <= x < walls.width and 0 <= y < walls.height and not walls[x][y]):
                    continue
                
                # Check if this position is on enemy's defensive side
                mid_x = walls.width // 2
                if self.red:
                    # We are red, enemy is blue - enemy side is x >= mid_x
                    is_enemy_side = x >= mid_x
                else:
                    # We are blue, enemy is red - enemy side is x < mid_x
                    is_enemy_side = x < mid_x
                
                if not is_enemy_side:
                    continue
                
                # Add risk to all positions within radius R
                for risk_pos in all_positions:
                    dist = self.get_maze_distance(pos, risk_pos)
                    if dist <= R:
                        decay = 1.0 / (dist + 1.0)
                        risk_map[risk_pos] += prob * decay
        
        # Normalize risk map to [0, 1]
        if risk_map.total_count() > 0:
            max_risk = max(risk_map.values()) if risk_map.values() else 0.0
            if max_risk > 0:
                for pos in risk_map:
                    risk_map[pos] = risk_map[pos] / max_risk
        
        return risk_map

    def _smart_defensive_chase(self, game_state, invader_pos, my_pos, invader_state=None):
        """Smart chase strategy for OffensiveAgent on defense."""
        # PRIORITY: Kill if possible (1 step away)
        if self.get_maze_distance(my_pos, invader_pos) <= 1:
             path = self._a_star_path(game_state, my_pos, invader_pos)
             if path: return self._path_to_action(my_pos, path[0])

        boundary = self._get_boundary_positions(game_state)
        if not boundary:
            return None

        dist_to_boundary = min([self.get_maze_distance(invader_pos, b) for b in boundary])
        dist_to_me = self.get_maze_distance(my_pos, invader_pos)
        
        food_carried = invader_state.num_carrying if invader_state else 0
        
        # Strategy 1: Block exit if close and loaded (or if we don't know load but they are close to exit)
        # This prevents them from slipping by while we chase from behind
        if (food_carried > 0 or dist_to_boundary < 5) and dist_to_boundary <= 5:
             exit_point = min(boundary, key=lambda b: self.get_maze_distance(invader_pos, b))
             path = self._a_star_path(game_state, my_pos, exit_point)
             if path: return self._path_to_action(my_pos, path[0])
             
        # Strategy 2: Intercept directly if we are very close
        if dist_to_me <= 3:
             path = self._a_star_path(game_state, my_pos, invader_pos)
             if path: return self._path_to_action(my_pos, path[0])

        # Strategy 3: Cutoff / Intercept Logic
        # If opponent is ahead or far, don't just follow. Find a point to cut them off.
        exit_point = min(boundary, key=lambda b: self.get_maze_distance(invader_pos, b))
        
        # Try to find a point between invader and exit
        intercept_pt = self._find_defensive_cutoff(game_state, invader_pos, exit_point, my_pos)
        if intercept_pt:
             path = self._a_star_path(game_state, my_pos, intercept_pt)
             if path: return self._path_to_action(my_pos, path[0])
             
        return None

    def _find_defensive_cutoff(self, game_state, invader_pos, exit_pos, my_pos):
        """Find a point to cut off invader's escape route."""
        # Find a point that's between invader and exit, but closer to exit
        boundary = self._get_boundary_positions(game_state)
        if not boundary:
            return None
        
        # Get positions near the exit point (within 4 steps) to find a good blocking spot
        walls = game_state.get_walls()
        cutoff_candidates = []
        for dx in range(-4, 5):
            for dy in range(-4, 5):
                candidate = (exit_pos[0] + dx, exit_pos[1] + dy)
                x, y = int(candidate[0]), int(candidate[1])
                if (0 <= x < walls.width and 0 <= y < walls.height and 
                    not walls[x][y]):
                    # Ensure we can reach it reasonably fast
                    dist_to_exit = self.get_maze_distance(candidate, exit_pos)
                    dist_to_invader = self.get_maze_distance(candidate, invader_pos)
                    dist_my_to_cand = self.get_maze_distance(my_pos, candidate)
                    
                    # Valid cutoff if:
                    # 1. It's closer to exit than invader is (blocking path)
                    # 2. We can reach it before invader reaches exit (roughly)
                    if dist_to_exit < dist_to_invader:
                         score = dist_to_exit # Prefer closer to exit
                         cutoff_candidates.append((candidate, score))
        
        if cutoff_candidates:
            # Pick closest to exit
            cutoff_candidates.sort(key=lambda x: x[1])
            return cutoff_candidates[0][0]
        
        return exit_pos

    def _choose_defensive_action(self, game_state):
        """Defensive logic for OffensiveAgent when winning (Patrolling Defensive)."""
        my_pos = game_state.get_agent_position(self.index)
        
        # Safety Check: If we are winning/defending but caught on enemy side, return immediately
        if not self._is_on_defense_side(game_state, my_pos):
             boundary = self._get_boundary_positions(game_state)
             if boundary:
                 # Go to closest boundary
                 best_exit = min(boundary, key=lambda b: self.get_maze_distance(my_pos, b))
                 path = self._a_star_path(game_state, my_pos, best_exit)
                 if path:
                     return self._path_to_action(my_pos, path[0])

        invaders = self._get_all_invaders(game_state)
        
        # Add inferred invader from eaten food logic
        if self.last_eaten_food_pos and self.last_eaten_timer > 0:
            is_covered = False
            for inv in invaders:
                if self.get_maze_distance(inv['pos'], self.last_eaten_food_pos) < 5:
                    is_covered = True
                    break
            if not is_covered:
                 invaders.append({
                    'pos': self.last_eaten_food_pos,
                    'food_carried': 0,
                    'is_visible': False,
                    'agent_index': -1
                 })
        
        # Check if scared - if so, avoid suicide
        my_state = game_state.get_agent_state(self.index)
        if my_state.scared_timer > 0:
             if invaders:
                 closest = min(invaders, key=lambda i: self.get_maze_distance(my_pos, i['pos']))
                 if self.get_maze_distance(my_pos, closest['pos']) < 5:
                     # Too dangerous, STOP or run? STOP is safer to not run into them
                     return Directions.STOP 
             return Directions.STOP 

        target_pos = None
        
        if invaders:
            # Prioritize invaders:
            # 1. Killable (Very close, <= 1 step)
            # 2. High food carried (unless another is very close)
            # 3. Distance
            
            def priority_key(inv):
                dist = self.get_maze_distance(my_pos, inv['pos'])
                food = inv['food_carried']
                
                # Immediate kill chance (very close)
                if dist <= 1:
                    return (1000, food, -dist)
                
                # High food priority, but if another is "very close" (e.g. < 3) maybe target that?
                # The prompt says: "the ones that carry more food are more important unless another one that also carries food is very close"
                # Let's weight food heavily, but give a massive bonus for being VERY close
                
                score = food * 10
                if dist < 3:
                    score += 20 # Equivalent to +2 food
                
                return (score, -dist)
                
            best_target = max(invaders, key=priority_key)
            
            # Use smart defensive chase
            # We need to pass an agent state if possible, or None
            invader_state = None
            if best_target['agent_index'] != -1:
                 invader_state = game_state.get_agent_state(best_target['agent_index'])
            
            action = self._smart_defensive_chase(game_state, best_target['pos'], my_pos, invader_state)
            if action:
                return action
            
            target_pos = best_target['pos']
            
        else:
            # No invaders: PATROL DEFENSIVE FIELD
            # Constantly move over the field looking for enemies.
            # Pick random points on the defense side to visit.
            
            # If we have a patrol target and reached it (or close), pick a new one
            if self.patrol_target and self.get_maze_distance(my_pos, self.patrol_target) <= 2:
                self.patrol_target = None
            
            if not self.patrol_target:
                boundary = self._get_boundary_positions(game_state)
                if boundary:
                    # Pick random point on boundary to ensure we are close to entry points
                    self.patrol_target = random.choice(boundary)
                else:
                    self.patrol_target = self.start
            
            target_pos = self.patrol_target
        
        if target_pos:
            path = self._a_star_path(game_state, my_pos, target_pos)
            if path:
                return self._path_to_action(my_pos, path[0])
                
        return Directions.STOP

    def _get_random_defense_pos(self, game_state):
        """Get a random position on the defensive side to patrol."""
        walls = game_state.get_walls()
        mid_x = walls.width // 2
        
        # Define x range for defense side
        if self.red:
            x_range = range(1, mid_x)
        else:
            x_range = range(mid_x, walls.width - 1)
            
        # Try to find a valid random position
        for _ in range(50):
            x = random.choice(x_range)
            y = random.randint(1, walls.height - 2)
            if not walls[x][y]:
                return (x, y)
        
        return self.start # Fallback

    def _get_all_invaders(self, game_state):
        """Get all invaders with detailed information."""
        invaders = []
        for opponent in self.get_opponents(game_state):
            opponent_state = game_state.get_agent_state(opponent)
            if opponent_state.is_pacman and opponent_state.get_position() is not None:
                pos = nearest_point(opponent_state.get_position())
                invaders.append({
                    'pos': pos,
                    'food_carried': opponent_state.num_carrying,
                    'is_visible': True,
                    'agent_index': opponent
                })
            elif opponent in self.beliefs:
                 for pos, prob in self.beliefs[opponent].items():
                     if prob > 0.5:
                         if self._is_on_defense_side(game_state, pos):
                             invaders.append({
                                'pos': pos,
                                'food_carried': 0,  # Unknown, assume 0 for now
                                'is_visible': False,
                                'agent_index': opponent
                             })
        return invaders

    def _is_on_defense_side(self, game_state, pos):
        walls = game_state.get_walls()
        mid_x = walls.width // 2
        x = int(pos[0])
        if self.red:
            return x < mid_x
        else:
            return x >= mid_x

    def choose_action(self, game_state):
        my_pos = game_state.get_agent_position(self.index)
        my_state = game_state.get_agent_state(self.index)
        if my_pos is None:
            return Directions.STOP

        # Track defensive food loss to infer unseen invaders
        current_food = set(self.get_food_you_are_defending(game_state).as_list())
        if len(current_food) < len(self.prev_food):
             eaten = self.prev_food - current_food
             for food in eaten:
                 self.last_eaten_food_pos = food
                 self.last_eaten_timer = 20
        self.prev_food = current_food
        if self.last_eaten_timer > 0:
            self.last_eaten_timer -= 1
        else:
            self.last_eaten_food_pos = None

        # Update beliefs and risk map to avoid invisible defenders
        self.update_beliefs(game_state)
        self.risk_map = self.compute_risk_map(game_state)
        
        # If winning and not scared, switch to defensive behavior
        score = self.get_score(game_state)
        # Only play defense if winning AND NOT SCARED. If scared, attack!
        if score > 0 and my_state.scared_timer == 0:
            return self._choose_defensive_action(game_state)

        my_pos = nearest_point(my_pos)
        
        # Anti-stuck: detect oscillation and pick a far escape target
        self.history.append(my_pos)
        if len(self.history) > 20:
            self.history.pop(0)

        # If in escape mode, continue
        if self.escape_timer > 0:
            self.escape_timer -= 1
            if self.escape_target:
                # Move determinedly to escape target (ignoring some safety)
                action = self._move_toward_escape(game_state, my_pos, self.escape_target)
                if action: return action
                # If reached or blocked, end escape
                self.escape_timer = 0
                self.escape_target = None
        
        # Check if we are stuck (low variance in recent positions)
        if self._is_stuck():
            self._start_escape(game_state, my_pos)
            if self.escape_target:
                self.escape_timer = 15 # Give it time to relocate
                action = self._move_toward_escape(game_state, my_pos, self.escape_target)
                if action: return action

        # --- Normal Logic (with anti-stall) ---
        score = self.get_score(game_state)
        food_carried = my_state.num_carrying
        dist_to_home = self.get_maze_distance(my_pos, self.start)
        visible_ghosts = get_visible_ghosts(self, game_state)

        # PRIORITY 1: Hunt Scared Ghosts (opportunity to eliminate defenders)
        # Scared ghosts can be eaten for points and reduced defense
        scared_ghosts = [g for g in visible_ghosts if g[1] > 0]
        if scared_ghosts:
            # Find closest scared ghost using maze distance
            closest_ghost = min(scared_ghosts, key=lambda g: self.get_maze_distance(my_pos, g[0]))
            dist_to_ghost = self.get_maze_distance(my_pos, closest_ghost[0])
            
            # Only chase if close (e.g., <= 5 steps) to avoid wasting time
            if dist_to_ghost <= 5:
                action = self._smart_move_toward(game_state, my_pos, closest_ghost[0], visible_ghosts)
                if action: return action

        # 2. PRIORITY: Power Pellet Escape - When being chased with food, grab a capsule if reachable
        # This is checked BEFORE return home to prevent ignoring power pellets while fleeing
        dangerous_ghosts = [(g_pos, timer) for g_pos, timer in visible_ghosts if timer == 0]
        if food_carried > 0 and dangerous_ghosts and my_state.is_pacman:
            capsules = self.get_capsules(game_state)
            if capsules:
                # Find the closest ghost chasing us
                closest_ghost_dist = min(self.get_maze_distance(my_pos, g_pos) for g_pos, _ in dangerous_ghosts)
                
                # Check if any capsule is reachable before the ghost catches us
                # We can reach it if: our distance to capsule < ghost distance to capsule
                # With a small safety margin to ensure we get there first
                SAFETY_MARGIN = 1
                best_escape_capsule = None
                best_capsule_score = float('inf')
                
                for cap in capsules:
                    my_dist_to_cap = self.get_maze_distance(my_pos, cap)
                    # Check if we can reach capsule before any ghost
                    can_reach_safely = True
                    for g_pos, timer in dangerous_ghosts:
                        if timer == 0:
                            ghost_dist_to_cap = self.get_maze_distance(g_pos, cap)
                            # We need to reach the capsule before the ghost
                            if my_dist_to_cap >= ghost_dist_to_cap - SAFETY_MARGIN:
                                can_reach_safely = False
                                break
                    
                    if can_reach_safely:
                        # Prioritize capsules that are closer to us and give more "escape value"
                        # Score = distance to capsule (lower is better)
                        # Bonus for being close (more urgent = higher priority)
                        capsule_score = my_dist_to_cap
                        
                        # Extra priority if ghost is very close (desperate situation)
                        if closest_ghost_dist <= 3:
                            capsule_score -= 5  # Strong incentive when in immediate danger
                        
                        # Extra priority based on food carried (more food = more reason to use capsule)
                        capsule_score -= food_carried * 0.5  # More food = more incentive
                        
                        if capsule_score < best_capsule_score:
                            best_capsule_score = capsule_score
                            best_escape_capsule = cap
                
                if best_escape_capsule:
                    action = self._smart_move_toward(game_state, my_pos, best_escape_capsule, visible_ghosts)
                    if action:
                        return action

        # 3. Return Home
        if my_state.is_pacman and self._should_return_home(food_carried, dist_to_home, visible_ghosts, score):
            detour = opportunistic_return_action(
                self, game_state, my_pos, self.start, visible_ghosts,
                lambda s, g: self._safe_a_star_path(game_state, s, g, visible_ghosts),
                self._path_to_action, risk_map=self.risk_map)
            if detour:
                return detour
            action = self._smart_move_toward(game_state, my_pos, self.start, visible_ghosts)
            if action: return action
            # If blocked returning home, try to survive/escape
            self._start_escape(game_state, my_pos) 
            action = self._move_toward_escape(game_state, my_pos, self.escape_target)
            if action: return action

        # 4. Capsules (normal priority when not fleeing)
        capsule = self._find_best_capsule(game_state, my_pos, visible_ghosts)
        if capsule:
            action = self._smart_move_toward(game_state, my_pos, capsule, visible_ghosts)
            if action: return action

        # 5. Food
        target = self._find_best_food_cluster(game_state, my_pos, visible_ghosts, score)
        if target:
            action = self._smart_move_toward(game_state, my_pos, target, visible_ghosts)
            if action: return action
            # If blocked from food, don't stall -> Escape/Change plan
            self._start_escape(game_state, my_pos)
            if self.escape_target:
                action = self._move_toward_escape(game_state, my_pos, self.escape_target)
                if action: return action

        # 6. Boundary Entry
        boundary_pos = self._get_enemy_boundary(game_state, my_pos)
        if boundary_pos:
            action = self._decide_boundary_entry(game_state, my_pos, boundary_pos, visible_ghosts)
            if action: return action

        # Fallback
        actions = game_state.get_legal_actions(self.index)
        if Directions.STOP in actions: actions.remove(Directions.STOP)
        return random.choice(actions) if actions else Directions.STOP
    
    def _is_stuck(self):
        if len(self.history) < 10: return False
        # Check recent positions for low variance
        unique_pos = set(self.history[-10:])
        return len(unique_pos) <= 3

    def _start_escape(self, game_state, my_pos):
        # Pick a target far away to break the loop
        boundary = self._get_boundary_positions(game_state)
        if not boundary: return
        
        # Filter boundary positions to find one far from here
        # Pick randomly from the top 25% farthest points to ensure variety and avoid deterministic loops
        boundary.sort(key=lambda p: self.get_maze_distance(my_pos, p), reverse=True)
        
        candidates = boundary[:max(1, len(boundary)//4)]
        self.escape_target = random.choice(candidates)
    
    def _get_boundary_positions(self, game_state):
        """Get positions along the boundary."""
        boundary = []
        walls = game_state.get_walls()
        mid_x = walls.width // 2
        
        for y in range(walls.height):
            if not walls[mid_x][y]:
                boundary.append((mid_x, y))
            if mid_x - 1 >= 0 and not walls[mid_x - 1][y]:
                boundary.append((mid_x - 1, y))
            if mid_x + 1 < walls.width and not walls[mid_x + 1][y]:
                boundary.append((mid_x + 1, y))
        
        return boundary

    def _move_toward_escape(self, game_state, start, goal):
        # Use simple A* ignoring threats to get out of local minima
        # But still check for immediate death
        if not goal: return None
        path = self._a_star_path(game_state, start, goal)
        if path:
            next_pos = path[0]
            # Only avoid immediate death
            if self._is_step_safe_immediate(next_pos, get_visible_ghosts(self, game_state)):
                 return self._path_to_action(start, next_pos)
        return None

    def _smart_move_toward(self, game_state, start, goal, visible_ghosts):
        # A* pathfinding that treats unsafe positions as walls
        # This prevents stalling by finding a path AROUND the blocker
        path = self._safe_a_star_path(game_state, start, goal, visible_ghosts)
        if path:
            return self._path_to_action(start, path[0])
        return None

    def _safe_a_star_path(self, game_state, start, goal, visible_ghosts):
        # A* that prunes tiles occupied by active ghosts and their neighbors
        start = nearest_point(start)
        goal = nearest_point(goal)
        if start == goal: return []
        
        walls = game_state.get_walls()
        frontier = util.PriorityQueue()
        frontier.push((start, []), 0)
        visited = set()
        
        # Mark dangerous positions as visited so we don't go there
        for ghost_pos, timer in visible_ghosts:
            if timer == 0:
                ghost_pos = nearest_point(ghost_pos)
                visited.add(ghost_pos)
                # Add neighbors of ghost to be safe (radius 1)
                for n in Actions.get_legal_neighbors(ghost_pos, walls):
                    visited.add(n)

        while not frontier.is_empty():
            current, path = frontier.pop()
            if current == goal: return path + [goal]
            if current in visited and current != start: continue # Allow start even if technically unsafe (to escape)
            visited.add(current)
            
            for neighbor in Actions.get_legal_neighbors(current, walls):
                if neighbor not in visited:
                    new_path = path + [neighbor]
                    cost = len(new_path) + self.get_maze_distance(neighbor, goal)
                    frontier.push((neighbor, new_path), cost)
        return None
        
    def _is_step_safe_immediate(self, pos, visible_ghosts):
        # Minimal safety check for escape mode
        for ghost_pos, timer in visible_ghosts:
            if timer == 0 and self.get_maze_distance(pos, ghost_pos) <= 1:
                return False
        return True

    
    def _decide_boundary_entry(self, game_state, my_pos, boundary_pos, visible_ghosts):
        aggressiveness = self._get_aggressiveness(game_state)
        front_clear = _enemy_front_clear(self, game_state, my_pos, visible_ghosts)

        # If we are very close to food on the other side, take it!
        food_list = self.get_food(game_state).as_list()
        if food_list:
            closest = min(food_list, key=lambda f: self.get_maze_distance(my_pos, f))
            if self.get_maze_distance(my_pos, closest) < 5 and front_clear:
                 return self._move_toward(game_state, my_pos, closest, visible_ghosts)

        if aggressiveness == "losing": # Low aggressiveness logic from before
             if front_clear:
                return self._move_toward(game_state, my_pos, boundary_pos, visible_ghosts)
             return None

        if aggressiveness == "drawing": # Medium aggressiveness logic from before
            if len(visible_ghosts) == 0:
                return self._move_toward(game_state, my_pos, boundary_pos, visible_ghosts)
            if front_clear:
                return self._move_toward(game_state, my_pos, boundary_pos, visible_ghosts)
            return None

        if aggressiveness == "winning": # High aggressiveness logic from before
            return self._move_toward(game_state, my_pos, boundary_pos, visible_ghosts)

    def _local_food_density(self, game_state, center):
        food = self.get_food(game_state).as_list()
        return sum(1 for f in food if self.get_maze_distance(center, f) <= 3)
        
    def _get_aggressiveness(self, game_state):
        score = self.get_score(game_state)
        if score > 0:
            return "winning"
        if score == 0:
            return "drawing"
        return "losing"

    def _should_return_home(self, food_carried, dist_to_home, visible_ghosts, score):
        # Decide whether to cash in food based on lead/deficit and nearby danger
        aggressiveness = self._get_aggressiveness(self.get_current_observation())
        my_pos = self.get_current_observation().get_agent_position(self.index)
        if my_pos is None:
            return False
        my_pos = nearest_point(my_pos)

        # Check visible danger (Active ghosts only)
        visible_danger = False
        # Be more aggressive (riskier) when winning
        SAFE_RADIUS = 3 if aggressiveness == "winning" else 5
        
        for ghost_pos, scared_timer in visible_ghosts:
            if scared_timer == 0:
                if self.get_maze_distance(my_pos, ghost_pos) <= SAFE_RADIUS:
                    visible_danger = True
                    break

        # Check inferred danger from risk map
        inferred_danger = False
        if self.risk_map is not None:
            risk_value = self.risk_map.get(my_pos, 0.0)
            if risk_value > 0.15:
                inferred_danger = True

        # Return home if either visible or inferred danger
        if visible_danger or inferred_danger:
            return True

        # Strategy based on state
        if aggressiveness == "winning":
             # Winning: Take risks, carry MORE to maintain lead
            if food_carried >= 12:
                return True
            # Stay in field to gather more
            return False
        
        elif aggressiveness == "drawing":
            # Drawing: Collect more food in the first run, relying on safety checks to return if threatened
            if food_carried >= 8:
                return True
            
        elif aggressiveness == "losing":
            # Losing: Calculate deficit and aim to overcome it
            # Score is negative when losing, so we need at least abs(score) + buffer to win
            deficit = abs(score)
            required_food = deficit + 3  # Buffer to ensure we actually win, not just tie
            # Also set a minimum threshold to ensure we always get substantial food
            min_food = 8
            target_food = max(required_food, min_food)
            
            if food_carried >= target_food:
                return True
                
        return False

    def _should_wait_for_power_pellet(self, game_state, my_pos, visible_ghosts):
        # Helper to determine if we should hold position instead of eating the last pellet of a cluster
        # Not implemented yet, but useful concept for future
        return False

    def _should_wait_for_power_pellet(self, game_state, my_pos, visible_ghosts):
        # Helper to determine if we should hold position instead of eating the last pellet of a cluster
        # Not implemented yet, but useful concept for future
        return False


    def _find_best_food_cluster(self, game_state, my_pos, visible_ghosts, score):
        # Select food target balancing distance, density, and safety by score state
        aggressiveness = self._get_aggressiveness(game_state)

        food_list = self.get_food(game_state).as_list()
        if not food_list:
            return None

        # Always prefer very close safe food to avoid ignoring it
        safe_food_nearby = []
        for f in food_list:
             if self.get_maze_distance(my_pos, f) <= 5: # Close
                 # Check if safe
                 if self._is_step_safe(f, visible_ghosts):
                     safe_food_nearby.append(f)
        
        if safe_food_nearby:
            return min(safe_food_nearby, key=lambda f: self.get_maze_distance(my_pos, f))

        # Winning: Prioritize food clusters to maximize collection
        if aggressiveness == "winning":
            best_food = None
            best_value = float("inf")
            for f in food_list:
                dist = self.get_maze_distance(my_pos, f)
                density = self._local_food_density(game_state, f)
                # Balance distance and density, but favor clusters slightly
                value = dist - density * 1.5  # Weight density more to favor clusters
                if value < best_value:
                    best_value = value
                    best_food = f
            return best_food

        # Losing: Target clusters / quantities aggressively
        if aggressiveness == "losing":
            # Prioritize high-density clusters to maximize food collection
            best_food = None
            best_value = float("inf")
            for f in food_list:
                dist = self.get_maze_distance(my_pos, f)
                density = self._local_food_density(game_state, f)
                # Heavily weight density to favor clusters, but still consider distance
                value = dist - density * 3.5  # Increased weight for density
                if value < best_value:
                    best_value = value
                    best_food = f
            return best_food

        # Drawing: Safe and quick (closest)
        safe_food = []
        for f in food_list:
            unsafe = False
            # Check visible danger
            for ghost_pos, scared_timer in visible_ghosts:
                if scared_timer == 0:
                    if self.get_maze_distance(f, ghost_pos) <= 4:
                        unsafe = True
                        break
            # Check inferred danger from risk map
            if not unsafe and self.risk_map is not None:
                risk_value = self.risk_map.get(f, 0.0)
                if risk_value > 0.15:
                    unsafe = True
            if not unsafe:
                safe_food.append(f)
        
        if safe_food:
            return min(safe_food, key=lambda f: self.get_maze_distance(my_pos, f))
        
        return min(food_list, key=lambda f: self.get_maze_distance(my_pos, f))


    def _find_best_capsule(self, game_state, my_pos, visible_ghosts):
        # Choose power pellet opportunistically, weighting danger and score state
        aggressiveness = self._get_aggressiveness(game_state)
        capsules = self.get_capsules(game_state)
        score = self.get_score(game_state)

        if not capsules:
            return None

        # Only go for power pellet if we are winning or losing substantially
        # Avoid taking it early in a tie (0-0) to save it for a crucial moment
        if score == 0:
             return None

        # Winning or Losing: Aim for power pellets
        if aggressiveness == "winning" or aggressiveness == "losing":
            best_capsule = None
            best_score = float("inf")
            for c in capsules:
                danger = 0
                # Check visible ghosts (active)
                for ghost_pos, scared_timer in visible_ghosts:
                    if scared_timer == 0:
                        d = self.get_maze_distance(c, ghost_pos)
                        if d < 6:
                            danger += (6 - d)
                # Add risk map danger
                if self.risk_map is not None:
                    risk_value = self.risk_map.get(c, 0.0)
                    danger += risk_value * 10
                value = self.get_maze_distance(my_pos, c) + danger
                if value < best_score:
                    best_score = value
                    best_capsule = c
            return best_capsule

        # Drawing: Be safer, but take if good
        safe_capsules = []
        for c in capsules:
            safe = True
            # Check visible danger
            for ghost_pos, scared_timer in visible_ghosts:
                if scared_timer == 0:
                    if self.get_maze_distance(c, ghost_pos) <= 5:
                        safe = False
                        break
            # Check inferred danger from risk map
            if safe and self.risk_map is not None:
                risk_value = self.risk_map.get(c, 0.0)
                if risk_value > 0.15:
                    safe = False
            if safe:
                safe_capsules.append(c)
        if safe_capsules:
            return min(safe_capsules, key=lambda c: self.get_maze_distance(my_pos, c))
        return None

    def _path_safety_score(self, game_state, start, goal, visible_ghosts):
        path = self._a_star_path(game_state, start, goal)
        if not path:
            return -1000.0
        SAFETY_SLACK = 2
        score = 0
        for pos in path:
            # Check visible ghosts
            for ghost_pos, scared_timer in visible_ghosts:
                dist = self.get_maze_distance(pos, ghost_pos)
                if scared_timer == 0:
                    if dist <= SAFETY_SLACK:
                        score -= 50 / (dist + 0.1)
                    else:
                        score += 1
                else:
                    score += 1  # scared ghosts are safe
            
            # Subtract penalty based on risk map
            if self.risk_map is not None:
                risk_value = self.risk_map.get(pos, 0.0)
                score -= risk_value * 100  # Penalty proportional to risk
        return score

    def _move_toward(self, game_state, start, goal, visible_ghosts):
        path = self._a_star_path(game_state, start, goal)
        if path:
            # Make sure first step is safe (using risk map)
            next_step = path[0]
            if self._is_step_safe(next_step, visible_ghosts):
                return self._path_to_action(start, next_step)
            # If first step not safe, pick a safe neighbor
            neighbors = Actions.get_legal_neighbors(start, game_state.get_walls())
            safe_neighbors = [n for n in neighbors if self._is_step_safe(n, visible_ghosts)]
            if safe_neighbors:
                closest = min(safe_neighbors, key=lambda p: self.get_maze_distance(p, goal))
                return self._path_to_action(start, closest)
        
        # If no path or no safe neighbors, try any neighbor toward goal
        neighbors = Actions.get_legal_neighbors(start, game_state.get_walls())
        if neighbors:
            closest = min(neighbors, key=lambda p: self.get_maze_distance(p, goal))
            return self._path_to_action(start, closest)
        
        # Last resort: any legal action
        actions = game_state.get_legal_actions(self.index)
        if Directions.STOP in actions:
            actions.remove(Directions.STOP)
        return random.choice(actions) if actions else Directions.STOP

    def _is_step_safe(self, pos, visible_ghosts):
        SAFETY_SLACK = 1
        SAFE_RADIUS = 4
        
        # Check visible danger
        visible_danger = False
        for ghost_pos, scared_timer in visible_ghosts:
            if scared_timer == 0:
                dist = self.get_maze_distance(pos, ghost_pos)
                if dist <= SAFETY_SLACK:
                    return False
                if dist <= SAFE_RADIUS:
                    visible_danger = True
        
        # Check inferred danger from risk map
        inferred_danger = False
        if self.risk_map is not None:
            risk_value = self.risk_map.get(pos, 0.0)
            if risk_value > 0.15:
                inferred_danger = True
        
        # Step is unsafe if either visible or inferred danger
        if visible_danger or inferred_danger:
            return False
        
        return True

    def _get_enemy_boundary(self, game_state, my_pos):
        walls = game_state.get_walls()
        mid_x = walls.width // 2
        if self.red:
            boundary_x = mid_x
        else:
            boundary_x = mid_x - 1
        candidates = [(boundary_x, y) for y in range(walls.height) if not walls[boundary_x][y]]
        if not candidates:
            return None
        return min(candidates, key=lambda p: self.get_maze_distance(my_pos, p))

    def _get_boundary_positions(self, game_state):
        """Get positions along the boundary."""
        boundary = []
        walls = game_state.get_walls()
        mid_x = walls.width // 2
        
        for y in range(walls.height):
            if not walls[mid_x][y]:
                boundary.append((mid_x, y))
            if mid_x - 1 >= 0 and not walls[mid_x - 1][y]:
                boundary.append((mid_x - 1, y))
            if mid_x + 1 < walls.width and not walls[mid_x + 1][y]:
                boundary.append((mid_x + 1, y))
        
        return boundary

    def _a_star_path(self, game_state, start, goal):
        start = nearest_point(start)
        goal = nearest_point(goal)
        if start == goal:
            return []
        walls = game_state.get_walls()
        frontier = util.PriorityQueue()
        frontier.push((start, []), 0)
        visited = set()
        while not frontier.is_empty():
            current, path = frontier.pop()
            if current in visited:
                continue
            visited.add(current)
            if current == goal:
                return path + [goal]
            for neighbor in Actions.get_legal_neighbors(current, walls):
                if neighbor not in visited:
                    new_path = path + [neighbor]
                    cost = len(new_path) + self.get_maze_distance(neighbor, goal)
                    frontier.push((neighbor, new_path), cost)
        return None

    def _path_to_action(self, current_pos, next_pos):
        current_pos = nearest_point(current_pos)
        next_pos = nearest_point(next_pos)
        dx = next_pos[0] - current_pos[0]
        dy = next_pos[1] - current_pos[1]
        if dx > 0:
            return Directions.EAST
        elif dx < 0:
            return Directions.WEST
        elif dy > 0:
            return Directions.NORTH
        elif dy < 0:
            return Directions.SOUTH
        return Directions.STOP

