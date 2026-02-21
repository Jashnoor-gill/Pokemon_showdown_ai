from include import Ply, RPly, CHARIZARD, BLASTOISE, VENUSAUR, PIKACHU, Battle, BattleOrder, TEAMS, valid_move, get_pokemon, calc_damage
from poke_env.environment.move import Move
from poke_env.environment.pokemon import Pokemon
from poke_env.environment.status import Status
from poke_env.data import GenData
import numpy as np
import random 
import math
import time
from collections import defaultdict

# ===========================
# MCTS IMPLEMENTATION
# ===========================

class MCTSNode:
    """Node in the Monte Carlo Tree Search"""
    def __init__(self, move=None, parent=None):
        self.move = move  # The move that led to this node
        self.parent = parent
        self.children = []
        self.visits = 0
        self.wins = 0.0
        self.untried_moves = []
        
    def ucb1(self, exploration_constant=1.41):
        """Upper Confidence Bound for Trees"""
        if self.visits == 0:
            return float('inf')
        return (self.wins / self.visits) + exploration_constant * math.sqrt(math.log(self.parent.visits) / self.visits)
    
    def select_child(self):
        """Select child with highest UCB1 value"""
        return max(self.children, key=lambda c: c.ucb1())
    
    def add_child(self, move):
        """Add a new child node"""
        child = MCTSNode(move=move, parent=self)
        self.untried_moves.remove(move)
        self.children.append(child)
        return child
    
    def update(self, result):
        """Update node statistics"""
        self.visits += 1
        self.wins += result

def evaluate_state(battle):
    """
    Evaluate the current battle state from our perspective.
    Returns a score where higher is better for us.
    """
    score = 0.0
    
    # 1. HP advantage - most important
    my_total_hp = sum(p.current_hp_fraction for p in battle.team.values() if p.current_hp_fraction > 0)
    opp_total_hp = sum(p.current_hp_fraction for p in battle.opponent_team.values() if p.current_hp_fraction > 0)
    score += (my_total_hp - opp_total_hp) * 50
    
    # 2. Active Pokemon HP
    if battle.active_pokemon:
        score += battle.active_pokemon.current_hp_fraction * 20
    if battle.opponent_active_pokemon:
        score -= battle.opponent_active_pokemon.current_hp_fraction * 20
    
    # 3. Fainted Pokemon count
    my_fainted = sum(1 for p in battle.team.values() if p.fainted)
    opp_fainted = sum(1 for p in battle.opponent_team.values() if p.fainted)
    score += (opp_fainted - my_fainted) * 30
    
    # 4. Status conditions
    if battle.active_pokemon and battle.active_pokemon.status:
        if battle.active_pokemon.status in [Status.SLP, Status.FRZ]:
            score -= 15
        elif battle.active_pokemon.status == Status.TOX:
            score -= 10
        elif battle.active_pokemon.status in [Status.BRN, Status.PAR]:
            score -= 8
    
    if battle.opponent_active_pokemon and battle.opponent_active_pokemon.status:
        if battle.opponent_active_pokemon.status in [Status.SLP, Status.FRZ]:
            score += 15
        elif battle.opponent_active_pokemon.status == Status.TOX:
            score += 10
        elif battle.opponent_active_pokemon.status in [Status.BRN, Status.PAR]:
            score += 8
    
    # 5. Type advantage for active Pokemon
    if battle.active_pokemon and battle.opponent_active_pokemon:
        try:
            my_pkmn = battle.active_pokemon
            opp_pkmn = get_pokemon(battle.opponent_active_pokemon)
            damages = calc_damage(my_pkmn, opp_pkmn)
            
            # Best damage we can deal
            if damages:
                max_my_damage = max(np.mean(dmg_list) for dmg_list in damages.values() if dmg_list)
                opp_hp = math.floor(opp_pkmn.stats.get("hp", 100) * opp_pkmn.current_hp_fraction)
                if opp_hp > 0:
                    score += min(max_my_damage / opp_hp, 2.0) * 10
            
            # Damage opponent can deal to us
            opp_damages = calc_damage(opp_pkmn, my_pkmn)
            if opp_damages:
                max_opp_damage = max(np.mean(dmg_list) for dmg_list in opp_damages.values() if dmg_list)
                my_hp = math.floor(my_pkmn.stats.get("hp", 100) * my_pkmn.current_hp_fraction)
                if my_hp > 0:
                    score -= min(max_opp_damage / my_hp, 2.0) * 10
        except:
            pass
    
    # 6. Stat boosts
    if battle.active_pokemon:
        for boost_val in battle.active_pokemon.boosts.values():
            score += boost_val * 3
    if battle.opponent_active_pokemon:
        for boost_val in battle.opponent_active_pokemon.boosts.values():
            score -= boost_val * 3
    
    return score

def simulate_move_outcome(battle, move_order):
    """
    Simulate the likely outcome of a move.
    Returns a score estimate without actually executing the move.
    """
    score = 0.0
    
    if isinstance(move_order.order, Move):
        move = move_order.order
        my_pkmn = battle.active_pokemon
        opp_pkmn = get_pokemon(battle.opponent_active_pokemon)
        
        # Calculate damage
        damages = calc_damage(my_pkmn, opp_pkmn)
        if move.id in damages:
            avg_damage = np.mean(damages[move.id])
            
            # Factor in accuracy
            accuracy = move.accuracy if move.accuracy else 100
            expected_damage = avg_damage * (accuracy / 100.0)
            
            # Normalize by opponent HP
            opp_hp = math.floor(opp_pkmn.stats.get("hp", 100) * opp_pkmn.current_hp_fraction)
            if opp_hp > 0:
                score += min(expected_damage / opp_hp, 1.0) * 30
            
            # OHKO bonus
            if expected_damage >= opp_hp:
                score += 20
            
            # Recoil penalty
            if move.recoil:
                score -= move.recoil * 5
        
        # Status move value
        if move.base_power == 0:
            if "toxic" in move.id or "thunder wave" in move.id:
                score += 15
            elif "recover" in move.id or "roost" in move.id:
                if my_pkmn.current_hp_fraction < 0.5:
                    score += 25
            elif "swordsdance" in move.id or "nastyplot" in move.id:
                if my_pkmn.current_hp_fraction > 0.6:
                    score += 20
    
    elif isinstance(move_order.order, Pokemon):
        # Switching
        switch_pkmn = move_order.order
        opp_pkmn = get_pokemon(battle.opponent_active_pokemon)
        
        # Calculate type advantage of switch-in
        try:
            damages = calc_damage(switch_pkmn, opp_pkmn)
            if damages:
                max_damage = max(np.mean(dmg_list) for dmg_list in damages.values() if dmg_list)
                score += max_damage * 0.05
            
            # Defensive switch value
            opp_damages = calc_damage(opp_pkmn, switch_pkmn)
            if opp_damages:
                max_opp_damage = max(np.mean(dmg_list) for dmg_list in opp_damages.values() if dmg_list)
                # Prefer switch if current mon would get KO'd
                if max_opp_damage < switch_pkmn.stats.get("hp", 100) * switch_pkmn.current_hp_fraction:
                    score += 15
        except:
            pass
    
    return score

def mcts_rollout(battle, depth=3):
    """
    Perform a random rollout simulation to estimate game outcome.
    Uses heuristics for speed.
    """
    score = evaluate_state(battle)
    
    # Quick depth-limited rollout
    for _ in range(depth):
        moves = Ply.possible_moves(battle)
        if not moves:
            break
        
        # Simulate a random move
        move = random.choice(moves)
        score += simulate_move_outcome(battle, move) * 0.3  # Discount future
    
    return score

def mcts_search(battle, time_limit=2.0, iterations=None):
    """
    Perform Monte Carlo Tree Search to find the best move.
    
    Args:
        battle: Current battle state
        time_limit: Maximum time in seconds (default 2.0)
        iterations: Max iterations (None = time-based only)
    
    Returns:
        Best BattleOrder
    """
    root = MCTSNode()
    possible_moves = Ply.possible_moves(battle)
    
    if not possible_moves:
        return Ply.choose_default_move()
    
    if len(possible_moves) == 1:
        return possible_moves[0]
    
    root.untried_moves = possible_moves[:]
    
    start_time = time.time()
    iteration = 0
    
    while True:
        # Check time limit
        if time.time() - start_time > time_limit:
            break
        if iterations and iteration >= iterations:
            break
        
        iteration += 1
        node = root
        
        # Selection - traverse tree using UCB1
        while node.untried_moves == [] and node.children != []:
            node = node.select_child()
        
        # Expansion - add new child if possible
        if node.untried_moves:
            move = random.choice(node.untried_moves)
            node = node.add_child(move)
        
        # Simulation - evaluate this move
        result = simulate_move_outcome(battle, node.move)
        result += mcts_rollout(battle, depth=2)
        
        # Normalize result to [0, 1] approximately
        result = 1 / (1 + math.exp(-result / 50.0))
        
        # Backpropagation
        while node is not None:
            node.update(result)
            node = node.parent
    
    # Select best move based on visit count (most robust)
    if not root.children:
        # Fallback if no children were created
        return possible_moves[0]
    
    best_child = max(root.children, key=lambda c: c.visits)
    
    # Optional: Add randomization among top moves to avoid predictability
    top_children = sorted(root.children, key=lambda c: c.wins / c.visits if c.visits > 0 else 0, reverse=True)
    if len(top_children) > 1:
        # 75% threshold stochastic selection
        best_score = top_children[0].wins / top_children[0].visits if top_children[0].visits > 0 else 0
        threshold = best_score * 0.75
        candidates = [c for c in top_children if (c.wins / c.visits if c.visits > 0 else 0) >= threshold]
        
        if len(candidates) > 1:
            # Weight by visit count
            weights = [c.visits for c in candidates]
            best_child = random.choices(candidates, weights=weights, k=1)[0]
    
    return best_child.move

"""
Use Ply.possible_moves(battle) to get a list of all possible actions that you can take.
Function valid_move(battle, move) returns True if the chosen move passes basic sanity checks for the current battle.
Still, try to make sure your chosen move is in the possible moves returned by Ply.possible_moves.
order = Pokemon to switch, or move to use
"""
"""
Use battle.active_pokemon to get the Pokemon object for your current active pokemon
Use battle.opponent_active_pokemon to get the Pokemon object for the opponent's current active pokemon
Use battle.team or battle.opponent_team to get a dict of <identifier, Pokemon object> for either side's team
"""
"""
Use pokemon.current_hp_fraction to get the hp % of a pokemon.
Use pokemon.types to get the list of types for a pokemon 
Use get_pokemon(pokemon) on the pokemon object, to get the moves and stats for the opponent pokemon
These can be accessed using pokemon.moves (which returns a dict of <identifier, Move object>)
and pokemon.stats (which returns a dict of <stat, stat value>)
You can use math.floor(pokemon.stats["hp"] * pokemon.current_hp_fraction) to find the absolute
value of hp remaining.
Use calc_damage(pkmn1, pkmn2) to get a dict of <move, damage_values> for each move of pkmn1 against pkmn2.
damage_values is a list of 16 integers, each of which is equally likely to be the amount of damage dealt.
There is a 1/24 chance of a critical hit, and you can do calc_damage(pkmn1, pkmn2, is_crit=True) to find
the damage_values in case of a critical hit.
You can subtract this value from the value of hp remaining, to get the pokemon's new hp after 
the attack. Do NOT edit the pokemon._current_hp field as it is private (maintained by the simulator),
instead just use the method described above to track the hp.
"""
"""
Use pokemon.status_counter to find the turn count for sleep / toxic.
Use pokemon.status to find the status of a Pokemon 
(Status.SLP = sleeping, Status.TOX = toxic poison)
Use pokemon.effects to get a dict of active effects on a Pokemon, eg Effect.TAUNT
"""
"""
Use move.type to find the type of a move
Use move.type.damage_multiplier(*pokemon.types, type_chart=GenData.from_gen(7).type_chart) to find move effectiveness on pokemon object
Use move.base_power and move.accuracy to find the details of a move.
Use move.recoil to find % of damage dealt by move as recoil.
Use move.current_pp to find the remaining pp for a move.
You can use compare this value to figure out the move of the opponent on the previous turn.
"""
"""
The Ply.possible_moves returns a list of BattleOrder objects.
Each of them are either:
object.order is a Move (indicating an attack)
object.order is a Pokemon (indicating a switch)
"""
"""
The choose_move_strongest(battle) function is given, to give an idea of a basic AI that is (much) better than random.
It picks the move that is strongest against the current opposite Pokemon.
How can you improve it?
It does not use status moves (Sleep Powder, Toxic, Taunt, Recover). 
It does not switch Pokemon or account for enemy switching. 
It does not account for the enemy Pokemon damage dealt to you.
It does not account for the enemy Pokemon being faster than you (and possible KOing you first).
"""
def choose_move_strongest(battle):
    all_moves = Ply.possible_moves(battle)
    my_pkmn = battle.active_pokemon
    enem_pkmn = get_pokemon(battle.opponent_active_pokemon)
    damages = calc_damage(my_pkmn, enem_pkmn)
    max_damages = []

    for move in all_moves:
        # print(move.order, end = " ")
        if isinstance(move.order, Move):
            max_damages.append(np.mean(damages[move.order.id]))
        elif isinstance(move.order, Pokemon) and my_pkmn.status == Status.FNT:
            # select next Pokemon to send out, when current Pokemon has fainted
                # next_damages = calc_damage(move.order, enem_pkmn)
                # max_damages.append(max([np.mean(x) for x in next_damages.values()]))
            max_damages.append(0)
        else:
            max_damages.append(0)

    # print()
    # print("Damage of each choice ", max_damages)

    best_move = all_moves[np.argmax(max_damages)]
    return best_move

class AIPly1(RPly):
    """
    MCTS-based AI with adaptive time management.
    Uses Monte Carlo Tree Search to find optimal moves.
    """
    TEAM = CHARIZARD

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.turn_count = 0
        self.opponent_revealed_moves = set()
        self.time_per_move = 2.0  # Base time allocation
        
    def teampreview(self, battle):
        """Choose lead Pokemon based on matchup evaluation"""
        mon_performance = {}
        
        for i, mon in enumerate(battle.team.values()):
            score = 0
            mon = get_pokemon(mon)
            
            # Evaluate against opponent team
            for opp in battle.opponent_team.values():
                opp = get_pokemon(opp)
                try:
                    # Calculate damage advantage
                    my_damages = calc_damage(mon, opp)
                    opp_damages = calc_damage(opp, mon)
                    
                    if my_damages:
                        avg_my_dmg = np.mean([np.mean(d) for d in my_damages.values()])
                        score += avg_my_dmg / 100
                    
                    if opp_damages:
                        avg_opp_dmg = np.mean([np.mean(d) for d in opp_damages.values()])
                        score -= avg_opp_dmg / 100
                except:
                    score += random.random() * 10
            
            mon_performance[i] = score
        
        # Sort by performance
        ordered_mons = sorted(mon_performance, key=lambda k: -mon_performance[k])
        return "/team " + "".join([str(i + 1) for i in ordered_mons])

    def choose_move(self, battle):
        """
        Choose move using MCTS with adaptive time allocation.
        """
        self.turn_count += 1
        
        # Adaptive time management
        time_limit = self.time_per_move
        
        # Reduce time if we're running low
        if hasattr(battle, 'rqid') and hasattr(self, '_start_time'):
            # Adjust based on remaining time (if available)
            # This is a placeholder - actual time tracking would need server integration
            pass
        
        # Early game: less time needed (fewer options)
        if self.turn_count <= 3:
            time_limit = 1.5
        # Critical situations: more time
        elif battle.active_pokemon and battle.active_pokemon.current_hp_fraction < 0.3:
            time_limit = 2.5
        # Late game with few Pokemon: more calculation
        elif sum(1 for p in battle.team.values() if not p.fainted) <= 2:
            time_limit = 2.5
        
        # Use MCTS to find best move
        try:
            best_move = mcts_search(battle, time_limit=time_limit)
            
            # Validate the move
            if valid_move(battle, best_move):
                return best_move
            else:
                # Fallback to greedy
                return choose_move_strongest(battle)
        except Exception as e:
            # Fallback on any error
            print(f"MCTS error: {e}, falling back to greedy")
            return choose_move_strongest(battle)

class AIPly2(RPly):
    """
    Expectimax AI - handles probabilistic outcomes explicitly.
    Good for situations where you want to model damage variance.
    """
    TEAM = BLASTOISE

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def teampreview(self, battle):
        """Choose lead Pokemon"""
        mon_performance = {}
        
        for i, mon in enumerate(battle.team.values()):
            score = 0
            mon = get_pokemon(mon)
            
            for opp in battle.opponent_team.values():
                opp = get_pokemon(opp)
                try:
                    my_damages = calc_damage(mon, opp)
                    if my_damages:
                        score += np.mean([np.mean(d) for d in my_damages.values()])
                except:
                    score += random.random() * 50
            
            mon_performance[i] = score
        
        ordered_mons = sorted(mon_performance, key=lambda k: -mon_performance[k])
        return "/team " + "".join([str(i + 1) for i in ordered_mons])

    def expectimax(self, battle, depth=2, is_max=True):
        """
        Expectimax algorithm - assumes opponent plays optimally,
        uses expected values for chance nodes.
        """
        if depth == 0:
            return evaluate_state(battle), None
        
        moves = Ply.possible_moves(battle)
        if not moves:
            return evaluate_state(battle), None
        
        if is_max:
            # Our turn - maximize
            best_score = float('-inf')
            best_move = None
            
            for move in moves:
                # Simulate move outcome with expectation over damage rolls
                move_score = simulate_move_outcome(battle, move)
                
                # Add future expectation (opponent's turn)
                future_score, _ = self.expectimax(battle, depth - 1, is_max=False)
                total_score = move_score + 0.7 * future_score
                
                if total_score > best_score:
                    best_score = total_score
                    best_move = move
            
            return best_score, best_move
        else:
            # Opponent's turn - expected value
            # Assume opponent chooses randomly (we don't know their moves)
            total_score = 0.0
            
            # Simplified: assume opponent attacks with average move
            opp_pkmn = get_pokemon(battle.opponent_active_pokemon)
            my_pkmn = battle.active_pokemon
            
            try:
                opp_damages = calc_damage(opp_pkmn, my_pkmn)
                if opp_damages:
                    avg_damage = np.mean([np.mean(d) for d in opp_damages.values()])
                    total_score = -avg_damage * 0.3
            except:
                total_score = -10
            
            return total_score, None

    def choose_move(self, battle):
        """Choose move using Expectimax search"""
        try:
            _, best_move = self.expectimax(battle, depth=2, is_max=True)
            
            if best_move and valid_move(battle, best_move):
                return best_move
            else:
                return choose_move_strongest(battle)
        except Exception as e:
            print(f"Expectimax error: {e}, falling back")
            return choose_move_strongest(battle)

class AIPly3(RPly):
    """
    Advanced Heuristic AI - fast decision making with smart heuristics.
    Considers switches, status moves, and tactical play.
    """
    TEAM = VENUSAUR

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def teampreview(self, battle):
        """Choose lead Pokemon"""
        mon_performance = {}
        
        for i, mon in enumerate(battle.team.values()):
            score = 0
            mon = get_pokemon(mon)
            
            for opp in battle.opponent_team.values():
                opp = get_pokemon(opp)
                try:
                    my_damages = calc_damage(mon, opp)
                    if my_damages:
                        score += np.mean([np.mean(d) for d in my_damages.values()])
                except:
                    score += random.random() * 50
            
            mon_performance[i] = score
        
        ordered_mons = sorted(mon_performance, key=lambda k: -mon_performance[k])
        return "/team " + "".join([str(i + 1) for i in ordered_mons])

    def evaluate_move_smart(self, battle, move_order):
        """
        Smarter move evaluation considering tactics.
        """
        score = 0.0
        my_pkmn = battle.active_pokemon
        opp_pkmn = get_pokemon(battle.opponent_active_pokemon)
        
        if isinstance(move_order.order, Move):
            move = move_order.order
            
            # Calculate expected damage
            damages = calc_damage(my_pkmn, opp_pkmn)
            if move.id in damages:
                avg_damage = np.mean(damages[move.id])
                accuracy = move.accuracy if move.accuracy else 100
                expected_damage = avg_damage * (accuracy / 100.0)
                
                opp_hp = math.floor(opp_pkmn.stats.get("hp", 100) * opp_pkmn.current_hp_fraction)
                
                # OHKO is great
                if expected_damage >= opp_hp:
                    score += 100
                elif expected_damage > 0:
                    score += (expected_damage / opp_hp) * 50
                
                # Avoid recoil if low HP
                if move.recoil and my_pkmn.current_hp_fraction < 0.5:
                    score -= move.recoil * 30
            
            # Status moves
            if move.base_power == 0:
                # Recovery when low HP
                if "recover" in move.id or "roost" in move.id or "synthesis" in move.id:
                    if my_pkmn.current_hp_fraction < 0.5:
                        score += 60
                    elif my_pkmn.current_hp_fraction < 0.8:
                        score += 30
                
                # Setup moves when safe
                if "swordsdance" in move.id or "nastyplot" in move.id or "dragondance" in move.id:
                    if my_pkmn.current_hp_fraction > 0.7:
                        score += 40
                
                # Status infliction
                if "toxic" in move.id or "willowisp" in move.id:
                    if not opp_pkmn.status:
                        score += 50
                
                if "thunderwave" in move.id or "stunspore" in move.id:
                    if not opp_pkmn.status:
                        score += 45
                
                if "sleeppowder" in move.id or "spore" in move.id:
                    if not opp_pkmn.status:
                        score += 55
        
        elif isinstance(move_order.order, Pokemon):
            # Switching
            switch_pkmn = move_order.order
            
            # Don't switch to fainted Pokemon
            if switch_pkmn.fainted:
                return -1000
            
            # Don't switch to current Pokemon
            if switch_pkmn == my_pkmn:
                return -1000
            
            # Calculate matchup
            try:
                switch_damages = calc_damage(switch_pkmn, opp_pkmn)
                opp_damages_to_switch = calc_damage(opp_pkmn, switch_pkmn)
                
                if switch_damages:
                    max_switch_dmg = max(np.mean(d) for d in switch_damages.values())
                    score += max_switch_dmg * 0.3
                
                # Good defensive switch
                if opp_damages_to_switch:
                    max_opp_dmg_to_switch = max(np.mean(d) for d in opp_damages_to_switch.values())
                    switch_hp = math.floor(switch_pkmn.stats.get("hp", 100) * switch_pkmn.current_hp_fraction)
                    
                    # Safe switch tanks the hit
                    if max_opp_dmg_to_switch < switch_hp * 0.5:
                        score += 30
                    
                    # Emergency switch if current mon in danger
                    opp_damages_to_current = calc_damage(opp_pkmn, my_pkmn)
                    if opp_damages_to_current:
                        max_opp_dmg_current = max(np.mean(d) for d in opp_damages_to_current.values())
                        my_hp = math.floor(my_pkmn.stats.get("hp", 100) * my_pkmn.current_hp_fraction)
                        
                        if max_opp_dmg_current >= my_hp * 0.8:  # About to get KO'd
                            score += 50
            except:
                score += 10
        
        return score

    def choose_move(self, battle):
        """Choose move using advanced heuristics"""
        try:
            all_moves = Ply.possible_moves(battle)
            if not all_moves:
                return Ply.choose_default_move()
            
            # Evaluate all moves
            move_scores = []
            for move in all_moves:
                score = self.evaluate_move_smart(battle, move)
                move_scores.append((score, move))
            
            # Sort by score
            move_scores.sort(reverse=True, key=lambda x: x[0])
            
            # Stochastic selection from top moves
            top_moves = [m for s, m in move_scores if s >= move_scores[0][0] * 0.8]
            if top_moves:
                return random.choice(top_moves)
            else:
                return move_scores[0][1]
        except Exception as e:
            print(f"Heuristic error: {e}, falling back")
            return choose_move_strongest(battle)

class AIPly4(RPly):
    """
    Minimax AI with Alpha-Beta Pruning.
    Assumes deterministic outcomes (uses average damage).
    """
    TEAM = PIKACHU

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def teampreview(self, battle):
        """Choose lead Pokemon"""
        mon_performance = {}
        
        for i, mon in enumerate(battle.team.values()):
            score = 0
            mon = get_pokemon(mon)
            
            for opp in battle.opponent_team.values():
                opp = get_pokemon(opp)
                try:
                    my_damages = calc_damage(mon, opp)
                    if my_damages:
                        score += np.mean([np.mean(d) for d in my_damages.values()])
                except:
                    score += random.random() * 50
            
            mon_performance[i] = score
        
        ordered_mons = sorted(mon_performance, key=lambda k: -mon_performance[k])
        return "/team " + "".join([str(i + 1) for i in ordered_mons])

    def minimax(self, battle, depth, alpha, beta, is_maximizing):
        """
        Minimax with alpha-beta pruning.
        """
        if depth == 0:
            return evaluate_state(battle), None
        
        moves = Ply.possible_moves(battle)
        if not moves:
            return evaluate_state(battle), None
        
        if is_maximizing:
            max_eval = float('-inf')
            best_move = None
            
            for move in moves:
                # Estimate move value
                move_value = simulate_move_outcome(battle, move)
                
                # Recurse for opponent's response
                eval_score, _ = self.minimax(battle, depth - 1, alpha, beta, False)
                total_eval = move_value + 0.8 * eval_score
                
                if total_eval > max_eval:
                    max_eval = total_eval
                    best_move = move
                
                alpha = max(alpha, eval_score)
                if beta <= alpha:
                    break  # Beta cutoff
            
            return max_eval, best_move
        else:
            min_eval = float('inf')
            best_move = None
            
            # Opponent tries to minimize our score
            # Simplified: assume opponent does average damage
            try:
                opp_pkmn = get_pokemon(battle.opponent_active_pokemon)
                my_pkmn = battle.active_pokemon
                opp_damages = calc_damage(opp_pkmn, my_pkmn)
                
                if opp_damages:
                    avg_opp_damage = np.mean([np.mean(d) for d in opp_damages.values()])
                    min_eval = -avg_opp_damage * 0.5
            except:
                min_eval = -20
            
            beta = min(beta, min_eval)
            return min_eval, None

    def choose_move(self, battle):
        """Choose move using Minimax with alpha-beta pruning"""
        try:
            _, best_move = self.minimax(battle, depth=3, alpha=float('-inf'), beta=float('inf'), is_maximizing=True)
            
            if best_move and valid_move(battle, best_move):
                return best_move
            else:
                return choose_move_strongest(battle)
        except Exception as e:
            print(f"Minimax error: {e}, falling back")
            return choose_move_strongest(battle)