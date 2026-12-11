"""
Texas Hold'em River GTO Solver (Counterfactual Regret Minimization)
Author: Samuel Mutua
Zero-dependency Python implementation with JSON & CSV strategy export.
"""
import argparse
import csv
import itertools
import json
from collections import Counter
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple

RANKS = "23456789TJQKA"
SUITS = "cdhs"
RANK_VALUE = {r: i + 2 for i, r in enumerate(RANKS)}


def parse_card(card_str: str) -> Tuple[int, str]:
    """Converts 'As' -> (14, 's')."""
    card_str = card_str.strip()
    return RANK_VALUE[card_str[0].upper()], card_str[1].lower()


def evaluate_5cards(cards: List[Tuple[int, str]]) -> Tuple[int, List[int]]:
    """
    Evaluates a 5-card poker hand and returns a comparable score tuple:
    (hand_rank_category, tie_breaker_ranks)
    """
    ranks = sorted([c[0] for c in cards], reverse=True)
    suits = [c[1] for c in cards]
    is_flush = len(set(suits)) == 1

    # Check straight (including Ace-low wheel A-2-3-4-5)
    unique_ranks = sorted(set(ranks), reverse=True)
    is_straight = False
    straight_high = 0
    if len(unique_ranks) == 5:
        if unique_ranks[0] - unique_ranks[4] == 4:
            is_straight = True
            straight_high = unique_ranks[0]
        elif tuple(unique_ranks) == (14, 5, 4, 3, 2):
            is_straight = True
            straight_high = 5

    if is_straight and is_flush:
        return (8, [straight_high])

    counts = Counter(ranks)
    grouped = sorted(counts.items(), key=lambda x: (x[1], x[0]), reverse=True)
    freq_pattern = tuple(g[1] for g in grouped)
    ordered_ranks = [g[0] for g in grouped]

    if freq_pattern == (4, 1):
        return (7, ordered_ranks)  # Four of a Kind
    if freq_pattern == (3, 2):
        return (6, ordered_ranks)  # Full House
    if is_flush:
        return (5, ranks)          # Flush
    if is_straight:
        return (4, [straight_high])  # Straight
    if freq_pattern == (3, 1, 1):
        return (3, ordered_ranks)  # Three of a Kind
    if freq_pattern == (2, 2, 1):
        return (2, ordered_ranks)  # Two Pair
    if freq_pattern == (2, 1, 1, 1):
        return (1, ordered_ranks)  # One Pair
    return (0, ranks)              # High Card



def evaluate_7cards(hole: List[str], board: List[str]) -> Tuple[int, List[int]]:
    """Finds the best 5-card hand out of 7 cards (2 hole + 5 board)."""
    all_cards = [parse_card(c) for c in (hole + board)]
    return max(evaluate_5cards(list(comb)) for comb in itertools.combinations(all_cards, 5))


class CFRNode:
    """Stores cumulative regrets and strategy sums for one decision point."""

    def __init__(self, actions: List[str]):
        self.actions = actions
        self.regret_sum = [0.0] * len(actions)
        self.strategy_sum = [0.0] * len(actions)

    def get_strategy(self, realization_weight: float) -> List[float]:
        positive_regrets = [max(0.0, r) for r in self.regret_sum]
        norm_sum = sum(positive_regrets)
        if norm_sum > 0:
            strategy = [r / norm_sum for r in positive_regrets]
        else:
            strategy = [1.0 / len(self.actions)] * len(self.actions)

        for i, prob in enumerate(strategy):
            self.strategy_sum[i] += realization_weight * prob
        return strategy

    def get_average_strategy(self) -> Dict[str, float]:
        norm_sum = sum(self.strategy_sum)
        if norm_sum > 0:
            probs = [s / norm_sum for s in self.strategy_sum]
        else:
            probs = [1.0 / len(self.actions)] * len(self.actions)
        return {act: round(prob * 100, 2) for act, prob in zip(self.actions, probs)}


@dataclass
class HandStrategyRow:
    player: str
    hand: str
    decision_node: str
    action_1_name: str
    action_1_pct: float
    action_2_name: str
    action_2_pct: float
    expected_value: float


class HoldemRiverGTOSolver:
    """
    Solves a Heads-Up River Subgame using Counterfactual Regret Minimization (CFR):
      - OOP (Player 1) acts first: ['Check', 'Bet']
      - If OOP Checks -> Showdown for current pot
      - If OOP Bets   -> IP (Player 2) responds: ['Fold', 'Call']
    """

    def __init__(self, board: List[str], oop_range: List[List[str]], ip_range: List[List[str]],
                 pot: float = 100.0, bet_size: float = 75.0):
        self.board = board
        self.oop_range = oop_range
        self.ip_range = ip_range
        self.pot = pot
        self.bet_size = bet_size
        self.nodes: Dict[str, CFRNode] = {}
        self.hand_scores: Dict[str, Tuple[int, List[int]]] = {}

        # Precompute 7-card hand scores for speed
        for hand in oop_range + ip_range:
            key = "".join(hand)
            self.hand_scores[key] = evaluate_7cards(hand, board)

    def _get_node(self, info_set: str, actions: List[str]) -> CFRNode:
        if info_set not in self.nodes:
            self.nodes[info_set] = CFRNode(actions)
        return self.nodes[info_set]

    def _cfr(self, oop_hand: List[str], ip_hand: List[str], history: str,
             p0: float, p1: float) -> float:
        """Returns expected payoff for OOP (Player 1)."""
        oop_key = "".join(oop_hand)
        ip_key = "".join(ip_hand)
        oop_score = self.hand_scores[oop_key]
        ip_score = self.hand_scores[ip_key]

        # Terminal states
        if history == "Check":
            if oop_score > ip_score:
                return self.pot / 2.0
            elif oop_score < ip_score:
                return -self.pot / 2.0
            return 0.0

        if history == "Bet-Fold":
            return self.pot / 2.0

        if history == "Bet-Call":
            total_half_pot = (self.pot / 2.0) + self.bet_size
            if oop_score > ip_score:
                return total_half_pot
            elif oop_score < ip_score:
                return -total_half_pot
            return 0.0

        # Decision nodes
        if history == "":
            # OOP's turn
            actions = ["Check", "Bet"]
            node = self._get_node(f"OOP|{oop_key}|root", actions)
            strategy = node.get_strategy(p0)
            util = [0.0] * 2
            node_util = 0.0
            for i, act in enumerate(actions):
                next_p0 = p0 * strategy[i]
                util[i] = self._cfr(oop_hand, ip_hand, act, next_p0, p1)
                node_util += strategy[i] * util[i]

            for i in range(2):
                regret = util[i] - node_util
                node.regret_sum[i] += p1 * regret
            return node_util

        if history == "Bet":
            # IP's turn facing a bet
            actions = ["Fold", "Call"]
            node = self._get_node(f"IP|{ip_key}|facing_bet", actions)
            strategy = node.get_strategy(p1)
            util = [0.0] * 2
            node_util = 0.0
            for i, act in enumerate(actions):
                next_p1 = p1 * strategy[i]
                # Negate because zero-sum game (IP maximizes -OOP utility)
                util[i] = -self._cfr(oop_hand, ip_hand, f"Bet-{act}", p0, next_p1)
                node_util += strategy[i] * util[i]

            for i in range(2):
                regret = util[i] - node_util
                node.regret_sum[i] += p0 * regret
            return -node_util

        return 0.0

    def solve(self, iterations: int = 10000) -> List[HandStrategyRow]:
        """Runs CFR across all non-overlapping hand matchups."""
        valid_matchups = [
            (oop, ip) for oop in self.oop_range for ip in self.ip_range
            if set(oop).isdisjoint(set(ip))
        ]

        ev_tracker: Dict[str, List[float]] = {}
        for _ in range(iterations):
            for oop_hand, ip_hand in valid_matchups:
                ev = self._cfr(oop_hand, ip_hand, "", 1.0, 1.0)
                oop_k = "".join(oop_hand)
                ip_k = "".join(ip_hand)
                ev_tracker.setdefault(f"OOP|{oop_k}", []).append(ev)
                ev_tracker.setdefault(f"IP|{ip_k}", []).append(-ev)

        results: List[HandStrategyRow] = []
        for info_set, node in sorted(self.nodes.items()):
            player, hand, decision_node = info_set.split("|")
            avg = node.get_average_strategy()
            acts = list(avg.keys())
            mean_ev = round(sum(ev_tracker[f"{player}|{hand}"]) / len(ev_tracker[f"{player}|{hand}"]), 2)
            results.append(HandStrategyRow(
                player=player,
                hand=hand,
                decision_node=decision_node,
                action_1_name=acts[0],
                action_1_pct=avg[acts[0]],
                action_2_name=acts[1],
                action_2_pct=avg[acts[1]],
                expected_value=mean_ev
            ))
        return results

    def export_results(self, rows: List[HandStrategyRow], json_path: str = "gto_strategy.json",
                       csv_path: str = "gto_strategy.csv") -> None:
        payload = {
            "game": "Texas Hold'em River Subgame",
            "board": self.board,
            "pot_size": self.pot,
            "bet_size": self.bet_size,
            "strategies": [asdict(r) for r in rows]
        }
        with open(json_path, "w", encoding="utf-8") as jf:
            json.dump(payload, jf, indent=2)

        with open(csv_path, "w", newline="", encoding="utf-8") as cf:
            writer = csv.DictWriter(cf, fieldnames=list(asdict(rows[0]).keys()))
            writer.writeheader()
            for r in rows:
                writer.writerow(asdict(r))

def parse_hands(range_str: str) -> List[List[str]]:
    """Converts '9s3c,KhQd,JhTh' into [['9s', '3c'], ['Kh', 'Qd'], ['Jh', 'Th']]."""
    hands = []
    for combo in range_str.split(","):
        combo = combo.strip()
        if len(combo) != 4:
            raise ValueError(f"Invalid hand '{combo}'. Use 4 chars like 'AsKd'.")
        hands.append([combo[:2], combo[2:]])
    return hands


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Texas Hold'em River GTO Solver (CFR Engine with JSON/CSV Export)"
    )
    parser.add_argument(
        "--board",
        type=str,
        default="Ks 9d 9c 4h 2s",
        help='5 space-separated board cards (default: "Ks 9d 9c 4h 2s")',
    )
    parser.add_argument(
        "--oop",
        type=str,
        default="9s3c,KhQd,JhTh,8d7d",
        help='Comma-separated OOP hands (default: "9s3c,KhQd,JhTh,8d7d")',
    )
    parser.add_argument(
        "--ip",
        type=str,
        default="KcJd,Ad4c,QhJs",
        help='Comma-separated IP hands (default: "KcJd,Ad4c,QhJs")',
    )
    parser.add_argument("--pot", type=float, default=100.0, help="Starting pot size (default: 100)")
    parser.add_argument("--bet", type=float, default=75.0, help="OOP bet size (default: 75)")
    parser.add_argument("--iterations", type=int, default=10000, help="CFR iterations (default: 10000)")
    parser.add_argument("--json-out", type=str, default="gto_strategy.json", help="Output JSON filename")
    parser.add_argument("--csv-out", type=str, default="gto_strategy.csv", help="Output CSV filename")

    args = parser.parse_args()
    board_cards = args.board.split()
    if len(board_cards) != 5:
        raise ValueError("Board must contain exactly 5 cards (e.g., 'As Kd 7c 2h 5d').")

    oop_hands = parse_hands(args.oop)
    ip_hands = parse_hands(args.ip)

    solver = HoldemRiverGTOSolver(
        board=board_cards,
        oop_range=oop_hands,
        ip_range=ip_hands,
        pot=args.pot,
        bet_size=args.bet,
    )

    print(f"Solving Nash Equilibrium via CFR ({args.iterations:,} iterations)...")
    solved_rows = solver.solve(iterations=args.iterations)
    solver.export_results(solved_rows, json_path=args.json_out, csv_path=args.csv_out)

    print(f"\nBoard: {' '.join(board_cards)} | Pot: ${args.pot:.2f} | Bet Size: ${args.bet:.2f}\n")
    print(f"{'Player':<6} {'Hand':<6} {'Node':<12} {'Action 1':<15} {'Action 2':<15} {'EV ($)':>8}")
    print("-" * 68)
    for r in solved_rows:
        a1 = f"{r.action_1_name}: {r.action_1_pct}%"
        a2 = f"{r.action_2_name}: {r.action_2_pct}%"
        print(f"{r.player:<6} {r.hand:<6} {r.decision_node:<12} {a1:<15} {a2:<15} {r.expected_value:>8.2f}")

    print(f"\nExported portable strategy files: {args.json_out} and {args.csv_out}")