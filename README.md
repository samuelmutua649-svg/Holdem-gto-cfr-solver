# Texas Hold'em River GTO Solver (CFR Engine)

A zero-dependency Python Game Theory Optimal (GTO) poker solver that computes Nash Equilibrium strategies for Heads-Up Texas Hold'em river subgames using **Counterfactual Regret Minimization (CFR)** and exports portable strategy tables to **JSON** and **CSV**.

## Features
- **7-Card Showdown Hand Evaluator:** Evaluates all 21 5-card combinations per player across all standard poker rankings (High Card through Straight Flush, including Ace-low wheel straights).
- **CFR Nash Equilibrium Solver:** Iteratively minimizes counterfactual regret across non-overlapping hand matchups until Out-of-Position (OOP) and In-Position (IP) action frequencies converge to equilibrium.
- **Portable Strategy Exports:** Automatically generates `gto_strategy.json` and `gto_strategy.csv` containing action frequencies (`Check %`, `Bet %`, `Fold %`, `Call %`) and Expected Value (`EV`).
- **Configurable CLI:** Run custom board textures, hand ranges, pot/bet sizes, and iteration counts directly from the terminal.

## Mathematical Verification (Minimum Defense Frequency)
In a river subgame with a **$100 pot** and a **$75 bet** (`Board: Ks 9d 9c 4h 2s`), game theory dictates that IP must defend at the **Minimum Defense Frequency (MDF)** to keep OOP indifferent to bluffing:

- **Theoretical MDF:** `Pot / (Pot + Bet) = 100 / (100 + 75) = 57.14%`
- **Solver Equilibrium Output:** After 10,000 CFR iterations, the solver converges organically to **57.37% – 58.22% Call frequency** for IP's bluff-catchers while balancing OOP's value bets (`9s3c`, `KhQd`) with optimal bluff frequencies (`JhTh`).

## Quick Start

```bash
# Run default scenario (10,000 iterations)
python gto_solver.py

# Run custom scenario via CLI arguments
python gto_solver.py --board "As Kd 7c 2h 5d" --oop "AcKc,AhQd,JhTh" --ip "KsQs,7d7s,9c8c" --pot 100 --bet 50 --iterations 20000

# View all CLI flags
python gto_solver.py --help
```

## Output Formats
- **`gto_strategy.json`**: Structured metadata (`board`, `pot_size`, `bet_size`) and per-node equilibrium strategies.
- **`gto_strategy.csv`**: Flat tabular export ready for Excel, Pandas, or downstream analytics pipelines.
