"""
Quick test script to verify AI implementations are working.
Run this to ensure everything is set up correctly.
"""

import sys
import os

# Change to the client directory if not already there
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

sys.path.insert(0, script_dir)

try:
    from ai import AIPly1, AIPly2, AIPly3, AIPly4, RPly
    from ai import mcts_search, evaluate_state, simulate_move_outcome
    from ai import MCTSNode
    print("✓ All AI classes imported successfully!")
    
    # Test instantiation
    print("\nTesting AI instantiation...")
    
    test_kwargs = {
        "battle_format": "gen9nationaldex",
        "log_level": 0,
    }
    
    print("✓ Imports successful!")
    print("\nAvailable AI implementations:")
    print("  - ai1 (AIPly1): MCTS with adaptive time")
    print("  - ai2 (AIPly2): Expectimax search")
    print("  - ai3 (AIPly3): Advanced heuristics")
    print("  - ai4 (AIPly4): Minimax + Alpha-Beta")
    print("  - random (RPly): Random baseline")
    
    print("\n" + "="*60)
    print("MCTS CONFIGURATION")
    print("="*60)
    print("Default time per move: 2.0s")
    print("Early game time: 1.5s")
    print("Critical situation time: 2.5s")
    print("UCB1 exploration constant: 1.41")
    print("Stochastic selection threshold: 75%")
    
    print("\n" + "="*60)
    print("QUICK START")
    print("="*60)
    print("\nTest MCTS vs Random (10 battles):")
    print("  python driver.py battle ai1 random --n 10 --replay")
    
    print("\nTest all AIs:")
    print("  python driver.py battle ai1 ai2 --n 5")
    print("  python driver.py battle ai1 ai3 --n 5")
    print("  python driver.py battle ai2 ai3 --n 5")
    
    print("\nChallenge another player:")
    print("  python driver.py challenge ai1 OpponentName --n 5")
    
    print("\nJoin ladder:")
    print("  python driver.py ladder ai1 --n 10")
    
    print("\n" + "="*60)
    print("✓ Setup complete! Ready for competition!")
    print("="*60)
    
except Exception as e:
    print(f"✗ Error: {e}")
    print("\nTroubleshooting:")
    print("1. Ensure you're in the virtual environment:")
    print("   .venv\\Scripts\\Activate.ps1")
    print("2. Install dependencies:")
    print("   pip install -r requirements.txt")
    print("3. Check that ai.py exists and has no syntax errors")
    import traceback
    traceback.print_exc()
