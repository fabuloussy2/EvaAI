# inspect_memories.py
import requests
import time
from rich.console import Console
from rich.table import Table

console = Console()

def watch_eve():
    url = "http://127.0.0.1:5000/internal/state"
    console.print("[bold cyan]Connected to Eve's Subconscious Monitor...[/bold cyan]\n")
    
    try:
        while True:
            response = requests.get(url)
            if response.status_code == 200:
                data = response.json()
                
                table = Table(title="Eve's Internal Vitals")
                table.add_column("Metric", style="magenta")
                table.add_column("Value", style="green")
                
                table.add_row("Emotion", data['current_emotion'])
                table.add_row("Stored Memories", str(data['memory_b_count']))
                table.add_row("Last Reward", f"{data['recent_reward']:.2f}" if data['recent_reward'] else "N/A")
                
                # Show personality traits
                for trait, val in data['personality'].items():
                    table.add_row(f"Trait: {trait}", f"{val:.2f}")

                console.clear()
                console.print(table)
            
            time.sleep(2) # Refresh every 2 seconds
    except KeyboardInterrupt:
        console.print("\n[yellow]Monitor disconnected.[/yellow]")

if __name__ == "__main__":
    watch_eve()