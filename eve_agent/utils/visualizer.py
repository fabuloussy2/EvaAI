# eve_agent/utils/visualizer.py
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import ProgressBar

console = Console()

class EveVisualizer:
    @staticmethod
    def print_cycle_header(cycle_id: str):
        console.rule(f"[bold cyan]Eve Cognitive Cycle: {cycle_id[:8]}[/bold cyan]")

    @staticmethod
    def print_mood_indicator(emotion: str, reward: float):
        # Choose color based on reward/mood
        color = "green" if reward > 0.6 else "yellow" if reward > 0.3 else "red"
        
        # Create a small progress bar for the Reward
        bar = ProgressBar(total=1.0, completed=reward, width=20)
        
        mood_panel = Panel(
            f"[bold]Emotion:[/bold] {emotion.upper()}\n"
            f"[bold]Reward:[/bold]  {reward:.2f}",
            title="[bold blue]Status[/bold blue]",
            border_style=color,
            expand=False
        )
        console.print(mood_panel)

    @staticmethod
    def print_vai_dashboard(vai: dict):
        table = Table(title="VAI Critique Scores", title_style="bold magenta")
        table.add_column("Axis", style="cyan")
        table.add_column("Score", justify="center")
        table.add_column("Status", justify="right")

        def get_status(val):
            if val >= 4: return "[green]EXCELLENT[/green]"
            if val >= 3: return "[yellow]PASS[/yellow]"
            return "[red]FAIL[/red]"

        table.add_row("V (Validity)", str(vai.get('V', 0)), get_status(vai.get('V', 0)))
        table.add_row("A (Affect)",   str(vai.get('A', 0)), get_status(vai.get('A', 0)))
        table.add_row("I (Identity)", str(vai.get('I', 0)), get_status(vai.get('I', 0)))

        console.print(table)