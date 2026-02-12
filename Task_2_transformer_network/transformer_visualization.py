"""
Transformer Visualization Script
Generates visualizations for:
1. Attention Mechanism (Attention weights heatmap)
2. Positional Encoding patterns

Purpose: Educational visualization for transformer networks in cybersecurity
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patches as mpatches

# Set style for better-looking plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def generate_attention_weights(seq_length=10, seed=42):
    """
    Generate sample attention weights matrix
    
    Args:
        seq_length: Length of the sequence
        seed: Random seed for reproducibility
    
    Returns:
        Attention weights matrix (seq_length x seq_length)
    """
    np.random.seed(seed)
    
    # Generate random attention scores
    attention_scores = np.random.rand(seq_length, seq_length)
    
    # Make the attention more focused (higher values near diagonal)
    for i in range(seq_length):
        for j in range(seq_length):
            distance = abs(i - j)
            attention_scores[i, j] *= np.exp(-distance / 3)
    
    # Apply softmax to each row to normalize
    attention_weights = np.zeros_like(attention_scores)
    for i in range(seq_length):
        exp_scores = np.exp(attention_scores[i])
        attention_weights[i] = exp_scores / np.sum(exp_scores)
    
    return attention_weights

def visualize_attention_mechanism(attention_weights, save_path='attention_mechanism.png'):
    """
    Create a comprehensive visualization of the attention mechanism
    
    Args:
        attention_weights: Attention weights matrix
        save_path: Path to save the figure
    """
    fig = plt.figure(figsize=(16, 10))
    
    # Create grid layout
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3, 
                          left=0.08, right=0.95, top=0.93, bottom=0.08)
    
    # Main title
    fig.suptitle('Attention Mechanism Visualization', fontsize=20, fontweight='bold')
    
    # 1. Attention Heatmap (large, main visualization)
    ax1 = fig.add_subplot(gs[0:, 0:2])
    
    seq_length = attention_weights.shape[0]
    tokens = [f'Token {i+1}' for i in range(seq_length)]
    
    # Create heatmap
    im = ax1.imshow(attention_weights, cmap='YlOrRd', aspect='auto', interpolation='nearest')
    
    # Set ticks and labels
    ax1.set_xticks(np.arange(seq_length))
    ax1.set_yticks(np.arange(seq_length))
    ax1.set_xticklabels(tokens, rotation=45, ha='right')
    ax1.set_yticklabels(tokens)
    
    ax1.set_xlabel('Key/Value Tokens', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Query Tokens', fontsize=12, fontweight='bold')
    ax1.set_title('Attention Weight Matrix\n(Rows are normalized to sum to 1)', 
                  fontsize=14, fontweight='bold', pad=20)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label('Attention Weight', rotation=270, labelpad=20, fontsize=11)
    
    # Add grid
    ax1.set_xticks(np.arange(seq_length + 1) - 0.5, minor=True)
    ax1.set_yticks(np.arange(seq_length + 1) - 0.5, minor=True)
    ax1.grid(which='minor', color='white', linestyle='-', linewidth=2)
    
    # Add text annotations for high attention values
    for i in range(seq_length):
        for j in range(seq_length):
            if attention_weights[i, j] > 0.15:  # Show only significant weights
                text = ax1.text(j, i, f'{attention_weights[i, j]:.2f}',
                              ha="center", va="center", color="black", 
                              fontsize=8, fontweight='bold')
    
    # 2. Query-Key-Value Illustration
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axis('off')
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    
    # Draw boxes for Q, K, V
    box_width, box_height = 2.5, 1.2
    y_positions = [7.5, 5, 2.5]
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    labels = ['Query (Q)', 'Key (K)', 'Value (V)']
    
    for y, color, label in zip(y_positions, colors, labels):
        box = FancyBboxPatch((1, y - box_height/2), box_width, box_height,
                            boxstyle="round,pad=0.1", 
                            edgecolor='black', facecolor=color, 
                            linewidth=2, alpha=0.7)
        ax2.add_patch(box)
        ax2.text(2.25, y, label, ha='center', va='center', 
                fontsize=11, fontweight='bold')
    
    # Add arrows and formulas
    ax2.annotate('', xy=(6, 6.5), xytext=(4, 7.2),
                arrowprops=dict(arrowstyle='->', lw=2, color='black'))
    ax2.annotate('', xy=(6, 6.5), xytext=(4, 5),
                arrowprops=dict(arrowstyle='->', lw=2, color='black'))
    
    ax2.text(5, 6.8, 'QK^T', fontsize=9, ha='center', 
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Similarity scores
    sim_box = FancyBboxPatch((5.5, 5.8), 2.5, 1.4,
                            boxstyle="round,pad=0.1",
                            edgecolor='black', facecolor='#FFE66D',
                            linewidth=2, alpha=0.7)
    ax2.add_patch(sim_box)
    ax2.text(6.75, 6.5, 'Similarity\nScores', ha='center', va='center',
            fontsize=10, fontweight='bold')
    
    # Softmax
    ax2.annotate('', xy=(6.75, 4.5), xytext=(6.75, 5.5),
                arrowprops=dict(arrowstyle='->', lw=2, color='black'))
    ax2.text(7.8, 5, 'softmax', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    
    # Attention weights
    weight_box = FancyBboxPatch((5.5, 3.2), 2.5, 1,
                               boxstyle="round,pad=0.1",
                               edgecolor='black', facecolor='#95E1D3',
                               linewidth=2, alpha=0.7)
    ax2.add_patch(weight_box)
    ax2.text(6.75, 3.7, 'Attention\nWeights', ha='center', va='center',
            fontsize=10, fontweight='bold')
    
    # Weighted sum with V
    ax2.annotate('', xy=(4.5, 2.5), xytext=(5.5, 3.5),
                arrowprops=dict(arrowstyle='->', lw=2, color='black'))
    ax2.text(4.5, 3.2, '×', fontsize=14, ha='center', fontweight='bold')
    
    # Output
    out_box = FancyBboxPatch((3.5, 0.8), 2.5, 1,
                            boxstyle="round,pad=0.1",
                            edgecolor='black', facecolor='#F38181',
                            linewidth=2, alpha=0.7)
    ax2.add_patch(out_box)
    ax2.text(4.75, 1.3, 'Output', ha='center', va='center',
            fontsize=11, fontweight='bold')
    
    ax2.set_title('Attention Computation Flow', fontsize=12, fontweight='bold', pad=10)
    
    # 3. Row-wise attention distribution for selected query
    ax3 = fig.add_subplot(gs[1, 2])
    
    query_idx = 4  # Middle token
    attention_dist = attention_weights[query_idx]
    
    bars = ax3.bar(range(seq_length), attention_dist, 
                   color='steelblue', alpha=0.7, edgecolor='black', linewidth=1.5)
    
    # Highlight the highest attention
    max_idx = np.argmax(attention_dist)
    bars[max_idx].set_color('coral')
    bars[max_idx].set_edgecolor('darkred')
    bars[max_idx].set_linewidth(2)
    
    ax3.set_xlabel('Token Position', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Attention Weight', fontsize=11, fontweight='bold')
    ax3.set_title(f'Attention Distribution for Query Token {query_idx+1}', 
                 fontsize=11, fontweight='bold')
    ax3.set_xticks(range(seq_length))
    ax3.set_xticklabels([f'T{i+1}' for i in range(seq_length)])
    ax3.grid(axis='y', alpha=0.3, linestyle='--')
    ax3.set_ylim(0, max(attention_dist) * 1.2)
    
    # Add value annotations
    for i, v in enumerate(attention_dist):
        if v > 0.05:  # Only show significant values
            ax3.text(i, v + 0.01, f'{v:.2f}', ha='center', va='bottom', 
                    fontsize=8, fontweight='bold')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Attention mechanism visualization saved to: {save_path}")
    plt.close()

def compute_positional_encoding(max_seq_length=50, d_model=128):
    """
    Compute sinusoidal positional encoding
    
    Args:
        max_seq_length: Maximum sequence length
        d_model: Dimension of the model
    
    Returns:
        Positional encoding matrix (max_seq_length x d_model)
    """
    position = np.arange(max_seq_length)[:, np.newaxis]
    div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))
    
    pos_encoding = np.zeros((max_seq_length, d_model))
    pos_encoding[:, 0::2] = np.sin(position * div_term)
    pos_encoding[:, 1::2] = np.cos(position * div_term)
    
    return pos_encoding

def visualize_positional_encoding(pos_encoding, save_path='positional_encoding.png'):
    """
    Create comprehensive visualization of positional encoding
    
    Args:
        pos_encoding: Positional encoding matrix
        save_path: Path to save the figure
    """
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 2, hspace=0.35, wspace=0.3,
                          left=0.08, right=0.95, top=0.93, bottom=0.08)
    
    fig.suptitle('Positional Encoding Visualization', fontsize=20, fontweight='bold')
    
    max_seq_length, d_model = pos_encoding.shape
    
    # 1. Full positional encoding heatmap
    ax1 = fig.add_subplot(gs[0:2, 0])
    
    im1 = ax1.imshow(pos_encoding.T, cmap='RdBu_r', aspect='auto', 
                     interpolation='nearest', vmin=-1, vmax=1)
    ax1.set_xlabel('Position in Sequence', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Embedding Dimension', fontsize=12, fontweight='bold')
    ax1.set_title('Complete Positional Encoding Matrix\n(Sinusoidal Patterns)', 
                  fontsize=14, fontweight='bold', pad=15)
    
    cbar1 = plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cbar1.set_label('Encoding Value', rotation=270, labelpad=20, fontsize=11)
    
    # Add grid
    ax1.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    
    # 2. Positional encoding for specific positions
    ax2 = fig.add_subplot(gs[0:2, 1])
    
    # Select a few positions to display
    positions_to_show = [0, 5, 10, 20, 30, 40]
    colors = plt.cm.viridis(np.linspace(0, 1, len(positions_to_show)))
    
    for pos, color in zip(positions_to_show, colors):
        if pos < max_seq_length:
            ax2.plot(pos_encoding[pos], label=f'Position {pos}', 
                    linewidth=2, alpha=0.8, color=color)
    
    ax2.set_xlabel('Embedding Dimension', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Encoding Value', fontsize=12, fontweight='bold')
    ax2.set_title('Positional Encoding Vectors\nfor Different Positions', 
                  fontsize=14, fontweight='bold', pad=15)
    ax2.legend(loc='upper right', fontsize=10, framealpha=0.9)
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
    ax2.set_xlim(0, d_model)
    ax2.set_ylim(-1.2, 1.2)
    
    # 3. Sine and Cosine waves for specific dimensions
    ax3 = fig.add_subplot(gs[2, 0])
    
    dimensions_to_show = [0, 2, 8, 16, 32, 64]
    dimensions_to_show = [d for d in dimensions_to_show if d < d_model]
    colors_dim = plt.cm.plasma(np.linspace(0, 1, len(dimensions_to_show)))
    
    for dim, color in zip(dimensions_to_show, colors_dim):
        ax3.plot(pos_encoding[:, dim], label=f'Dim {dim}', 
                linewidth=2, alpha=0.8, color=color)
    
    ax3.set_xlabel('Position in Sequence', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Encoding Value', fontsize=12, fontweight='bold')
    ax3.set_title('Encoding Values Across Positions\n(Different Dimensions)', 
                  fontsize=12, fontweight='bold', pad=15)
    ax3.legend(loc='upper right', fontsize=9, framealpha=0.9, ncol=2)
    ax3.grid(True, alpha=0.3, linestyle='--')
    ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
    ax3.set_xlim(0, max_seq_length)
    ax3.set_ylim(-1.2, 1.2)
    
    # 4. Frequency visualization (showing different wavelengths)
    ax4 = fig.add_subplot(gs[2, 1])
    
    # Show first few dimensions with different frequencies
    selected_dims = [0, 4, 12, 28, 60]
    selected_dims = [d for d in selected_dims if d < d_model]
    colors_freq = plt.cm.coolwarm(np.linspace(0, 1, len(selected_dims)))
    
    for dim, color in zip(selected_dims, colors_freq):
        # Calculate frequency for this dimension
        if dim % 2 == 0:
            freq = 1 / (10000 ** (dim / d_model))
        else:
            freq = 1 / (10000 ** ((dim - 1) / d_model))
        
        ax4.plot(pos_encoding[:25, dim], label=f'Dim {dim} (f≈{freq:.4f})', 
                linewidth=2.5, alpha=0.8, color=color, marker='o', markersize=3)
    
    ax4.set_xlabel('Position in Sequence', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Encoding Value', fontsize=12, fontweight='bold')
    ax4.set_title('Frequency Variations Across Dimensions\n(First 25 positions)', 
                  fontsize=12, fontweight='bold', pad=15)
    ax4.legend(loc='upper right', fontsize=8, framealpha=0.9)
    ax4.grid(True, alpha=0.3, linestyle='--')
    ax4.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
    ax4.set_xlim(0, 24)
    ax4.set_ylim(-1.2, 1.2)
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Positional encoding visualization saved to: {save_path}")
    plt.close()

def create_combined_visualization():
    """
    Create a combined visualization showing how attention and positional encoding work together
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Transformer Components: Attention + Positional Encoding', 
                 fontsize=18, fontweight='bold')
    
    # Left: Simplified attention
    ax1 = axes[0]
    attention = generate_attention_weights(8)
    im1 = ax1.imshow(attention, cmap='YlOrRd', aspect='auto')
    ax1.set_xlabel('Keys/Values', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Queries', fontsize=12, fontweight='bold')
    ax1.set_title('Attention Weights\n(What to focus on)', fontsize=13, fontweight='bold')
    plt.colorbar(im1, ax=ax1, fraction=0.046)
    ax1.grid(True, alpha=0.3, color='white', linewidth=2)
    
    # Right: Positional encoding sample
    ax2 = axes[1]
    pos_enc = compute_positional_encoding(30, 64)
    im2 = ax2.imshow(pos_enc.T, cmap='RdBu_r', aspect='auto', vmin=-1, vmax=1)
    ax2.set_xlabel('Position', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Dimension', fontsize=12, fontweight='bold')
    ax2.set_title('Positional Encoding\n(Where in sequence)', fontsize=13, fontweight='bold')
    plt.colorbar(im2, ax=ax2, fraction=0.046)
    
    plt.tight_layout()
    plt.savefig('/home/claude/combined_visualization.png', dpi=300, bbox_inches='tight')
    print(f"✓ Combined visualization saved to: combined_visualization.png")
    plt.close()

def main():
    """
    Main function to generate all visualizations
    """
    print("=" * 60)
    print("Transformer Visualization Script")
    print("=" * 60)
    print()
    
    # Generate attention mechanism visualization
    print("Generating attention mechanism visualization...")
    attention_weights = generate_attention_weights(seq_length=10, seed=42)
    visualize_attention_mechanism(attention_weights, 
                                  save_path='/home/claude/attention_mechanism.png')
    print()
    
    # Generate positional encoding visualization
    print("Generating positional encoding visualization...")
    pos_encoding = compute_positional_encoding(max_seq_length=50, d_model=128)
    visualize_positional_encoding(pos_encoding, 
                                  save_path='/home/claude/positional_encoding.png')
    print()
    
    # Generate combined visualization
    print("Generating combined visualization...")
    create_combined_visualization()
    print()
    
    print("=" * 60)
    print("All visualizations generated successfully!")
    print("=" * 60)
    print()
    print("Files created:")
    print("  1. attention_mechanism.png - Detailed attention visualization")
    print("  2. positional_encoding.png - Positional encoding patterns")
    print("  3. combined_visualization.png - Side-by-side comparison")
    print()
    print("These visualizations demonstrate:")
    print("  • How attention weights are computed and distributed")
    print("  • The sinusoidal patterns of positional encodings")
    print("  • How different dimensions capture different frequencies")
    print("  • The relationship between position and encoding values")

if __name__ == "__main__":
    main()
