from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches


def plot_clusters(blocks, labels, output_path=None):
    """Compare la vérité terrain avec les clusters prédits."""

    if len(blocks) != len(labels):
        raise ValueError("Le nombre de blocs et de labels doit être identique.")

    fig, axes = plt.subplots(1, 2, figsize=(20, 12))

    def draw_blocks(ax, block_labels, title):
        unique_labels = sorted(
            {str(label) for label in block_labels if label is not None}
        )

        cmap = plt.get_cmap("tab20")
        color_map = {
            label: cmap(i % 20)
            for i, label in enumerate(unique_labels)
        }

        for block, label in zip(blocks, block_labels):
            color = color_map.get(str(label), (0.7, 0.7, 0.7, 1))

            rect = patches.Rectangle(
                (block["xmin"], block["ymin"]),
                block["xmax"] - block["xmin"],
                block["ymax"] - block["ymin"],
                linewidth=0.8,
                edgecolor=color,
                facecolor=color,
                alpha=0.5
            )
            ax.add_patch(rect)

        ax.set_xlim(0, 1)
        ax.set_ylim(1, 0)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=14)
        ax.set_xlabel("Position horizontale")
        ax.set_ylabel("Position verticale")

    true_labels = [block["article_id"] for block in blocks]

    draw_blocks(
        axes[0],
        true_labels,
        f"Vérité terrain ({len(set(true_labels))} articles)"
    )

    draw_blocks(
        axes[1],
        labels,
        f"Reconstruction IA ({len(set(labels) - {-1})} clusters)"
    )

    fig.suptitle("Comparaison vérité terrain / reconstruction IA", fontsize=16)
    plt.tight_layout()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=200, bbox_inches="tight")

    plt.close(fig)
    return output_path
