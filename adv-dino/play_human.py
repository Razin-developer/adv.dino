"""Launch manual human play for adv.dino."""

from game import DinoGame


def main() -> None:
    DinoGame(render_mode="human", realtime=True, title="adv.dino").run()


if __name__ == "__main__":
    main()
