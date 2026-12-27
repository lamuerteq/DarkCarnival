"""Windows launcher. Use --self-test to check a packaged build offline."""
import sys

from darkcarnival.main import main


def self_test():
    import tempfile
    from darkcarnival import config
    original = config.data_dir
    with tempfile.TemporaryDirectory() as tmp:
        try:
            config.data_dir = lambda: tmp
            return check_ui()
        finally:
            config.data_dir = original


def check_ui():
    import tkinter as tk
    import numpy as np
    from types import SimpleNamespace
    from darkcarnival.recorder import Recorder
    from darkcarnival.launcher import Launcher
    from darkcarnival.main import field_positions
    from darkcarnival.overlay import OverlayWindow
    from darkcarnival.replays import ReplayDesk
    from darkcarnival.session import Session, SHUFFLE
    from darkcarnival.vision import Grid, BIG, HEART

    root = tk.Tk()
    root.withdraw()
    try:
        app = Launcher(root)
        app.open_preferences()
        prefs = app.preferences
        app.go(1)
        app.step(-1)
        if app.navigation.current != 0 or prefs.panel.winfo_toplevel() is not root:
            return 10
        prefs.binds['record'].set('Ctrl+F11')
        prefs.save()
        if app.cfg['binds']['record'] != 'Ctrl+F11' or app.cfg['display_mode'] != 'overlay':
            return 9
        app.go('home')
        window = OverlayWindow(root)
        window.marker_mode = 'heart'
        window.place_region((0, 0, 1280, 720))
        session = Session(Grid.from_config(app.cfg, 1280, 720), simulate=True)
        session.phase = SHUFFLE
        session.labels[3] = HEART
        root.update_idletasks()
        if not window.render(session.result(), field_positions(session)):
            return 1
        if len(window.cv.find_withtag('box')) != 1:
            return 2
        session.labels[4:16] = [BIG]*12
        for mode, count in [(app.cfg['marker_mode'],13),('bags',12),('heart',1)]:
            window.marker_mode = mode
            window.render(session.result(), field_positions(session))
            if len(window.cv.find_withtag('box')) != count:
                return 6
        window.destroy()
        rec = Recorder()
        frame = np.zeros((720, 1280, 3), np.uint8)
        try:
            for i in range(4):
                session.t = i / 12
                rec.observe(frame, session, session.result(), 12, 'offline')
            rec.incident('Проверка')
        finally:
            rec.close()
        if rec.error or not rec.saved:
            return 3
        desk = ReplayDesk(app.c,lambda _: None)
        video = rec.saved / 'replay.avi'
        desk.open(video)
        desk.step(1)
        if desk.i != 1 or desk.metadata().get('slot') != 3:
            return 4
        x, y, w, h = desk.bounds
        if len(desk.metadata()['bags']) != 12:
            return 7
        u, v = desk.metadata()['bags'][0]['point']
        desk.mark(SimpleNamespace(x=x+u*w, y=y+v*h))
        desk.open(video)
        desk.next_mark()
        if desk.i != 1 or desk.marks['1'][0]['slot'] != 4 or desk.marks['1'][0]['type'] != 'gold':
            return 5
        desk.close()
        return 0
    finally:
        root.destroy()


if __name__ == "__main__":
    if sys.argv[1:2] == ['--apply-studio-update']:
        from darkcarnival.install_update import apply_update
        sys.exit(apply_update(sys.argv[2:]))
    if sys.argv[1:] == ["--self-test"]:
        sys.exit(self_test())
    sys.exit(main(sys.argv[1:] or ["gui"]))
