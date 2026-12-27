"""System tray callbacks are dispatched back to Tk's own thread."""
import queue
import threading


class Tray:
    def __init__(self, root, restore, quit_app):
        import pystray
        from PIL import Image
        from .studio import icon

        self.root = root
        self.events = queue.SimpleQueue()
        self.closed = threading.Event()
        self.ready = False
        self.callbacks = {'open': restore, 'quit': quit_app, 'ready': self.hide}
        image = Image.new('RGBA', (64,64), '#15161f')
        image.paste(icon('heart'), (10,12), icon('heart'))
        self.icon = pystray.Icon('darkcarnival', image, 'Dark Carnival Studio', menu=pystray.Menu(
            pystray.MenuItem('Открыть Studio', lambda: self.events.put('open'), default=True),
            pystray.MenuItem('Выход', lambda: self.events.put('quit'))))
        self.icon.run_detached(self.setup)
        self.job = root.after(100, self.poll)

    def setup(self, icon):
        if self.closed.is_set():
            icon.stop()
        else:
            icon.visible = True
            self.events.put('ready')

    def hide(self):
        self.ready = True
        self.root.withdraw()

    def poll(self):
        self.job = None
        try:
            action = self.events.get_nowait()
        except queue.Empty:
            action = None
        if action != 'quit':
            self.job = self.root.after(100, self.poll)
        if action is not None:
            self.callbacks[action]()

    def close(self):
        self.closed.set()
        if self.job is not None:
            self.root.after_cancel(self.job)
            self.job = None
        self.icon.stop()
