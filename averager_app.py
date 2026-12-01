"""Tk desktop controls and embedded results for paired AOSLO AVI averaging."""
import os
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from tkinterdnd2 import COPY, DND_FILES, REFUSE_DROP, TkinterDnD

from average_avi import (ProcessingCancelled, QualityCriteria, display_limits, process_stacks)
from desktop_theme import COLORS, apply_theme, dark_title_bar, theme_figure
from preview_reader import PreviewReader
from strip_registration import StripOptions


def show_export_folder(status, folder, message=None):
    message = message or f'Saved to {folder}'
    if os.name == 'nt':
        try:
            os.startfile(str(folder.resolve()))
        except OSError:
            message += ' · Could not open File Explorer'
    status.configure(text=message)


def plot_results(figure, result):
    figure.clear()
    panels = [(result.confocal, 'Confocal average')]
    if result.fluorescence is not None:
        panels.append((result.fluorescence, 'Fluorescence average'))
    grid = figure.add_gridspec(1, len(panels), left=0.015, right=0.985,
                              bottom=0.02, top=0.88, wspace=0.04)
    for index, (image, title) in enumerate(panels):
        ax = figure.add_subplot(grid[0, index])
        ax.set_title(title, fontsize=12, fontweight='bold', pad=12)
        ax.axis('off')
        lo, hi = display_limits(image)
        ax.imshow(image, cmap='gray', vmin=lo, vmax=hi, interpolation='nearest')
    figure.suptitle(f'{len(result.matrices)} kept · {len(result.skipped_frames)} skipped | '
                    f'frames {result.frame_indices[0] + 1}–{result.frame_indices[-1] + 1} | '
                    f'reference {result.reference_index + 1}', fontsize=11)
    theme_figure(figure)


class AveragerApp:
    def __init__(self, root, directory=Path(r'C:\Data')):
        self.root = root
        apply_theme(root)
        TkinterDnD.require(root)
        self.directory = Path(directory)
        self.busy = False
        self.closed = False
        self.result = None
        self.messages = queue.Queue()
        self.cancel_event = threading.Event()
        self.preview_cancel = threading.Event()
        self.preview_timer = None
        self.preview_running = False
        self.preview_generation = 0
        self.pending_preview = None
        self.frame_limit = None
        self.preview_artist = None
        self.preview_reader = PreviewReader()
        self.confocal_path = tk.StringVar(root)
        self.fluorescence_path = tk.StringVar(root)
        self.start_frame = tk.StringVar(root, '1')
        self.frame_count = tk.StringVar(root, '0')
        self.reference_frame = self.start_frame
        self.mode = tk.StringVar(root, 'rigid')
        self.backend = tk.StringVar(root, 'auto')
        self.recent_timings = tk.StringVar(root, 'Run timings will appear here for comparison.')
        self.timing_history = []
        self.filter_enabled = tk.BooleanVar(root, True)
        self.min_brightness = tk.StringVar(root, '25')
        self.min_contrast = tk.StringVar(root, '25')
        self.min_correlation = tk.StringVar(root, '0.30')
        self.strip_enabled = tk.BooleanVar(root, True)
        self.strip_height = tk.StringVar(root, '32')
        self.strip_overlap = tk.StringVar(root, '16')
        self.strip_max_shift = tk.StringVar(root, '16')
        self.strip_correlation = tk.StringVar(root, '0.40')
        self.status = tk.StringVar(root, 'Select the confocal AVI and, optionally, its matching fluorescence AVI.')
        self.info = tk.StringVar(root, 'Frame numbers start at 1. Frame count 0 means all remaining frames.')
        self.root.title('AOSLO — paired-channel registration and averaging')
        self.root.geometry('1180x920')
        self.root.minsize(850, 720)
        self.root.protocol('WM_DELETE_WINDOW', self.close)
        # Tk creates/replaces its native wrapper while mapping; wait until it exists.
        self.titlebar_id = self.root.after(200, lambda: dark_title_bar(root))
        container = ttk.Frame(root, padding=12)
        container.pack(fill='both', expand=True)
        ttk.Label(container, text='AOSLO Frame Averager', style='Heading.TLabel').pack(anchor='w')
        ttk.Label(container, text='Drop AVI files onto the path fields, or browse to select them.',
                  style='Muted.TLabel').pack(anchor='w', pady=(2, 12))
        files = ttk.LabelFrame(container, text='Image stacks', padding=8)
        files.pack(fill='x')
        files.columnconfigure(1, weight=1)
        self.controls = []
        self.channel_entries = {}
        for row, (title, variable, channel) in enumerate([
                ('Confocal AVI', self.confocal_path, 'confocal'),
                ('Fluorescence AVI (optional)', self.fluorescence_path, 'fluorescence')]):
            ttk.Label(files, text=title).grid(row=row, column=0, sticky='w', padx=(0, 10), pady=3)
            entry = ttk.Entry(files, textvariable=variable)
            entry.grid(row=row, column=1, sticky='ew', pady=3)
            self.channel_entries[channel] = entry
            self.register_drop(entry, channel)
            browse = ttk.Button(files, text='Browse…', command=lambda ch=channel: self.browse(ch))
            browse.grid(row=row, column=2, padx=(8, 0), pady=3)
            self.controls.extend([entry, browse])
        clear = ttk.Button(files, text='Clear fluorescence', command=lambda: self.fluorescence_path.set(''))
        clear.grid(row=2, column=2, pady=3)
        self.controls.append(clear)
        ttk.Label(files, text='Channels must already have matching frame timing and pixel geometry.').grid(
            row=2, column=0, columnspan=2, sticky='w')
        settings = ttk.Frame(container, padding=(0, 10))
        settings.pack(fill='x')
        for column, (label, variable) in enumerate([
                ('First / reference frame', self.start_frame), ('Frame count (0 = all)', self.frame_count)]):
            ttk.Label(settings, text=label).grid(row=0, column=column * 2, padx=(0, 6))
            entry = ttk.Spinbox(settings, from_=0 if column == 1 else 1, to=10000000,
                                textvariable=variable, width=9)
            entry.grid(row=0, column=column * 2 + 1, padx=(0, 16))
            self.controls.append(entry)
            if column == 0:
                self.frame_selector = entry
                entry.bind('<MouseWheel>', self.scroll_reference)
                entry.bind('<Button-4>', self.scroll_reference)
                entry.bind('<Button-5>', self.scroll_reference)
        ttk.Label(settings, text='Motion').grid(row=0, column=4, padx=(0, 6))
        self.mode_box = ttk.Combobox(settings, textvariable=self.mode,
                                    values=['rigid', 'translation'], state='readonly', width=12)
        self.mode_box.grid(row=0, column=5, padx=(0, 14))
        ttk.Label(settings, text='Compute').grid(row=0, column=6, padx=(0, 6))
        self.backend_box = ttk.Combobox(settings, textvariable=self.backend,
                                      values=['auto', 'gpu', 'hybrid', 'cpu'], state='readonly', width=8)
        self.backend_box.grid(row=0, column=7)
        ttk.Label(container, textvariable=self.info).pack(anchor='w')
        strips = ttk.Frame(container, padding=(0, 6))
        strips.pack(fill='x')
        strip_toggle = ttk.Checkbutton(strips, text='Horizontal strip correction', variable=self.strip_enabled)
        strip_toggle.pack(side='left', padx=(0, 15))
        self.controls.append(strip_toggle)
        for text, variable, maximum in [('Height px', self.strip_height, 2048),
                                        ('Overlap px', self.strip_overlap, 2047),
                                        ('Max shift px', self.strip_max_shift, 256),
                                        ('Min strip NCC', self.strip_correlation, 1)]:
            ttk.Label(strips, text=text).pack(side='left', padx=(0, 5))
            control = ttk.Spinbox(strips, from_=0, to=maximum, increment=0.05 if maximum == 1 else 1,
                                  textvariable=variable, width=5)
            control.pack(side='left', padx=(0, 12))
            self.controls.append(control)
        filters = ttk.Frame(container, padding=(0, 6))
        filters.pack(fill='x')
        toggle = ttk.Checkbutton(filters, text='Skip bad confocal frames', variable=self.filter_enabled)
        toggle.pack(side='left', padx=(0, 15))
        self.controls.append(toggle)
        for text, variable, maximum in [('Min brightness %', self.min_brightness, 100),
                                        ('Min contrast %', self.min_contrast, 100),
                                        ('Min correlation', self.min_correlation, 1)]:
            ttk.Label(filters, text=text).pack(side='left', padx=(0, 5))
            control = ttk.Spinbox(filters, from_=0, to=maximum, increment=0.05 if maximum == 1 else 5,
                                  textvariable=variable, width=6)
            control.pack(side='left', padx=(0, 15))
            self.controls.append(control)
        actions = ttk.Frame(container, padding=(0, 8))
        actions.pack(fill='x')
        self.run_button = ttk.Button(actions, text='Register and average', command=self.start, style='Primary.TButton')
        self.run_button.pack(side='left', padx=8)
        self.controls.append(self.run_button)
        self.cancel_button = ttk.Button(actions, text='Cancel', command=self.cancel, state='disabled')
        self.cancel_button.pack(side='left')
        self.progress = ttk.Progressbar(container, mode='determinate')
        self.progress.pack(fill='x', pady=(0, 5))
        ttk.Label(container, textvariable=self.status, wraplength=1100).pack(anchor='w')
        ttk.Label(container, text='Auto uses CUDA when available. Display contrast is scaled per channel; '
                  'results stay in memory. Brightness / contrast thresholds are relative to the reference.',
                  style='Muted.TLabel').pack(anchor='w', pady=(4, 0))
        ttk.Label(container, text='Hybrid = GPU global alignment + CPU strip matching and resampling.',
                  style='Muted.TLabel').pack(anchor='w', pady=(2, 0))
        ttk.Label(container, textvariable=self.recent_timings, style='Muted.TLabel',
                  wraplength=1100).pack(anchor='w', pady=(2, 0))
        plot_frame = ttk.Frame(container)
        plot_frame.pack(fill='both', expand=True, pady=(8, 0))
        self.figure = Figure(figsize=(10, 6), dpi=100)
        ax = self.figure.add_subplot()
        ax.axis('off')
        ax.text(0.5, 0.5, 'Choose a confocal AVI. Scroll the first / reference frame to preview.',
                ha='center', va='center', transform=ax.transAxes)
        theme_figure(self.figure)
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
        self.toolbar = NavigationToolbar2Tk(self.canvas, plot_frame, pack_toolbar=False)
        self.toolbar.configure(background=COLORS['background'])
        for widget in self.toolbar.winfo_children():
            keys = widget.keys()
            options = {key: value for key, value in {
                'background': COLORS['background'], 'foreground': COLORS['text'],
                'activebackground': COLORS['field'], 'activeforeground': COLORS['text'],
                'selectcolor': COLORS['field']}.items() if key in keys}
            widget.configure(**options)
            if getattr(widget, '_image_file', None):
                self.toolbar._set_image_for_button(widget)
        self.toolbar.pack(side='bottom', fill='x')
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        self.canvas.draw()
        self.start_frame.trace_add('write', self.schedule_preview)
        self.confocal_path.trace_add('write', self.preview_source_changed)
        self.poll_id = root.after(16, self.poll)

    def browse(self, channel):
        path = filedialog.askopenfilename(parent=self.root,
                    title=f'Select {channel} AVI', initialdir=str(self.directory),
                    filetypes=[('AVI videos', '*.avi'), ('All files', '*.*')])
        if not path:
            return
        self.load_channel(path, channel)

    def register_drop(self, widget, channel):
        widget.drop_target_register(DND_FILES)
        widget.dnd_bind('<<Drop>>', lambda event: self.handle_drop(event.data, channel))

    def handle_drop(self, data, channel):
        if self.busy:
            return REFUSE_DROP
        try:
            paths = self.root.tk.splitlist(data)
            if len(paths) != 1:
                raise ValueError('Drop one AVI into each channel area.')
            path = Path(paths[0])
            if path.suffix.lower() != '.avi' or not path.is_file():
                raise ValueError('Drop an existing AVI file into the channel area.')
            self.load_channel(str(path), channel)
        except (ValueError, tk.TclError) as exc:
            self.status.set(str(exc))
            return REFUSE_DROP
        return COPY

    def load_channel(self, path, channel):
        self.directory = Path(path).parent
        variable = self.confocal_path if channel == 'confocal' else self.fluorescence_path
        variable.set(path)
        if channel == 'confocal':
            import cv2
            cap = cv2.VideoCapture(path)
            try:
                frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                self.frame_limit = frames if frames > 0 else None
                self.frame_selector.configure(to=self.frame_limit or 10000000)
                fps = cap.get(cv2.CAP_PROP_FPS)
                self.info.set(f'Confocal: {frames} reported frames, {fps:g} fps. '
                              'Frame count 0 means all remaining frames.')
            finally:
                cap.release()
            self.reference_frame.set('1')
            self.start_frame.set('1')
            self.schedule_preview()
        else:
            self.status.set(f'Fluorescence stack loaded: {Path(path).name}')

    def parameters(self):
        if not self.confocal_path.get().strip():
            raise ValueError('Select a confocal AVI first.')
        try:
            start = int(self.start_frame.get())
            count = int(self.frame_count.get())
            reference = int(self.reference_frame.get())
        except ValueError:
            raise ValueError('Frame fields must contain whole numbers.') from None
        if start < 1:
            raise ValueError('First frame must be at least 1.')
        if count < 0:
            raise ValueError('Frame count must be 0 (all remaining) or a positive number.')
        if reference < 1:
            raise ValueError('Reference frame must be at least 1.')
        criteria = None
        if self.filter_enabled.get():
            try:
                criteria = QualityCriteria(float(self.min_brightness.get()) / 100,
                                           float(self.min_contrast.get()) / 100,
                                           float(self.min_correlation.get()))
            except ValueError as exc:
                raise ValueError(f'Invalid quality filter: {exc}') from None
        strip_options = None
        if self.strip_enabled.get():
            try:
                strip_options = StripOptions(int(self.strip_height.get()), int(self.strip_overlap.get()),
                                             int(self.strip_max_shift.get()), float(self.strip_correlation.get()))
            except ValueError as exc:
                raise ValueError(f'Invalid strip settings: {exc}') from None
        return dict(path=Path(self.confocal_path.get().strip()), reference_index=reference - 1,
                    start_index=start - 1, frame_count=count or None,
                    fluorescence_path=self.fluorescence_path.get().strip() or None, mode=self.mode.get(),
                    backend=self.backend.get(), criteria=criteria, strip_options=strip_options)

    def scroll_reference(self, event):
        if self.busy:
            return 'break'
        delta = getattr(event, 'delta', 0)
        number = getattr(event, 'num', None)
        step = (max(1, int(abs(delta) / 120)) * (1 if delta > 0 else -1)
                if delta else 1 if number == 4 else -1 if number == 5 else 0)
        try:
            current = int(self.start_frame.get())
        except ValueError:
            current = 1
        value = max(1, current + step)
        if self.frame_limit:
            value = min(value, self.frame_limit)
        if value != current:
            self.start_frame.set(str(value))
        return 'break'

    def preview_source_changed(self, *_):
        self.frame_limit = None
        self.preview_artist = None
        self.frame_selector.configure(to=10000000)
        self.schedule_preview()

    def schedule_preview(self, *_):
        if self.closed:
            return
        self.preview_generation += 1
        self.preview_cancel.set()
        self.pending_preview = None
        if self.preview_timer is not None:
            self.root.after_cancel(self.preview_timer)
        self.preview_timer = self.root.after(20, self.preview_reference)

    def preview_reference(self):
        if self.preview_timer is not None:
            self.root.after_cancel(self.preview_timer)
            self.preview_timer = None
        if self.busy or self.closed:
            return
        try:
            path = self.confocal_path.get().strip()
            index = int(self.start_frame.get()) - 1
            if not path or index < 0:
                return
        except ValueError:
            return
        request = (self.preview_generation, path, index)
        if self.preview_running:
            self.preview_cancel.set()
            self.pending_preview = request
            return
        self.launch_preview(request)

    def launch_preview(self, request):
        generation, path, index = request
        self.preview_running = True
        cancel = self.preview_cancel = threading.Event()
        self.status.set(f'Previewing frame {index + 1}…')

        def worker():
            image, error = None, None
            try:
                image = self.preview_reader.get(path, index, cancelled=cancel.is_set)
            except Exception as exc:
                error = str(exc)
            self.messages.put(('preview_finished', (generation, image, index, error)))

        threading.Thread(target=worker, daemon=True).start()

    def show_reference(self, image, index):
        lo, hi = display_limits(image)
        if self.preview_artist is not None and self.preview_artist.axes in self.figure.axes:
            ax = self.preview_artist.axes
            self.preview_artist.set_data(image)
            self.preview_artist.set_clim(lo, hi)
        else:
            self.figure.clear()
            ax = self.figure.add_subplot()
            self.preview_artist = ax.imshow(image, cmap='gray', vmin=lo, vmax=hi)
            ax.axis('off')
            self.figure.tight_layout()
            theme_figure(self.figure)
            self.toolbar.update()
        ax.set_title(f'Confocal reference — frame {index + 1}')
        ax.title.set_color(COLORS['text'])
        self.canvas.draw_idle()
        self.status.set(f'Previewing frame {index + 1}. Scroll the first / reference control to browse frames.')

    def set_busy(self, busy):
        self.busy = busy
        for control in self.controls:
            control.configure(state='disabled' if busy else 'normal')
        self.mode_box.configure(state='disabled' if busy else 'readonly')
        self.backend_box.configure(state='disabled' if busy else 'readonly')
        self.cancel_button.configure(state='normal' if busy else 'disabled')

    def start(self):
        if self.busy:
            return
        try:
            params = self.parameters()
        except ValueError as exc:
            self.status.set(str(exc))
            return
        self.cancel_event.clear()
        self.preview_generation += 1
        self.preview_cancel.set()
        self.pending_preview = None
        if self.preview_timer is not None:
            self.root.after_cancel(self.preview_timer)
            self.preview_timer = None
        self.set_busy(True)
        self.progress.configure(value=0, maximum=params['frame_count'] or 1)
        if params['frame_count'] is None:
            self.progress.configure(mode='indeterminate')
            self.progress.start(30)
        else:
            self.progress.configure(mode='determinate')
        self.status.set('Registering confocal frames and applying transforms to the paired channel…')

        def worker():
            try:
                result = process_stacks(**params,
                    progress=lambda n: self.messages.put(('progress', n)),
                    cancelled=self.cancel_event.is_set)
                if self.cancel_event.is_set():
                    raise ProcessingCancelled('Processing cancelled. No outputs saved.')
                self.messages.put(('done', result))
            except ProcessingCancelled as exc:
                self.messages.put(('error', str(exc)))
            except Exception as exc:
                self.messages.put(('error', f'Processing failed: {exc}'))

        threading.Thread(target=worker, daemon=True).start()

    def poll(self):
        if self.closed:
            return
        while True:
            try:
                kind, payload = self.messages.get_nowait()
            except queue.Empty:
                break
            if kind == 'preview_finished':
                generation, image, index, error = payload
                self.preview_running = False
                if not self.busy and generation == self.preview_generation:
                    if error:
                        self.status.set(error)
                    elif image is not None:
                        self.show_reference(image, index)
                pending, self.pending_preview = self.pending_preview, None
                if pending is not None and not self.busy and pending[0] == self.preview_generation:
                    self.launch_preview(pending)
            elif kind == 'progress':
                self.progress['value'] = payload
                self.status.set(f'Processed {payload} frames…')
            else:
                self.progress.stop()
                self.set_busy(False)
                if kind == 'error':
                    self.status.set(payload)
                else:
                    self.result = payload
                    plot_results(self.figure, self.result)
                    self.toolbar.update()
                    self.canvas.draw_idle()
                    self.progress.configure(mode='determinate', maximum=len(self.result.matrices),
                                            value=len(self.result.matrices))
                    from collections import Counter
                    reasons = Counter(item['reason'] for item in self.result.skipped_frames)
                    detail = ', '.join(f'{reason}: {n}' for reason, n in reasons.items())
                    if self.result.strip_fields:
                        accepted = sum(f.accepted for f in self.result.strip_fields)
                        rejected = sum(f.rejected for f in self.result.strip_fields)
                        detail += f'  Strips: {accepted} matched, {rejected} rejected.'
                    self.status.set(f'Finished ({self.result.backend}): {len(self.result.matrices)} kept, '
                                    f'{len(self.result.skipped_frames)} skipped from {self.result.frames_examined} frames.'
                                    + (f'  {detail}.' if detail else '') + ' Results in memory; no files written.')
                    seconds = self.result.elapsed_seconds
                    fps = self.result.frames_examined / max(seconds, 1e-9)
                    self.timing_history.append(f'{self.result.backend}: {seconds:.2f} s, {fps:.1f} frames/s '
                                               f'({self.result.frames_examined} examined)')
                    self.timing_history = self.timing_history[-3:]
                    self.recent_timings.set('Recent runs — ' + '  |  '.join(self.timing_history))
        self.poll_id = self.root.after(16, self.poll)

    def cancel(self):
        self.cancel_event.set()
        self.cancel_button.configure(state='disabled')
        self.status.set('Cancelling after the current frame…')

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.cancel_event.set()
        self.preview_cancel.set()
        if self.preview_timer is not None:
            self.root.after_cancel(self.preview_timer)
            self.preview_timer = None
        self.root.after_cancel(self.poll_id)
        self.root.after_cancel(self.titlebar_id)
        self.preview_reader.close()
        self.root.destroy()


def launch(directory=Path(r'C:\Data')):
    root = tk.Tk()
    AveragerApp(root, directory)
    root.mainloop()


if __name__ == '__main__':
    launch()
