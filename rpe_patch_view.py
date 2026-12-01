"""Desktop comparison windows for the local RPE image quality test."""
import tkinter as tk
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.widgets import SpanSelector
import numpy as np

from average_avi import display_limits
from averager_app import dark_title_bar, theme_figure
from rpe_patch_analysis import PATCH_FRAME_LABELS, filter_patch_band, validate_patch_band


def show_rpe_patch(root, result, method, apply_frames=None):
    return _PatchWindow(root, result, method, apply_frames).window


class _PatchWindow:
    def __init__(self, root, result, method, apply_frames):
        window = self.window = tk.Toplevel(root)
        window.title('RPE Patch Test')
        width = min(1180, root.winfo_screenwidth() - 70)
        height = min(820, root.winfo_screenheight() - 110)
        window.geometry(f'{width}x{height}')
        window.minsize(690, 470)
        left, top, right, bottom = result.bounds
        ttk.Label(window, text=f'{method} · {right-left} × {bottom-top} px · X {left+1} · Y {top+1}',
                  padding=(10, 5)).pack(fill='x')
        self.tabs = ttk.Notebook(window)
        self.tabs.pack(fill='both', expand=True, padx=10, pady=(0, 8))
        self.averages_tab = ttk.Frame(self.tabs)
        self.spectra_tab = ttk.Frame(self.tabs)
        self.tabs.add(self.averages_tab, text='Averages')
        self.tabs.add(self.spectra_tab, text='Spectra')
        self.band = None
        self.filtered = ()
        self.preview = tk.BooleanVar(window)
        self.band_label = tk.StringVar(window, 'Drag on Spectra to select a band.')
        self.band_error = tk.StringVar(window)
        self.low = tk.StringVar(window)
        self.high = tk.StringVar(window)
        self.shared = result.common if result.common.sum() >= 64 else None
        self.create_preview_controls()
        if apply_frames is not None:
            self.create_frame_controls(result, apply_frames)
        self.averages_canvas, self.artists, self.original = _draw_averages(self.averages_tab, result, self.shared)
        self.create_spectral_controls()
        self.spectra_canvas, axis = _draw_spectra(self.spectra_tab, result)
        self.highlight = axis.axvspan(0., 0., color='#59d4ff', alpha=.21, visible=False)
        self.selector = SpanSelector(axis, self.drag_band, 'horizontal', minspan=.001, button=[1],
                                     props={'facecolor': '#59d4ff', 'edgecolor': '#83e3ff', 'alpha': .38})
        window.bind('<Escape>', lambda event: window.destroy())
        window.update_idletasks()
        dark_title_bar(window)

    def create_preview_controls(self):
        bar = ttk.Frame(self.averages_tab, padding=(8, 6))
        bar.pack(fill='x')
        self.preview_toggle = ttk.Checkbutton(bar, text='Preview band suppression', variable=self.preview,
                                              command=self.update_images, state='disabled')
        self.preview_toggle.pack(side='left')
        ttk.Label(bar, textvariable=self.band_label, style='Muted.TLabel').pack(side='left', padx=8)

    def create_frame_controls(self, result, apply_frames):
        bar = ttk.Frame(self.averages_tab, padding=(8, 2))
        bar.pack(fill='x')
        selected = tk.IntVar(self.window)
        for index, label in enumerate(PATCH_FRAME_LABELS):
            count = len(result.averages[index].combined.frames)
            button = ttk.Radiobutton(bar, text=f'{label} ({count})', value=index, variable=selected,
                                     state='normal' if count else 'disabled')
            button.pack(side='left', padx=(0, 8))
        ttk.Button(bar, text='Average selected frames', style='Primary.TButton',
                   command=lambda: apply_frames(selected.get(), self.window)).pack(side='left')

    def create_spectral_controls(self):
        bar = ttk.Frame(self.spectra_tab, padding=(8, 6))
        bar.pack(fill='x')
        for label, value in (('Low', self.low), ('High', self.high)):
            ttk.Label(bar, text=label).pack(side='left', padx=(0, 3))
            entry = ttk.Entry(bar, width=7, textvariable=value)
            entry.pack(side='left', padx=(0, 8))
            entry.bind('<Return>', lambda event: self.set_typed_band())
        ttk.Button(bar, text='Set band', command=self.set_typed_band).pack(side='left')
        self.clear_button = ttk.Button(bar, text='Clear band', command=lambda: self.set_band(None), state='disabled')
        self.clear_button.pack(side='left', padx=4)
        self.preview_button = ttk.Button(bar, text='View filtered patch', command=self.show_filtered, state='disabled')
        self.preview_button.pack(side='left')
        ttk.Label(self.spectra_tab, textvariable=self.band_error, style='Muted.TLabel').pack(anchor='w', padx=8)
        self.band_error.set('Drag across the frequency range to suppress, or enter its bounds in cycles per pixel.')

    def drag_band(self, low, high):
        band = max(0., round(low, 4)), min(.5, round(high, 4))
        if band[1] > band[0]:
            self.set_band(band)

    def set_typed_band(self):
        try:
            band = float(self.low.get()), float(self.high.get())
            validate_patch_band(band)
        except ValueError:
            self.band_error.set('Enter frequencies with 0 ≤ low < high ≤ 0.5 cycles per pixel.')
            return
        self.set_band(band)

    def set_band(self, band):
        self.band = band
        active = band is not None
        self.preview.set(active)
        self.highlight.set_visible(active)
        if active:
            low, high = band
            self.highlight.set_x(low)
            self.highlight.set_width(high - low)
            self.low.set(f'{low:.6g}')
            self.high.set(f'{high:.6g}')
            self.band_label.set(f'{low:.6g}–{high:.6g} cycles/pixel · display only')
            self.band_error.set(self.band_label.get())
            self.filtered = tuple(filter_patch_band(image, band) for image in self.original)
        else:
            self.low.set('')
            self.high.set('')
            self.band_label.set('Drag on Spectra to select a band.')
            self.band_error.set('Drag across the frequency range to suppress, or enter its bounds in cycles per pixel.')
            self.filtered = ()
        for button in (self.preview_toggle, self.clear_button, self.preview_button):
            button.configure(state='normal' if active else 'disabled')
        self.update_images()
        self.spectra_canvas.draw_idle()

    def show_filtered(self):
        self.preview.set(True)
        self.update_images()
        self.tabs.select(self.averages_tab)

    def update_images(self):
        images = self.filtered if self.preview.get() else self.original
        for artist, image in zip(self.artists, images, strict=True):
            artist.set_data(np.where(self.shared, image, np.nan) if self.shared is not None else image)
        self.averages_canvas.draw_idle()


def _draw_averages(parent, result, shared):
    all_frames, sharp = result.averages
    summary = 'Confocal sharpness and alignment rank frames within independent time sets A and B.'
    if all(score is None for score in result.scores):
        summary += ' Fine-detail correlation is unavailable for this patch.'
    else:
        summary += f' Correlation r uses {result.common.sum():,} common pixels before spectral filtering.'
    ttk.Label(parent, text=summary, style='Muted.TLabel', padding=(8, 6)).pack(fill='x')
    groups = tuple(group for average in (all_frames, sharp)
                   for group in (average.combined, *average.halves['alternating']))
    originals = tuple(group.image() for group in groups)
    images = tuple(np.where(shared, image, np.nan) for image in originals) if shared is not None else originals
    limits = display_limits(np.stack([images[0], images[3]]))
    fig = Figure(layout='constrained')
    axes = fig.subplots(2, 3)
    artists = []
    for i, (label, score) in enumerate(zip(('All usable frames', 'Sharpest half'), result.scores)):
        score_text = '' if score is None else f' · r = {score:.3f}'
        for j, column in enumerate((f'{label}{score_text}', 'Set A', 'Set B')):
            index = 3*i + j
            axis = axes[i, j]
            artists.append(axis.imshow(images[index], cmap='gray', interpolation='nearest', clim=limits))
            axis.set_title(f'{column}\n{len(groups[index].frames)} frames', fontsize=10)
            axis.axis('off')
    return _embed(parent, fig), artists, originals


def _draw_spectra(parent, result):
    fig = Figure(layout='constrained')
    axis = fig.subplots()
    if result.spectra is None or not any(np.isfinite(line).any() for line in result.spectra[1]):
        axis.text(.5, .5, 'No comparable spectrum for this patch.', ha='center', va='center',
                  transform=axis.transAxes)
        axis.set_yticks([])
    else:
        ttk.Label(parent, text='Curves are scaled separately to compare peak positions.',
                  style='Muted.TLabel', padding=(8, 6)).pack(fill='x')
        frequency, profiles = result.spectra
        labels = ('Confocal power', 'All fluorescence A × B', 'Sharpest fluorescence A × B')
        for color, label, profile in zip(('#b5b5bd', '#69aaff', '#ffc46e'), labels, profiles, strict=True):
            if np.isfinite(profile).any():
                axis.plot(frequency, profile, color=color, label=label)
        axis.axhline(0., color='#767682', linewidth=.7)
        axis.legend(facecolor='#222226', edgecolor='#55555b', labelcolor='#eeeeee')
    axis.set(xlabel='Spatial frequency (cycles per pixel)', ylabel='Relative power',
             title='Off-axis spatial spectra', xlim=(0, .5))
    return _embed(parent, fig), axis


def _embed(parent, fig):
    theme_figure(fig)
    canvas = FigureCanvasTkAgg(fig, parent)
    canvas.get_tk_widget().pack(fill='both', expand=True)
    canvas.draw_idle()
    return canvas
